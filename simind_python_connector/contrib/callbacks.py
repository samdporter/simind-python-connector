"""Multi-window Monte Carlo scatter refresh callbacks for CIL algorithms."""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np

from simind_python_connector.contrib._arrays import _as_array, _to_container_like


def _is_cil_block_function(f: Any) -> bool:
    try:
        from cil.optimisation.functions import BlockFunction
    except ImportError:
        return False
    return isinstance(f, BlockFunction)


class MultiWindowScatterCallback:
    """Refresh per-window additive scatter terms during a CIL algorithm run.

    Supports single-window and multi-window ``SubsetObjectives``, global
    Dewaraja scaling, optional Gaussian smoothing of scaled scatter projections,
    damped updates, ``BlockFunction`` block updates (``SPDHG``/``PDHG``), and
    stochastic gradient state refreshes (``SVRG``/``SAG``).
    """

    def __init__(
        self,
        objectives: Any,
        measured: Any,
        initial_additives: Any,
        simulate: Callable[[Any], Any],
        *,
        windows: Sequence[int] | None = None,
        schedule: Any = (),
        damping: float = 0.5,
        smoothing_fwhm_bins: float | None = 3.0,
        smooth_across_views: bool = True,
        eta_floor: float = 1e-5,
        mask: Any = None,
        on_update: Callable[[Any, dict[str, Any]], None] | None = None,
    ) -> None:
        if not callable(simulate):
            raise ValueError("simulate must be callable")
        if not math.isfinite(damping) or not (0.0 < damping <= 1.0):
            raise ValueError(f"damping must be in (0, 1], got {damping}")
        if smoothing_fwhm_bins is not None:
            fwhm_val = float(smoothing_fwhm_bins)
            if not math.isfinite(fwhm_val) or fwhm_val <= 0.0:
                raise ValueError(
                    "smoothing_fwhm_bins must be finite and > 0, "
                    f"got {smoothing_fwhm_bins}"
                )
        else:
            fwhm_val = None
        if not math.isfinite(eta_floor) or eta_floor <= 0.0:
            raise ValueError(f"eta_floor must be finite and > 0, got {eta_floor}")

        if isinstance(objectives, Sequence):
            obj_tuple = tuple(objectives)
            if not obj_tuple:
                raise ValueError("objectives must not be empty")
            if not isinstance(measured, Sequence) or len(measured) != len(obj_tuple):
                raise ValueError(
                    "measured must be a sequence matching the length of objectives"
                )
            if not isinstance(initial_additives, Sequence) or len(
                initial_additives
            ) != len(obj_tuple):
                raise ValueError(
                    "initial_additives must be a sequence matching the length of "
                    "objectives"
                )
            meas_tuple = tuple(measured)
            init_tuple = tuple(initial_additives)
        else:
            obj_tuple = (objectives,)
            meas_tuple = (
                tuple(measured)
                if isinstance(measured, Sequence) and len(measured) == 1
                else (measured,)
            )
            init_tuple = (
                tuple(initial_additives)
                if isinstance(initial_additives, Sequence)
                and len(initial_additives) == 1
                else (initial_additives,)
            )

        n_windows = len(obj_tuple)
        if windows is None:
            win_tuple = tuple(range(1, n_windows + 1))
        else:
            win_tuple = tuple(int(w) for w in windows)
            if len(win_tuple) != n_windows:
                raise ValueError(
                    f"windows length ({len(win_tuple)}) must match objectives "
                    f"length ({n_windows})"
                )

        self.verbose = 0
        self.objectives = obj_tuple
        self.measured = meas_tuple
        self.windows = win_tuple
        self.simulate = simulate
        self.damping = float(damping)
        self.smoothing_fwhm_bins = fwhm_val
        self.smooth_across_views = bool(smooth_across_views)
        self.eta_floor = float(eta_floor)
        self.mask = None if mask is None else _as_array(mask).astype(np.float64)
        self.on_update = on_update

        if hasattr(schedule, "is_due"):
            self._schedule = schedule
            self._schedule_iters: frozenset[int] | None = None
        else:
            self._schedule = None
            self._schedule_iters = frozenset(int(it) for it in schedule)

        self._currents = [init.clone() for init in init_tuple]
        self.calls = 0
        self.updates: list[dict[str, Any]] = []

    @property
    def currents(self) -> tuple[Any, ...]:
        """Current unfloored additive containers, one per window."""
        return tuple(self._currents)

    def _is_due(self, iteration: int) -> bool:
        if self._schedule is not None:
            return bool(self._schedule.is_due(iteration))
        assert self._schedule_iters is not None
        return iteration in self._schedule_iters

    def _extract_window_pairs(self, sim_out: Any) -> list[tuple[Any, Any]]:
        if isinstance(sim_out, Mapping):
            pairs: list[tuple[Any, Any]] = []
            for window in self.windows:
                tot_key = f"tot_w{window}"
                sca_key = f"sca_w{window}"
                if tot_key not in sim_out or sca_key not in sim_out:
                    raise KeyError(
                        f"simulate() output missing {tot_key!r} or {sca_key!r}"
                    )
                pairs.append((sim_out[tot_key], sim_out[sca_key]))
            return pairs
        if isinstance(sim_out, Sequence) and not isinstance(sim_out, (str, bytes)):
            if len(sim_out) != len(self.windows):
                raise ValueError(
                    f"simulate() returned {len(sim_out)} windows, "
                    f"expected {len(self.windows)}"
                )
            pairs = []
            for pair in sim_out:
                if not isinstance(pair, Sequence) or len(pair) != 2:
                    raise ValueError(
                        "each simulate() sequence item must be a (tot_w, sca_w) pair"
                    )
                pairs.append((pair[0], pair[1]))
            return pairs
        raise TypeError(
            "simulate() must return a Mapping or Sequence of (tot_w, sca_w) pairs"
        )

    def _update_objectives(self, algorithm: Any) -> None:
        from simind_python_connector.recon import cil as recon_cil

        old_inners = [fn.function for obj in self.objectives for fn in obj.functions]
        for obj, current in zip(self.objectives, self._currents):
            recon_cil.set_subset_additive(
                obj, current, eta_floor=self.eta_floor, block_function=None
            )

        f = getattr(algorithm, "f", None)
        if f is not None:
            new_inners = tuple(
                fn.function for obj in self.objectives for fn in obj.functions
            )
            if _is_cil_block_function(f):
                if len(f.functions) != len(new_inners):
                    raise ValueError(
                        f"block_function has {len(f.functions)} blocks, "
                        f"expected {len(new_inners)}"
                    )
                f.functions = new_inners
            elif (
                hasattr(f, "functions")
                and isinstance(f.functions, tuple)
                and len(f.functions) == len(new_inners)
                and (
                    type(f).__name__ == "BlockFunction"
                    or all(a is b for a, b in zip(f.functions, old_inners))
                )
            ):
                f.functions = new_inners

            x = getattr(algorithm, "solution", None)
            if x is None:
                x = getattr(algorithm, "x", None)
            try:
                recon_cil.refresh_stochastic_state(f, x)
            except ModuleNotFoundError as exc:
                if exc.name != "cil" and not (
                    exc.name is not None and exc.name.startswith("cil.")
                ):
                    raise

    def __call__(self, algorithm: Any) -> None:
        """Execute scheduled scatter refresh at *algorithm.iteration*."""
        iteration = int(getattr(algorithm, "iteration", 0))
        if not self._is_due(iteration):
            return

        start = time.perf_counter()
        self.calls += 1

        sol = getattr(algorithm, "solution", None)
        if sol is None:
            sol = algorithm.x
        est_arr = np.maximum(_as_array(sol).astype(np.float64), 0.0)
        if self.mask is not None:
            est_arr = est_arr * self.mask
        est_image = _to_container_like(sol, est_arr)

        pairs = self._extract_window_pairs(self.simulate(est_image))

        record: dict[str, Any] = {"iteration": iteration}
        for idx, (window, (tot_w, sca_w)) in enumerate(zip(self.windows, pairs)):
            meas_arr = _as_array(self.measured[idx]).astype(np.float64)
            tot_arr = _as_array(tot_w).astype(np.float64)
            sca_arr = _as_array(sca_w).astype(np.float64)

            meas_sum = float(meas_arr.sum())
            tot_sum = float(tot_arr.sum())
            sca_sum = float(sca_arr.sum())
            scale = meas_sum / max(tot_sum, 1e-12)
            scaled_sca = sca_arr * scale

            if self.smoothing_fwhm_bins is not None:
                from simind_python_connector.recon.corrections import (
                    smooth_projection_array,
                )

                est_add = smooth_projection_array(
                    scaled_sca,
                    fwhm_bins=self.smoothing_fwhm_bins,
                    across_views=self.smooth_across_views,
                ).astype(np.float64)
            else:
                est_add = scaled_sca

            cur_arr = _as_array(self._currents[idx]).astype(np.float64)
            blended = (1.0 - self.damping) * cur_arr + self.damping * est_add
            self._currents[idx] = _to_container_like(self._currents[idx], blended)

            record[f"tot_w{window}"] = tot_sum
            record[f"sca_w{window}"] = sca_sum
            record[f"scale_w{window}"] = scale
            record[f"sf_w{window}"] = sca_sum / tot_sum if tot_sum > 0.0 else 0.0
            record[f"additive_sum_w{window}"] = float(
                np.maximum(blended, self.eta_floor).sum()
            )

        self._update_objectives(algorithm)
        record["seconds"] = time.perf_counter() - start
        self.updates.append(record)
        if self.on_update is not None:
            self.on_update(algorithm, record)


class DualWindowCallback(MultiWindowScatterCallback):
    """Two-window scatter refresh callback defaulting to ``windows=(1, 2)``."""

    def __init__(
        self,
        objectives: Sequence[Any],
        measured: Sequence[Any],
        initial_additives: Sequence[Any],
        simulate: Callable[[Any], Any],
        *,
        windows: Sequence[int] = (1, 2),
        schedule: Any = (),
        damping: float = 0.5,
        smoothing_fwhm_bins: float | None = 3.0,
        smooth_across_views: bool = True,
        eta_floor: float = 1e-5,
        mask: Any = None,
        on_update: Callable[[Any, dict[str, Any]], None] | None = None,
    ) -> None:
        super().__init__(
            objectives,
            measured,
            initial_additives,
            simulate,
            windows=windows,
            schedule=schedule,
            damping=damping,
            smoothing_fwhm_bins=smoothing_fwhm_bins,
            smooth_across_views=smooth_across_views,
            eta_floor=eta_floor,
            mask=mask,
            on_update=on_update,
        )
        if len(self.windows) != 2:
            raise ValueError(
                f"DualWindowCallback requires 2 windows, got {len(self.windows)}"
            )
