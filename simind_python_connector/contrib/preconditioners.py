"""Prior-aware preconditioners for iterative reconstruction."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from simind_python_connector.contrib._arrays import _as_array, _to_container_like


_CIL_PRECOND_CACHE: dict[type[Any], type[Any]] = {}


def _resolve_cil_preconditioner_class() -> type[Any] | None:
    try:
        from cil.optimisation.utilities import Preconditioner as _CILPreconditioner
    except ImportError:
        return None
    cached = _CIL_PRECOND_CACHE.get(_CILPreconditioner)
    if cached is None:

        class _CILESKPreconditioner(ESKPreconditioner, _CILPreconditioner):
            pass

        _CIL_PRECOND_CACHE[_CILPreconditioner] = _CILESKPreconditioner
        cached = _CILESKPreconditioner
    return cached


class ESKPreconditioner:
    """Ehrhardt, Kereta & Schramm (2025) prior-aware diagonal preconditioner.

    When CIL is installed, instances inherit lazily from
    ``cil.optimisation.utilities.Preconditioner`` without eagerly importing CIL.
    """

    def __new__(cls, *args: Any, **kwargs: Any) -> Any:
        if cls is ESKPreconditioner:
            cil_cls = _resolve_cil_preconditioner_class()
            if cil_cls is not None:
                return super().__new__(cil_cls)
        return super().__new__(cls)

    def __init__(
        self,
        operator: Any,
        prior: Any,
        delta: float = 1e-3,
        freeze_iter: int = 12,
        mask: Any = None,
        sensitivity: Any = None,
    ) -> None:
        super().__init__()
        delta_val = float(delta)
        if not math.isfinite(delta_val) or delta_val <= 0.0:
            raise ValueError(f"delta must be finite and > 0, got {delta}")
        if (
            isinstance(freeze_iter, bool)
            or not isinstance(freeze_iter, (int, np.integer))
            or int(freeze_iter) < 0
        ):
            raise ValueError(f"freeze_iter must be an integer >= 0, got {freeze_iter}")
        if not hasattr(prior, "diag_hessian") or not callable(prior.diag_hessian):
            raise ValueError("prior must provide a callable diag_hessian method")

        self.operator = operator
        self.prior = prior
        self.delta = delta_val
        self.freeze_iter = int(freeze_iter)
        if sensitivity is not None:
            self._sensitivity = np.maximum(
                _as_array(sensitivity).astype(np.float64), 0.0
            )
        else:
            ones = operator.range_geometry().allocate(1.0)
            self._sensitivity = np.maximum(
                _as_array(operator.adjoint(ones)).astype(np.float64), 0.0
            )
        if mask is None:
            self.mask = None
        else:
            mask_arr = np.asarray(_as_array(mask), dtype=bool)
            if mask_arr.shape != self._sensitivity.shape:
                raise ValueError(
                    f"mask shape {mask_arr.shape} does not match sensitivity shape "
                    f"{self._sensitivity.shape}"
                )
            self.mask = mask_arr
        self._diag: np.ndarray | None = None

    def apply(self, algorithm: Any, gradient: Any, out: Any = None) -> Any:
        """Scale *gradient* by the diagonal ESK preconditioner."""
        iteration = int(getattr(algorithm, "iteration", 0))
        if self._diag is None or iteration < self.freeze_iter:
            x_obj = getattr(algorithm, "solution", None)
            if x_obj is None:
                x_obj = algorithm.x
            x_arr = np.maximum(_as_array(x_obj).astype(np.float64), 0.0)
            h_diag = np.maximum(
                _as_array(self.prior.diag_hessian(x_arr)).astype(np.float64), 0.0
            )
            denom = self._sensitivity / (x_arr + self.delta) + h_diag
            diag = np.zeros_like(denom, dtype=np.float64)
            pos = denom > 0.0
            if self.mask is not None:
                pos &= self.mask
            diag[pos] = 1.0 / denom[pos]
            self._diag = diag

        scaled = _as_array(gradient).astype(np.float64) * self._diag
        return _to_container_like(gradient, scaled, out=out)
