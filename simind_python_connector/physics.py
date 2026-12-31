"""Photon spectra, emission distances and multi-isotope simulation."""

from __future__ import annotations

import itertools
import math
import operator
import os
import shutil
import tempfile
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable, Optional, Sequence, Union

import numpy as np

from simind_python_connector.connectors.python_connector import ProjectionResult
from simind_python_connector.core.config import RuntimeSwitches
from simind_python_connector.utils.simind_utils import validate_energy_windows


_AIR_G_CM3 = 0.01
_MAX_DISTANCE_CM = 5.0
_STEP_VOXELS = 0.35
# External bremsstrahlung relative to water, by density: Lim et al. (2018),
# doi:10.1088/1361-6560/aac1ad, and ICRU-44 compositions.
_DENSITY_G_CM3 = (1.08, 1.85, 2.0)
_RELATIVE_PHOTONS = (1.0, 1.62, 1.65)


@dataclass(frozen=True)
class EmissionSpectrum:
    """Photons per decay by energy; ``bin_width_kev`` is None for single lines."""

    name: str
    energies_kev: np.ndarray
    yields_per_decay: np.ndarray
    bin_width_kev: Optional[float] = None

    def validate(self) -> tuple[np.ndarray, np.ndarray, Optional[float]]:
        """Return numeric spectrum data after checking its physical shape and range."""
        try:
            energies = np.asarray(self.energies_kev, dtype=np.float64)
            yields = np.asarray(self.yields_per_decay, dtype=np.float64)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("spectrum energies and yields must be numeric") from exc
        if energies.ndim != 1 or yields.ndim != 1 or energies.size == 0:
            raise ValueError("spectrum energies and yields must be non-empty 1D arrays")
        if energies.shape != yields.shape:
            raise ValueError("spectrum energies and yields must have the same shape")
        if not np.isfinite(energies).all() or np.any(energies <= 0):
            raise ValueError("spectrum energies must be finite and greater than zero")
        if not np.isfinite(yields).all() or np.any(yields < 0):
            raise ValueError("spectrum yields must be finite and non-negative")
        try:
            total_flux = math.fsum(yields.tolist())
        except OverflowError as exc:
            raise ValueError("spectrum yields must have finite total flux") from exc
        if total_flux <= 0 or not math.isfinite(total_flux):
            raise ValueError("spectrum yields must have finite, non-zero total flux")

        width = self.bin_width_kev
        if width is not None:
            if isinstance(width, (bool, np.bool_)):
                raise ValueError("bin_width_kev must be finite and greater than zero")
            try:
                width = float(width)
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValueError(
                    "bin_width_kev must be finite and greater than zero"
                ) from exc
            if not math.isfinite(width) or width <= 0:
                raise ValueError("bin_width_kev must be finite and greater than zero")
        return energies, yields, width

    def write_isd(self, path: Union[str, Path]) -> Path:
        """Write a SIMIND ``.isd`` file."""
        energies, yields, width = self.validate()
        rows = zip(energies, yields)
        lines = [f"{energy:.4f}\t{photons:.4E}" for energy, photons in rows]
        if width is not None:
            lines.insert(0, f"CONTINUOUS={width}")
        path = Path(path)
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return path


@dataclass(frozen=True)
class RadialRangeCDF:
    """Fraction of photons emitted within each distance of the decay, in water."""

    r_water_cm: np.ndarray
    cdf: np.ndarray

    @property
    def mean_radius_mm(self) -> float:
        """Mean distance from the decay in mm."""
        middles = (self.r_water_cm[1:] + self.r_water_cm[:-1]) / 2
        return float(10 * np.sum(np.diff(self.cdf) * middles))


def _directions(count: int) -> np.ndarray:
    """Return evenly spread unit vectors in opposite pairs."""
    if isinstance(count, (bool, np.bool_)):
        raise ValueError("num_directions must be an even integer >= 2")
    try:
        count = operator.index(count)
    except TypeError as exc:
        raise ValueError("num_directions must be an even integer >= 2") from exc
    if count < 2 or count % 2:
        raise ValueError("num_directions must be an even integer >= 2")
    index = np.arange(count // 2)
    z = (index + 0.5) / len(index)
    phi = math.pi * (3 - math.sqrt(5)) * index
    r = np.sqrt(1 - z**2)
    half = np.column_stack([z, r * np.sin(phi), r * np.cos(phi)])
    return np.vstack([half, -half])


def _corners(points: np.ndarray, shape: tuple[int, ...]) -> list:
    """Return the voxels around each point and their interpolation weights."""
    low = np.floor(points).astype(int)
    fraction = points - low
    return [
        (
            tuple(np.minimum(low + np.array(offset), np.array(shape) - 1).T),
            np.prod(np.where(offset, fraction, 1 - fraction), axis=1),
        )
        for offset in itertools.product((0, 1), repeat=3)
    ]


def move_emission(
    activity: np.ndarray,
    density: np.ndarray,
    voxel_size_mm: Sequence[float],
    range_cdf: RadialRangeCDF,
    *,
    num_directions: int = 32,
) -> np.ndarray:
    """Return where external bremsstrahlung from ``activity`` is emitted.

    Distances in water are scaled by ``density`` (g/cm^3) along straight lines.
    The total rises in bone, which emits more photons than water, and falls where
    electrons leave the map or stop in air. Maps are ``(z, y, x)``. Time grows with
    the number of active voxels: about a minute for 250,000. ``num_directions``
    must be even and at least two so each sampled direction has an opposite ray.
    """
    try:
        activity = np.asarray(activity, dtype=float)
        density = np.asarray(density, dtype=float)
        voxel_mm = np.asarray(voxel_size_mm, dtype=float)
        radii = np.asarray(range_cdf.r_water_cm, dtype=float)
        cdf = np.asarray(range_cdf.cdf, dtype=float)
    except (AttributeError, TypeError, ValueError, OverflowError) as exc:
        raise ValueError(
            "activity, density, voxel size and range CDF must be numeric"
        ) from exc
    if (
        activity.ndim != 3
        or activity.size == 0
        or activity.shape != density.shape
        or not np.isfinite(activity).all()
        or not np.isfinite(density).all()
        or np.any(activity < 0)
        or np.any(density < 0)
    ):
        raise ValueError(
            "activity and density must be matching, finite, nonnegative 3D maps"
        )
    if (
        voxel_mm.shape != (3,)
        or not np.isfinite(voxel_mm).all()
        or np.any(voxel_mm <= 0)
    ):
        raise ValueError("voxel_size_mm must contain three finite positive values")
    if (
        radii.ndim != 1
        or cdf.ndim != 1
        or radii.size == 0
        or radii.shape != cdf.shape
        or not np.isfinite(radii).all()
        or not np.isfinite(cdf).all()
        or np.any(radii < 0)
        or np.any(np.diff(radii) <= 0)
        or np.any(cdf < 0)
        or np.any(cdf > 1)
        or np.any(np.diff(cdf) < 0)
        or cdf[0] != 0
    ):
        raise ValueError(
            "range CDF must have matching finite 1D arrays, increasing nonnegative "
            "radii, and a nondecreasing probability CDF starting at zero"
        )
    tissue = density >= _AIR_G_CM3
    density = np.where(tissue, density, 0.0)
    photons = np.where(tissue, np.interp(density, _DENSITY_G_CM3, _RELATIVE_PHOTONS), 0)
    shape = np.array(activity.shape)
    step_mm = _STEP_VOXELS * voxel_mm.min()
    emission = np.zeros(activity.shape)
    voxels = np.argwhere(activity > 0)
    for direction in _directions(num_directions):
        step = direction * step_mm / voxel_mm
        start = voxels
        weight = activity[tuple(voxels.T)] / num_directions
        # Steps until the edge of the map or the distance limit.
        edge = np.where(step > 0, shape - 0.5, -0.5)
        with np.errstate(divide="ignore"):
            end = np.abs((edge - start) / step).min(axis=1)
        end = np.minimum(end, 10 * _MAX_DISTANCE_CM / step_mm)
        depth = np.zeros(len(start))
        taken = 0
        while len(start):
            length = np.minimum(end - taken, 1.0)
            points = start + (taken + length / 2)[:, None] * step
            corners = _corners(np.clip(points, 0, shape - 1), activity.shape)
            next_depth = depth + length * step_mm / 10 * sum(
                density[voxel] * share for voxel, share in corners
            )
            emitted = weight * sum(photons[voxel] * share for voxel, share in corners)
            emitted *= np.interp(next_depth, radii, cdf) - np.interp(depth, radii, cdf)
            in_tissue = sum(tissue[voxel] * share for voxel, share in corners)
            emitted = np.divide(
                emitted, in_tissue, out=np.zeros_like(emitted), where=in_tissue > 0
            )
            for voxel, share in corners:
                np.add.at(emission, voxel, emitted * share * tissue[voxel])
            taken += 1
            going = (taken < end) & (next_depth < radii[-1])
            start, weight, end = start[going], weight[going], end[going]
            depth = next_depth[going]
    return emission


def _resolve_spectrum_file(
    spectrum: Union[EmissionSpectrum, str, Path],
) -> tuple[str, Optional[Path]]:
    """Return ``(FI_name, source_path_to_stage)``."""
    if isinstance(spectrum, EmissionSpectrum):
        raw_name = spectrum.name
        if not isinstance(raw_name, str):
            raise ValueError("spectrum name must be a string")
        name = raw_name[:-4] if raw_name.lower().endswith(".isd") else raw_name
        return _validate_spectrum_name(name), None
    if not isinstance(spectrum, (str, os.PathLike)):
        raise TypeError("spectrum must be an isotope name, path, or EmissionSpectrum")

    spectrum_text = os.fspath(spectrum)
    if not isinstance(spectrum_text, str):
        raise TypeError("spectrum path must resolve to a string")
    is_path = (
        isinstance(spectrum, os.PathLike)
        or "/" in spectrum_text
        or "\\" in spectrum_text
    )
    if is_path:
        src = Path(spectrum_text).expanduser().resolve()
        if not src.is_file():
            raise FileNotFoundError(f"Spectrum file not found: {src}")
        if src.suffix.lower() != ".isd":
            raise ValueError(f"Spectrum file must have a .isd suffix: {src}")
        return _validate_spectrum_name(src.stem), src
    if spectrum_text.lower().endswith(".isd"):
        src = Path(spectrum_text)
        if src.is_file():
            return _validate_spectrum_name(src.stem), src.resolve()
        return _validate_spectrum_name(spectrum_text[:-4]), None
    return _validate_spectrum_name(spectrum_text), None


def _validate_spectrum_name(name: str) -> str:
    """Validate an FI base name before it is used as a path or switch value."""
    if not name or name in {".", ".."}:
        raise ValueError("spectrum name must not be empty or a dotfile")
    if any(char in name for char in ("/", "\\", "\0")):
        raise ValueError("spectrum name must not contain path separators or NUL")
    if any(char.isspace() for char in name):
        raise ValueError("spectrum name must not contain whitespace")
    return name


def _atomic_stage_spectrum(src: Path, dest: Path) -> None:
    """Copy a spectrum without following or partially replacing the destination."""
    if dest.exists() and os.path.samefile(src, dest):
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    temp_path: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=dest.parent, prefix=f".{dest.name}.", suffix=".tmp", delete=False
        ) as temp_file:
            temp_path = Path(temp_file.name)
        shutil.copyfile(src, temp_path)
        os.replace(temp_path, dest)
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


def _window_values(values: Any, name: str) -> list[Any]:
    """Accept scalar, one-dimensional array, or iterable window inputs."""
    if isinstance(values, (bool, np.bool_, str, bytes)):
        raise ValueError(f"{name} must be numeric or a sequence of numbers")
    if isinstance(values, np.ndarray):
        if values.ndim == 0:
            return [values.item()]
        if values.ndim > 1:
            raise ValueError(f"{name} must be 1-dimensional, got {values.ndim}D")
        return values.tolist()
    if isinstance(values, (int, float, np.integer, np.floating)):
        return [values]
    try:
        return list(values)
    except TypeError as exc:
        raise ValueError(f"{name} must be numeric or a sequence of numbers") from exc


def configure_simind_spectrum(
    connector: Any,
    spectrum: Union[EmissionSpectrum, str, Path],
    *,
    window_low_kev: Union[float, Sequence[float]],
    window_high_kev: Union[float, Sequence[float]],
    scatter_orders: Optional[Sequence[int]] = None,
    collimator: Optional[str] = None,
) -> None:
    """Configure a SIMIND isotope/spectrum run, energy windows and collimator.

    ``spectrum`` may be a SIMIND isotope name (e.g. ``"fr221"``), a path to a
    ``.isd`` file, or an :class:`EmissionSpectrum`. A file path is staged in
    ``connector.output_dir`` under its base name; a trailing ``.isd`` is
    removed from a supplied isotope name. On native adaptors, routine-specific
    window checks and settings are deferred when a scoring-routine override
    could be superseded by the configured routine for a later analytic/library
    phantom. They are applied when the phantom is set or the run starts.
    """
    lows = _window_values(window_low_kev, "window_low_kev")
    highs = _window_values(window_high_kev, "window_high_kev")
    orders = [0] * len(lows) if scatter_orders is None else scatter_orders
    lows, highs, orders = validate_energy_windows(lows, highs, orders)

    core = getattr(connector, "python_connector", connector)
    get_routine = getattr(connector, "get_scoring_routine", None)
    if not callable(get_routine):
        get_routine = getattr(core, "get_scoring_routine", None)
    routine = get_routine() if callable(get_routine) else None
    ambiguity_fn = getattr(connector, "_spectrum_window_routine_is_ambiguous", None)
    defer_windows = bool(ambiguity_fn()) if callable(ambiguity_fn) else False
    is_penetrate = getattr(routine, "name", None) == "PENETRATE"
    is_dummy = getattr(routine, "name", None) == "DUMMY"
    if not defer_windows and is_penetrate and len(lows) != 1:
        raise ValueError("PENETRATE supports a single energy window")
    if not defer_windows and is_penetrate and scatter_orders is not None:
        raise ValueError("scatter_orders cannot be set with PENETRATE")
    if any(low <= 0 for low in lows):
        raise ValueError("energy-window lower bounds must be greater than zero")

    midpoint = lows[0] / 2 + highs[0] / 2
    if not math.isfinite(midpoint):
        raise ValueError("energy-window midpoint must be finite")
    if not defer_windows and not is_penetrate and not is_dummy:
        from simind_python_connector.utils.simind_utils import (
            validate_energy_window_prefix,
        )

        output_prefix = getattr(core, "output_prefix", None)
        if output_prefix is not None:
            validate_energy_window_prefix(output_prefix)

    if isinstance(spectrum, EmissionSpectrum):
        spectrum.validate()
    name, src_path = _resolve_spectrum_file(spectrum)
    current_switches = getattr(core, "runtime_switches", None)
    candidate_switches = (
        type(current_switches)() if current_switches is not None else RuntimeSwitches()
    )
    candidate_switches.set_switch("FI", name)
    if collimator is not None:
        candidate_switches.set_switch("CC", collimator)

    if isinstance(spectrum, EmissionSpectrum):
        dest = core.output_dir / f"{name}.isd"
        temp_path: Optional[Path] = None
        try:
            with tempfile.NamedTemporaryFile(
                dir=dest.parent,
                prefix=f".{dest.name}.",
                suffix=".tmp",
                delete=False,
            ) as temp_file:
                temp_path = Path(temp_file.name)
            spectrum.write_isd(temp_path)
            os.replace(temp_path, dest)
        finally:
            if temp_path is not None:
                temp_path.unlink(missing_ok=True)
    elif src_path is not None:
        dest = core.output_dir / f"{name}.isd"
        _atomic_stage_spectrum(src_path, dest)

    connector.add_runtime_switch("FI", name)
    if collimator is not None:
        connector.add_runtime_switch("CC", collimator)
    connector.add_config_value(1, -midpoint)
    if defer_windows:
        connector._defer_spectrum_windows(
            lows, highs, orders, scatter_orders is not None
        )
    elif is_penetrate:
        connector.add_config_value(20, highs[0])
        connector.add_config_value(21, lows[0])
        clear_windows = getattr(connector, "clear_energy_windows", None)
        if not callable(clear_windows):
            clear_windows = getattr(core, "clear_energy_windows", None)
        if callable(clear_windows):
            clear_windows()
    elif is_dummy:
        connector.add_config_value(20, max(highs))
        connector.add_config_value(21, min(lows))
        clear_windows = getattr(connector, "clear_energy_windows", None)
        if not callable(clear_windows):
            clear_windows = getattr(core, "clear_energy_windows", None)
        if callable(clear_windows):
            clear_windows()
    else:
        connector.set_energy_windows(lows, highs, orders)


@dataclass(frozen=True)
class EmissionComponent:
    """One isotope, or one part of its emission.

    Args:
        name: Unique name, also the key of its projections.
        spectrum: Name of a SIMIND isotope file (e.g. ``"fr221"``), a path to a
            ``.isd`` file, or an :class:`EmissionSpectrum`.
        activity_zyx: Its own activity map; None uses the map of the simulation.
        activity_weight: Non-negative multiplier for its activity, such as a
            branching ratio.
        range_cdf: Emission distances; None emits at the decay.
    """

    name: str
    spectrum: Union[EmissionSpectrum, str, Path]
    activity_zyx: Optional[np.ndarray] = None
    activity_weight: float = 1.0
    range_cdf: Optional[RadialRangeCDF] = None


@dataclass(frozen=True)
class MultiComponentResult:
    """Summed and separate projections, and the source map of each component."""

    total_outputs: dict[str, ProjectionResult]
    component_outputs: dict[str, dict[str, ProjectionResult]]
    component_maps: dict[str, np.ndarray]


def run_multi_component(
    simulate: Callable[..., dict[str, ProjectionResult]],
    components: Sequence[EmissionComponent],
    activity_zyx: np.ndarray,
    density_g_cm3_zyx: np.ndarray,
    voxel_size_mm: Sequence[float],
    *,
    total_activity_mbq: float,
) -> MultiComponentResult:
    """Simulate each component and add the projections.

    ``simulate(name, source, spectrum, activity_mbq)`` runs one simulation and
    returns its projections. ``total_activity_mbq`` is the activity in
    ``activity_zyx``; maps of single components share its scale.
    """
    if not components:
        raise ValueError("components must contain at least one component")
    if len({component.name for component in components}) != len(components):
        raise ValueError("component names must be unique")
    try:
        baseline_activity = np.asarray(activity_zyx, dtype=float)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("activity_zyx must be a finite, non-negative 3D map") from exc
    if (
        baseline_activity.ndim != 3
        or baseline_activity.size == 0
        or not np.isfinite(baseline_activity).all()
        or (baseline_activity < 0).any()
    ):
        raise ValueError("activity_zyx must be a finite, non-negative 3D map")
    baseline_sum = float(baseline_activity.sum(dtype=np.float64))
    if not math.isfinite(baseline_sum) or baseline_sum <= 0:
        raise ValueError("activity_zyx must have a positive total activity")
    try:
        total_activity_mbq = float(total_activity_mbq)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("total_activity_mbq must be finite and > 0") from exc
    if not math.isfinite(total_activity_mbq) or total_activity_mbq <= 0:
        raise ValueError("total_activity_mbq must be finite and > 0")
    maps, outputs = {}, {}
    for component in components:
        try:
            activity_weight = float(component.activity_weight)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(
                f"activity_weight for component {component.name!r} must be finite "
                "and non-negative"
            ) from exc
        if not math.isfinite(activity_weight) or activity_weight < 0:
            raise ValueError(
                f"activity_weight for component {component.name!r} must be finite "
                "and non-negative"
            )
        source = component.activity_zyx
        try:
            source = (
                baseline_activity if source is None else np.asarray(source, dtype=float)
            )
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(
                f"activity map for component {component.name!r} must be a finite, "
                "non-negative 3D map with the same shape as activity_zyx"
            ) from exc
        if (
            source.ndim != 3
            or source.shape != baseline_activity.shape
            or not np.isfinite(source).all()
            or (source < 0).any()
        ):
            raise ValueError(
                f"activity map for component {component.name!r} must be a finite, "
                "non-negative 3D map with the same shape as activity_zyx"
            )
        if component.range_cdf is not None:
            source = move_emission(
                source, density_g_cm3_zyx, voxel_size_mm, component.range_cdf
            )
        maps[component.name] = source
        activity_fraction = float(np.sum(source, dtype=np.float64)) / baseline_sum
        component_activity_mbq = (
            total_activity_mbq * activity_weight * activity_fraction
        )
        if not math.isfinite(component_activity_mbq) or component_activity_mbq <= 0:
            raise ValueError(
                f"effective activity for component {component.name!r} must be "
                "finite and > 0"
            )
        component_outputs = simulate(
            component.name,
            source,
            component.spectrum,
            component_activity_mbq,
        )
        if not component_outputs:
            raise ValueError(
                f"simulation for component {component.name!r} returned no projections"
            )
        outputs[component.name] = component_outputs
    runs = list(outputs.values())
    expected_keys = set(runs[0])
    if any(set(run) != expected_keys for run in runs[1:]):
        raise ValueError("all component simulations must return the same output keys")
    for key in expected_keys:
        shape = runs[0][key].projection.shape
        if any(run[key].projection.shape != shape for run in runs[1:]):
            raise ValueError(
                f"all component projections for output {key!r} must have the same shape"
            )
    total = {
        key: replace(
            first,
            projection=sum(run[key].projection for run in runs),
            header_path=None,
            data_path=None,
        )
        for key, first in runs[0].items()
    }
    return MultiComponentResult(total, outputs, maps)
