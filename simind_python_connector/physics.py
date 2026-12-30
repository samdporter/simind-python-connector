"""Photon spectra, emission distances and multi-isotope simulation."""

from __future__ import annotations

import itertools
import math
import operator
import os
import shutil
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable, Optional, Sequence, Union

import numpy as np

from simind_python_connector.connectors.python_connector import ProjectionResult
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

    def write_isd(self, path: Union[str, Path]) -> Path:
        """Write a SIMIND ``.isd`` file."""
        rows = zip(self.energies_kev, self.yields_per_decay)
        lines = [f"{energy:.4f}\t{photons:.4E}" for energy, photons in rows]
        if self.bin_width_kev is not None:
            lines.insert(0, f"CONTINUOUS={float(self.bin_width_kev)}")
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
    if np.shape(activity) != np.shape(density):
        raise ValueError("activity and density must have the same shape")
    activity = np.asarray(activity, dtype=float)
    tissue = np.asarray(density) >= _AIR_G_CM3
    density = np.where(tissue, density, 0.0)
    photons = np.where(tissue, np.interp(density, _DENSITY_G_CM3, _RELATIVE_PHOTONS), 0)
    shape = np.array(activity.shape)
    voxel_mm = np.asarray(voxel_size_mm, dtype=float)
    step_mm = _STEP_VOXELS * voxel_mm.min()
    radii, cdf = range_cdf.r_water_cm, range_cdf.cdf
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
        name = (
            spectrum.name[:-4]
            if spectrum.name.lower().endswith(".isd")
            else spectrum.name
        )
        return name, None
    if (
        isinstance(spectrum, Path)
        or "/" in spectrum
        or (os.sep != "/" and os.sep in spectrum)
    ):
        src = Path(spectrum).expanduser().resolve()
        if not src.is_file():
            raise FileNotFoundError(f"Spectrum file not found: {src}")
        return src.stem, src
    if spectrum.lower().endswith(".isd"):
        src = Path(spectrum)
        if src.is_file():
            return src.stem, src.resolve()
        return spectrum[:-4], None
    return spectrum, None


def configure_simind_spectrum(
    connector: Any,
    spectrum: Union[EmissionSpectrum, str, Path],
    *,
    window_low_kev: Sequence[float],
    window_high_kev: Sequence[float],
    scatter_orders: Optional[Sequence[int]] = None,
    collimator: Optional[str] = None,
) -> None:
    """Configure a SIMIND isotope/spectrum run, energy windows and collimator.

    ``spectrum`` may be a SIMIND isotope name (e.g. ``"fr221"``), a path to a
    ``.isd`` file, or an :class:`EmissionSpectrum`.
    """
    lows = list(window_low_kev)
    highs = list(window_high_kev)
    orders = [0] * len(lows) if scatter_orders is None else list(scatter_orders)
    lows, highs, orders = validate_energy_windows(lows, highs, orders)

    core = getattr(connector, "python_connector", connector)
    is_penetrate_fn = getattr(core, "_is_penetrate_routine", None)
    is_penetrate = bool(is_penetrate_fn()) if callable(is_penetrate_fn) else False
    if is_penetrate and len(lows) != 1:
        raise ValueError("PENETRATE supports a single energy window")

    name, src_path = _resolve_spectrum_file(spectrum)
    if not name:
        raise ValueError("spectrum name must not be empty")

    if isinstance(spectrum, EmissionSpectrum):
        spectrum.write_isd(core.output_dir / f"{name}.isd")
    elif src_path is not None:
        dest = core.output_dir / f"{name}.isd"
        if src_path != dest.resolve():
            shutil.copyfile(src_path, dest)

    connector.add_runtime_switch("FI", name)
    if collimator is not None:
        connector.add_runtime_switch("CC", collimator)
    connector.add_config_value(1, -(lows[0] + highs[0]) / 2)
    if is_penetrate:
        connector.add_config_value(20, highs[0])
        connector.add_config_value(21, lows[0])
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
