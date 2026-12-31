"""Source phantoms and SIMIND helpers for the spectral unmixing example.

All activity arrays are in MBq per voxel, with array axes ``(z, y, x)``.
The numerical phantom builders do not import a reconstruction backend.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from simind_python_connector.physics import (
    EmissionComponent,
    EmissionSpectrum,
    MultiComponentResult,
    run_multi_component,
)


GRID = (48, 48, 48)
VOXEL_SIZE_MM = (4.0, 4.0, 4.0)
ROD_TC_FRACTIONS = (0.0, 0.25, 0.5, 0.75, 1.0)


@dataclass(frozen=True)
class SpectralPhantom:
    """Two isotope activity maps and the density map for one source object."""

    tc_mbq_zyx: np.ndarray
    i_mbq_zyx: np.ndarray
    density_g_cm3_zyx: np.ndarray
    voxel_size_mm: tuple[float, float, float] = VOXEL_SIZE_MM
    metadata: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        tc = np.asarray(self.tc_mbq_zyx, dtype=np.float64)
        iodine = np.asarray(self.i_mbq_zyx, dtype=np.float64)
        density = np.asarray(self.density_g_cm3_zyx, dtype=np.float64)
        if tc.shape != iodine.shape or tc.shape != density.shape or tc.ndim != 3:
            raise ValueError("activity and density maps must share a 3D z,y,x shape")
        if not all(np.all(np.isfinite(a)) for a in (tc, iodine, density)):
            raise ValueError("phantom maps must contain only finite values")
        if np.any(tc < 0) or np.any(iodine < 0) or np.any(density < 0):
            raise ValueError("activity and density maps must be nonnegative")
        if len(self.voxel_size_mm) != 3 or any(v <= 0 for v in self.voxel_size_mm):
            raise ValueError("voxel_size_mm must contain three positive values")
        object.__setattr__(self, "tc_mbq_zyx", tc)
        object.__setattr__(self, "i_mbq_zyx", iodine)
        object.__setattr__(self, "density_g_cm3_zyx", density)
        object.__setattr__(self, "metadata", dict(self.metadata or {}))

    @property
    def total_activity_mbq(self) -> float:
        return float(self.tc_mbq_zyx.sum() + self.i_mbq_zyx.sum())

    @property
    def combined_mbq_zyx(self) -> np.ndarray:
        return self.tc_mbq_zyx + self.i_mbq_zyx


@dataclass(frozen=True)
class SpectralCalibration:
    """Calibrated window response with its ordered labels and acquisition data."""

    response: np.ndarray
    window_labels: tuple[str, ...]
    isotope_labels: tuple[str, ...]
    metadata: dict[str, Any]
    singular_values: np.ndarray
    condition_number: float


def fit_spectral_response(
    primary_counts: np.ndarray,
    model_projection_counts: np.ndarray,
    *,
    window_labels: Sequence[str],
    isotope_labels: Sequence[str],
    calibration_metadata: Mapping[str, Any],
) -> SpectralCalibration:
    """Calibrate ``m[k,n] = primary_counts[k,n] / A[n](x_cal[n])``.

    `model_projection_counts` contains each calibration source's predicted
    projection sum in counts under unit spectral response. Exposure and
    spectrum yield must already have been applied by the caller exactly once.
    """
    counts = np.asarray(primary_counts, dtype=np.float64)
    model = np.asarray(model_projection_counts, dtype=np.float64)
    windows = tuple(str(value) for value in window_labels)
    isotopes = tuple(str(value) for value in isotope_labels)
    if counts.shape != (len(windows), len(isotopes)):
        raise ValueError("primary_counts shape must be (windows, isotopes)")
    if model.shape != (len(isotopes),):
        raise ValueError("model_projection_counts must contain one sum per isotope")
    if not windows or not isotopes or len(set(windows)) != len(windows):
        raise ValueError("window and isotope labels must be non-empty and unique")
    if len(set(isotopes)) != len(isotopes):
        raise ValueError("window and isotope labels must be unique")
    if (
        not np.isfinite(counts).all()
        or not np.isfinite(model).all()
        or np.any(counts < 0)
        or np.any(model <= 0)
    ):
        raise ValueError(
            "calibration counts must be finite/nonnegative and model sums positive"
        )
    response = counts / model[np.newaxis, :]
    singular_values = np.linalg.svd(response, compute_uv=False)
    rank = int(np.linalg.matrix_rank(response))
    if rank < len(isotopes):
        raise ValueError("calibrated spectral response is rank deficient")
    metadata = dict(calibration_metadata)
    required = ("window_bounds_kev", "exposure_s", "activity_units", "count_units")
    missing = [key for key in required if key not in metadata]
    if missing:
        raise ValueError(f"calibration metadata missing {missing}")
    if (
        not np.isfinite(float(metadata["exposure_s"]))
        or float(metadata["exposure_s"]) <= 0
    ):
        raise ValueError("calibration exposure_s must be finite and positive")
    if len(metadata["window_bounds_kev"]) != len(windows):
        raise ValueError("calibration window metadata does not match ordered labels")
    metadata["calibration_ids"] = list(metadata.get("calibration_ids", ()))
    metadata["units"] = {
        "activity": str(metadata["activity_units"]),
        "counts": str(metadata["count_units"]),
        "response": f"{metadata['count_units']} per {metadata['activity_units']}",
    }
    return SpectralCalibration(
        response=response,
        window_labels=windows,
        isotope_labels=isotopes,
        metadata=metadata,
        singular_values=singular_values,
        condition_number=float(np.linalg.cond(response)),
    )


def assert_calibration_compatible(
    calibration_metadata: Mapping[str, Any], candidate_metadata: Mapping[str, Any]
) -> None:
    """Reject held-out data acquired with mismatched response settings."""
    keys = (
        "window_bounds_kev",
        "exposure_s",
        "activity_units",
        "count_units",
        "camera",
        "collimator",
        "geometry",
    )
    missing = [
        key
        for key in keys
        if key not in calibration_metadata or key not in candidate_metadata
    ]
    if missing:
        raise ValueError(f"calibration compatibility metadata missing {missing}")
    mismatched = [
        key for key in keys if calibration_metadata[key] != candidate_metadata[key]
    ]
    if mismatched:
        raise ValueError(f"incompatible calibration metadata fields: {mismatched}")


def validate_response_holdout(
    response: np.ndarray,
    model_projection: np.ndarray,
    simulated_pri: np.ndarray,
) -> dict[str, np.ndarray]:
    """Compare held-out primary counts with a scalar calibrated response.

    `response` may be `(windows,)` for one held-out isotope, or `(windows,
    isotopes)` alongside a leading isotope axis in `model_projection`.
    Returns predicted counts, detector residual maps and per-window relative
    L2 residuals, normalized by the observed projection's L2 norm.
    """
    matrix = np.asarray(response, dtype=np.float64)
    model = np.asarray(model_projection, dtype=np.float64)
    observed = np.asarray(simulated_pri, dtype=np.float64)
    if matrix.ndim == 1:
        if model.shape != observed.shape or matrix.shape[0] != observed.shape[0]:
            raise ValueError(
                "one-isotope model and primary arrays must match windows and shape"
            )
        predicted = matrix.reshape((-1,) + (1,) * (model.ndim - 1)) * model
    elif matrix.ndim == 2:
        if model.ndim != observed.ndim:
            raise ValueError("multi-isotope model must have leading isotope axis")
        if model.shape[0] != matrix.shape[1] or observed.shape[0] != matrix.shape[0]:
            raise ValueError("response, model and primary window/isotope axes differ")
        if model.shape[1:] != observed.shape[1:]:
            raise ValueError("held-out model and primary detector grids differ")
        predicted = np.tensordot(matrix, model, axes=(1, 0))
    else:
        raise ValueError("response must be a window vector or window-by-isotope matrix")
    if not all(np.isfinite(a).all() for a in (matrix, model, observed)):
        raise ValueError("held-out calibration arrays must be finite")
    if np.any(matrix < 0) or np.any(model < 0) or np.any(observed < 0):
        raise ValueError("held-out calibration arrays must be nonnegative")
    residual = predicted - observed
    residual_l2 = np.linalg.norm(residual.reshape(residual.shape[0], -1), axis=1)
    observed_l2 = np.linalg.norm(observed.reshape(observed.shape[0], -1), axis=1)
    relative_l2 = np.divide(
        residual_l2,
        observed_l2,
        out=np.where(residual_l2 == 0, 0.0, np.inf),
        where=observed_l2 > 0,
    )
    return {
        "predicted": predicted,
        "residual_maps": residual,
        "relative_l2_residuals": relative_l2,
    }


def _density(water: bool) -> np.ndarray:
    z, y, x = np.indices(GRID, dtype=np.float64)
    support = (x - 23.5) ** 2 + (y - 23.5) ** 2 <= 20.0**2
    return support.astype(np.float64) if water else np.zeros(GRID, dtype=np.float64)


def rods_phantom(*, water: bool = True) -> SpectralPhantom:
    """Return five 4 MBq rods with Tc fractions 0, .25, .5, .75 and 1."""
    z, y, x = np.indices(GRID, dtype=np.float64)
    tc = np.zeros(GRID, dtype=np.float64)
    iodine = np.zeros(GRID, dtype=np.float64)
    axial_mask = (z >= 16) & (z < 32)
    for offset, fraction in zip((-14, -7, 0, 7, 14), ROD_TC_FRACTIONS):
        mask = axial_mask & ((y - 23.5) ** 2 + (x - (23.5 + offset)) ** 2 <= 2.0**2)
        count = int(mask.sum())
        if count == 0:
            raise RuntimeError("rod has no voxels on the requested grid")
        tc[mask] = 4.0 * fraction / count
        iodine[mask] = 4.0 * (1.0 - fraction) / count
    return SpectralPhantom(
        tc,
        iodine,
        _density(water),
        metadata={
            "kind": "rods",
            "rod_tc_fractions": list(ROD_TC_FRACTIONS),
            "rod_activity_mbq_each": 4.0,
            "water": water,
            "rod_masks": [
                (axial_mask & ((y - 23.5) ** 2 + (x - (23.5 + off)) ** 2 <= 2.0**2))
                for off in (-14, -7, 0, 7, 14)
            ],
        },
    )


def spheres_phantom(*, water: bool = True) -> SpectralPhantom:
    """Return an asymmetric three-sphere phantom at distinct axial depths."""
    z, y, x = np.indices(GRID, dtype=np.float64)
    tc = np.zeros(GRID, dtype=np.float64)
    iodine = np.zeros(GRID, dtype=np.float64)
    definitions = (
        ((13.0, 17.0, 15.0), 4.0, 4.0, 0.0),
        ((24.0, 31.0, 33.0), 4.0, 0.0, 4.0),
        ((36.0, 16.0, 29.0), 4.0, 2.0, 2.0),
    )
    masks = []
    for (cz, cy, cx), radius, tc_total, i_total in definitions:
        mask = (z - cz) ** 2 + (y - cy) ** 2 + (x - cx) ** 2 <= radius**2
        masks.append(mask)
        count = int(mask.sum())
        tc[mask] = tc_total / count
        iodine[mask] = i_total / count
    return SpectralPhantom(
        tc,
        iodine,
        _density(water),
        metadata={
            "kind": "spheres",
            "sphere_masks": masks,
            "sphere_activity_mbq": [[4.0, 0.0], [0.0, 4.0], [2.0, 2.0]],
            "water": water,
        },
    )


def simulate_components(
    run_component_fn: Callable[
        [str, np.ndarray, EmissionSpectrum, float], dict[str, Any]
    ],
    phantom: SpectralPhantom,
    components: Sequence[EmissionComponent],
) -> MultiComponentResult:
    """Run isotope sources with one common activity convention.

    ``run_component_fn`` receives the isotope-specific activity map unchanged.
    The simulator must set Index 25 from the supplied MBq activity and exposure.
    Component outputs are summed only after each isotope has been simulated.
    """
    source = phantom.combined_mbq_zyx
    total = float(source.sum())
    if total <= 0:
        raise ValueError("phantom must contain positive activity")
    source_maps = {
        "tc99m": phantom.tc_mbq_zyx,
        "tc": phantom.tc_mbq_zyx,
        "i123": phantom.i_mbq_zyx,
        "iodine": phantom.i_mbq_zyx,
        "i": phantom.i_mbq_zyx,
    }
    prepared = []
    for component in components:
        if component.activity_zyx is not None:
            prepared.append(component)
            continue
        try:
            source_map = source_maps[component.name.casefold()]
        except KeyError as exc:
            raise ValueError(
                f"No isotope source map for component {component.name!r}; "
                "pass activity_zyx on the component or use tc99m/i123 names"
            ) from exc
        prepared.append(replace(component, activity_zyx=source_map))
    return run_multi_component(
        run_component_fn,
        prepared,
        source,
        phantom.density_g_cm3_zyx,
        phantom.voxel_size_mm,
        total_activity_mbq=total,
    )


def discrete_line(
    name: str, energy_kev: float, yield_per_decay: float = 1.0
) -> EmissionSpectrum:
    """Create a one-line spectrum for isolating detector spectral overlap."""
    return EmissionSpectrum(
        name=name,
        energies_kev=np.array([energy_kev], dtype=np.float64),
        yields_per_decay=np.array([yield_per_decay], dtype=np.float64),
        bin_width_kev=None,
    )


def load_isd_spectrum(path: str | Path, *, name: str | None = None) -> EmissionSpectrum:
    """Read numeric energy/yield rows from a local SIMIND ISD file.

    This is for inspecting and running an installed isotope spectrum; callers
    should leave the source file in its SIMIND installation directory. A
    ``CONTINUOUS`` header records the bin width in keV; each row's yield is
    treated as mass uniformly distributed over ``[energy, energy + width)``.
    """
    source_path = Path(path)
    energies: list[float] = []
    yields: list[float] = []
    bin_width_kev: float | None = None
    for line in source_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.casefold().startswith("continuous"):
            if "=" not in line:
                raise ValueError(
                    f"{source_path}: CONTINUOUS must include a finite positive width"
                )
            key, value = line.split("=", 1)
            if key.strip().casefold() == "continuous":
                if bin_width_kev is not None:
                    raise ValueError(f"{source_path}: duplicate CONTINUOUS header")
                try:
                    bin_width_kev = float(value.strip())
                except ValueError as exc:
                    raise ValueError(
                        f"{source_path}: CONTINUOUS must be a finite positive width"
                    ) from exc
                if not np.isfinite(bin_width_kev) or bin_width_kev <= 0:
                    raise ValueError(
                        f"{source_path}: CONTINUOUS must be a finite positive width"
                    )
                continue
        fields = line.split()
        if len(fields) < 2:
            continue
        try:
            energy = abs(float(fields[0]))
            abundance = float(fields[1])
        except ValueError:
            continue
        if np.isfinite(energy) and np.isfinite(abundance) and abundance >= 0:
            energies.append(energy)
            yields.append(abundance)
    if not energies:
        raise ValueError(f"No numeric photon energy/yield rows found in {source_path}")
    return EmissionSpectrum(
        name=name or source_path.stem,
        energies_kev=np.asarray(energies, dtype=np.float64),
        yields_per_decay=np.asarray(yields, dtype=np.float64),
        bin_width_kev=bin_width_kev,
    )


def reference_energy_kev(spectrum: EmissionSpectrum) -> float:
    """Return the SIMIND energy reference for a spectrum.

    Discrete isotope spectra use their strongest emitted line, not a low-energy
    x-ray at the first row. Continuous spectra use their yield-weighted mean.
    """
    if spectrum.bin_width_kev is not None:
        yield_sum = float(spectrum.yields_per_decay.sum())
        if yield_sum <= 0:
            raise ValueError("spectrum must have positive total yield")
        return float(
            np.dot(spectrum.energies_kev, spectrum.yields_per_decay) / yield_sum
        )
    index = int(np.argmax(spectrum.yields_per_decay))
    if spectrum.yields_per_decay[index] <= 0:
        raise ValueError("spectrum must have positive total yield")
    return float(spectrum.energies_kev[index])


def spectrum_yield_in_window(
    spectrum: EmissionSpectrum, low_kev: float, high_kev: float
) -> float:
    """Return yield in a window, integrating continuous bins by overlap.

    Continuous rows carry per-bin yield over ``[energy, energy + width)``.
    Their contribution is proportional to the fraction of that interval inside
    the requested window, assuming uniform yield within each bin. Discrete
    emissions remain point energies and both window edges are inclusive.
    """
    low, high = float(low_kev), float(high_kev)
    if not np.isfinite(low + high) or low < 0 or high <= low:
        raise ValueError("energy window must have finite bounds with 0 <= low < high")
    if spectrum.bin_width_kev is not None:
        width = float(spectrum.bin_width_kev)
        if not np.isfinite(width) or width <= 0:
            raise ValueError(
                "continuous spectrum bin width must be finite and positive"
            )
        overlaps = np.maximum(
            0.0,
            np.minimum(spectrum.energies_kev + width, high)
            - np.maximum(spectrum.energies_kev, low),
        )
        return float(np.dot(spectrum.yields_per_decay, overlaps / width))
    selected = (spectrum.energies_kev >= low) & (spectrum.energies_kev <= high)
    return float(spectrum.yields_per_decay[selected].sum())


def configure_joint_windows(
    connector: Any,
    spectrum: EmissionSpectrum,
    *,
    low_kev: Sequence[float] = (119.4, 151.1),
    high_kev: Sequence[float] = (151.1, 182.9),
    collimator: str = "ma-lehr",
) -> None:
    """Configure two adjacent windows together with a shared boundary."""
    from simind_python_connector.physics import configure_simind_spectrum

    if (
        len(low_kev) != 2
        or len(high_kev) != 2
        or float(high_kev[0]) != float(low_kev[1])
    ):
        raise ValueError(
            "joint windows must be two adjacent windows with one shared edge"
        )
    configure_simind_spectrum(
        connector,
        spectrum,
        window_low_kev=low_kev,
        window_high_kev=high_kev,
        collimator=collimator,
    )
    connector.add_config_value(1, -reference_energy_kev(spectrum))


def configure_spectral_windows(
    connector: Any,
    spectrum: EmissionSpectrum,
    windows_kev: Sequence[tuple[float, float]],
    *,
    collimator: str = "ma-lehr",
    scatter_orders: Sequence[int] | None = None,
) -> tuple[tuple[float, float], ...]:
    """Configure an explicit ordered set of windows for a separate acquisition.

    Use this for conventional photopeak or TEW comparator runs. It does not
    make those windows part of the adjacent-window joint likelihood.
    """
    from simind_python_connector.physics import configure_simind_spectrum

    bounds = tuple((float(low), float(high)) for low, high in windows_kev)
    if not bounds or any(
        not np.isfinite(low + high) or low < 0 or high <= low for low, high in bounds
    ):
        raise ValueError(
            "each spectral window must have finite bounds with 0 <= low < high"
        )
    for previous, current in zip(bounds, bounds[1:]):
        if current[0] < previous[1]:
            raise ValueError("spectral windows must be ordered and non-overlapping")
    if scatter_orders is None:
        orders = [0] * len(bounds)
    else:
        orders = list(scatter_orders)
        if len(orders) != len(bounds) or any(
            isinstance(order, bool) or int(order) != order or int(order) < 0
            for order in orders
        ):
            raise ValueError(
                "scatter_orders must contain one nonnegative integer per window"
            )
    configure_simind_spectrum(
        connector,
        spectrum,
        window_low_kev=[low for low, _ in bounds],
        window_high_kev=[high for _, high in bounds],
        collimator=collimator,
    )
    energy_kev = (
        reference_energy_kev(spectrum)
        if isinstance(spectrum, EmissionSpectrum)
        else float(np.mean(bounds[0]))
    )
    connector.add_config_value(1, -energy_kev)
    connector.set_energy_windows(
        [low for low, _ in bounds], [high for _, high in bounds], orders
    )
    return bounds


def tew_window_widths(
    windows_kev: Sequence[tuple[float, float]],
    *,
    lower_window: int,
    photopeak_window: int,
    upper_window: int,
) -> tuple[float, float, float]:
    """Return lower, photopeak and upper widths for one-based window indices."""
    indices = (lower_window, photopeak_window, upper_window)
    if any(isinstance(index, bool) or int(index) != index for index in indices):
        raise ValueError("TEW window indices must be integers")
    if any(index < 1 or index > len(windows_kev) for index in indices):
        raise ValueError("TEW window index is outside the configured windows")
    return tuple(
        float(windows_kev[index - 1][1]) - float(windows_kev[index - 1][0])
        for index in indices
    )


def window_component(
    outputs: Mapping[str, Any], window: int, *, kind: str = "total"
) -> np.ndarray:
    """Select a SIMIND per-window parent total, primary, or scatter array.

    A parent-separated run's `total` is that isotope's parent projection,
    which still includes scatter. `primary` is its scatter-free projection.
    """
    if isinstance(window, bool) or int(window) != window or int(window) < 1:
        raise ValueError("window is a one-based positive integer")
    prefixes = {"total": "tot", "primary": "pri", "scatter": "sca"}
    try:
        prefix = prefixes[kind]
    except KeyError as exc:
        raise ValueError("kind must be 'total', 'primary' or 'scatter'") from exc
    key = f"{prefix}_w{int(window)}"
    if key not in outputs:
        raise KeyError(f"SIMIND output is missing {key!r}")
    value = outputs[key]
    return np.asarray(getattr(value, "projection", value), dtype=np.float64)


def parent_component_sums(
    outputs_by_isotope: Mapping[str, Mapping[str, Any]], window: int
) -> dict[str, np.ndarray]:
    """Sum independent-parent totals, primaries and scatter for one window.

    The returned ``parent_total`` includes each isotope's scatter. It describes
    parent attribution and must not be labelled as a primary projection.
    """
    if not outputs_by_isotope:
        raise ValueError("at least one independent parent output is required")
    totals = [
        window_component(output, window, kind="total")
        for output in outputs_by_isotope.values()
    ]
    primaries = [
        window_component(output, window, kind="primary")
        for output in outputs_by_isotope.values()
    ]
    scatters = [
        window_component(output, window, kind="scatter")
        for output in outputs_by_isotope.values()
    ]
    shape = totals[0].shape
    if any(array.shape != shape for array in (*totals, *primaries, *scatters)):
        raise ValueError("independent parent projection grids do not match")
    return {
        "parent_total": np.sum(totals, axis=0),
        "primary": np.sum(primaries, axis=0),
        "scatter": np.sum(scatters, axis=0),
    }


def tew_comparator(
    outputs: Mapping[str, Any],
    *,
    lower_window: int,
    photopeak_window: int,
    upper_window: int,
    lower_width_kev: float,
    photopeak_width_kev: float,
    upper_width_kev: float,
) -> dict[str, Any]:
    """Form the standard clipped TEW comparator from three parent-total windows."""
    from simind_python_connector.utils.projection_metrics import tew_correction

    lower = window_component(outputs, lower_window, kind="total")
    photopeak = window_component(outputs, photopeak_window, kind="total")
    upper = window_component(outputs, upper_window, kind="total")
    scatter, corrected, clipped_counts, clipped_pixels = tew_correction(
        photopeak,
        lower,
        upper,
        lower_width_kev=lower_width_kev,
        photopeak_width_kev=photopeak_width_kev,
        upper_width_kev=upper_width_kev,
    )
    return {
        "photopeak_parent_total": photopeak,
        "tew_scatter_estimate": scatter,
        "tew_corrected": corrected,
        "clipped_count_fraction": clipped_counts,
        "clipped_pixel_fraction": clipped_pixels,
    }
