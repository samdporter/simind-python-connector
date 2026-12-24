"""Y-90 bremsstrahlung built on SIMIND's own ``y90.isd``.

SIMIND's file sets the photon energies and photons per decay. This module only
decides where the photons are emitted: internal bremsstrahlung (IB) at the decay,
external bremsstrahlung (EB) up to about 1 cm away. The share of each and the EB
distances come from :mod:`simind_python_connector.isd_calculator`.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Optional, Sequence, Union

import numpy as np

from simind_python_connector import isd_calculator
from simind_python_connector.connectors.python_connector import find_simind_file
from simind_python_connector.physics import (
    BremsstrahlungTable,
    EmissionComponent,
    EmissionSpectrum,
    apply_isotropic_wepl_transport,
    build_bremsstrahlung_components,
    build_bremsstrahlung_spectrum,
    configure_simind_spectrum,
    read_isd,
    run_multi_component,
)


@lru_cache(maxsize=1)
def _calculated() -> BremsstrahlungTable:
    """Return the calculated Y-90 bremsstrahlung."""
    return isd_calculator.calculate(
        "y90", [(2278.5, 1.0)], daughter_z=40, unique_first_forbidden=True
    )


@lru_cache(maxsize=8)
def _split_simind_spectrum(path: Path, ib_scale: float) -> BremsstrahlungTable:
    """Split the photons of a SIMIND ``.isd`` file into EB and IB."""
    total = read_isd(path)
    if total.mode != "continuous":
        raise ValueError(f"{path} is not a continuous spectrum")
    calculated = _calculated()
    ratio = ib_scale * calculated.ib_photons_per_decay
    share = ratio / (calculated.eb_photons_per_decay + ratio)
    centres = calculated.eb_spectrum_kev + calculated.bin_width_kev / 2.0
    ib_share = np.interp(total.energies_kev + total.bin_width_kev / 2.0, centres, share)
    return replace(
        calculated,
        eb_spectrum_kev=total.energies_kev,
        eb_photons_per_decay=total.yields_per_decay * (1.0 - ib_share),
        ib_photons_per_decay=total.yields_per_decay * ib_share,
        ib_fraction_knots_kev=total.energies_kev,
        ib_fraction_values=ib_share,
        bin_width_kev=total.bin_width_kev,
        references={**calculated.references, "spectrum": str(path)},
    )


def y90_table(
    ib_scale: float = 1.0, isd_path: Optional[Union[str, Path]] = None
) -> BremsstrahlungTable:
    """Return SIMIND's Y-90 spectrum split into EB and IB, with EB distances.

    ``ib_scale`` multiplies the calculated IB before the split; EB + IB always
    equals the file. ``isd_path`` replaces SIMIND's ``y90.isd``.
    """
    if not math.isfinite(ib_scale) or ib_scale < 0.0:
        raise ValueError(f"ib_scale must be finite and >= 0, got {ib_scale!r}")
    path = find_simind_file("y90.isd") if isd_path is None else Path(isd_path)
    return _split_simind_spectrum(path.resolve(), float(ib_scale))


@dataclass(frozen=True)
class Y90Spectrum:
    """Discretised Y-90 bremsstrahlung emission spectrum (photons / decay / bin)."""

    component: str
    energies_kev: np.ndarray
    eb_yield: np.ndarray
    ib_yield: np.ndarray
    total_yield: np.ndarray
    ib_scale: float = 1.0
    bin_width_kev: float = 1.0

    def to_emission_spectrum(self, name: Optional[str] = None) -> EmissionSpectrum:
        """Convert to an isotope-agnostic :class:`EmissionSpectrum`."""
        return EmissionSpectrum(
            name=name if name is not None else f"y90_{self.component}",
            energies_kev=self.energies_kev.copy(),
            yields_per_decay=self.total_yield.copy(),
            mode="continuous",
            bin_width_kev=self.bin_width_kev,
            metadata={
                "component": self.component,
                "ib_scale": self.ib_scale,
                "eb_yield": self.eb_yield.copy(),
                "ib_yield": self.ib_yield.copy(),
            },
        )

    @property
    def photons_per_decay(self) -> float:
        """Total photons per Y-90 decay across the included energy bins."""
        return float(np.sum(self.total_yield))

    @property
    def eb_photons_per_decay(self) -> float:
        """External bremsstrahlung photons per decay across included bins."""
        return float(np.sum(self.eb_yield))

    @property
    def ib_photons_per_decay(self) -> float:
        """Internal bremsstrahlung photons per decay across included bins."""
        return float(np.sum(self.ib_yield))

    def ib_fraction_in_window(self, low_kev: float, high_kev: float) -> float:
        """Return ``IB / (EB + IB)`` summed over bins within ``[low_kev, high_kev]``."""
        if high_kev < low_kev:
            raise ValueError(f"high_kev ({high_kev}) must be >= low_kev ({low_kev})")
        mask = (self.energies_kev >= low_kev) & (self.energies_kev <= high_kev)
        eb_sum = float(np.sum(self.eb_yield[mask]))
        ib_sum = float(np.sum(self.ib_yield[mask]))
        total = eb_sum + ib_sum
        if total <= 0.0:
            raise ValueError(
                f"No spectrum bins fall in energy window [{low_kev}, {high_kev}] keV"
            )
        return ib_sum / total

    def format_isd(self) -> str:
        """Format as a SIMIND ``.isd`` file **without** ``BREMSSTRAHLUNG=``."""
        return self.to_emission_spectrum().format_isd()

    def write_isd(self, path: Union[str, Path]) -> Path:
        """Write this spectrum to a SIMIND ``.isd`` file and return its path."""
        return self.to_emission_spectrum().write_isd(path)


def _wrap_y90_spectrum(spec: EmissionSpectrum, ib_scale: float) -> Y90Spectrum:
    return Y90Spectrum(
        component=str(spec.metadata["component"]),
        energies_kev=spec.energies_kev,
        eb_yield=spec.metadata["eb_yield"],
        ib_yield=spec.metadata["ib_yield"],
        total_yield=spec.yields_per_decay,
        ib_scale=ib_scale,
        bin_width_kev=spec.bin_width_kev,
    )


def build_y90_spectrum(
    component: str = "ebib",
    *,
    ib_scale: float = 1.0,
    min_energy_kev: float = 30.0,
    max_energy_kev: Optional[float] = None,
    isd_path: Optional[Union[str, Path]] = None,
) -> Y90Spectrum:
    """Return the EB, IB or combined (``"ebib"``) part of SIMIND's Y-90 spectrum.

    See :func:`y90_table` for ``ib_scale`` and ``isd_path``.
    """
    spec = build_bremsstrahlung_spectrum(
        y90_table(ib_scale, isd_path),
        component=component,
        min_energy_kev=min_energy_kev,
        max_energy_kev=max_energy_kev,
    )
    return _wrap_y90_spectrum(spec, ib_scale)


def y90_components(
    *,
    ib_scale: float = 1.0,
    min_energy_kev: float = 60.0,
    max_energy_kev: Optional[float] = None,
    include_tissue_yield: bool = True,
    tissue_yield_map: Optional[np.ndarray] = None,
    carrier_eb_scale: float = 1.0,
    isd_path: Optional[Union[str, Path]] = None,
) -> tuple[EmissionComponent, EmissionComponent]:
    """Return Y-90 ``(eb_component, ib_component)`` for :func:`run_multi_component`."""
    return build_bremsstrahlung_components(
        y90_table(ib_scale, isd_path),
        min_energy_kev=min_energy_kev,
        max_energy_kev=max_energy_kev,
        include_tissue_yield=include_tissue_yield,
        tissue_yield_map=tissue_yield_map,
        carrier_eb_scale=carrier_eb_scale,
    )


def tissue_eb_yield_from_density(density_g_cm3: Any) -> np.ndarray:
    """Return Lim et al. (2018) EB yield multiplier from physical density (g/cm^3)."""
    return _calculated().eb_yield_model.evaluate_density(density_g_cm3)


def tissue_eb_yield_from_hu(hu: Any, *, include_adipose: bool = True) -> np.ndarray:
    """Return Lim et al. (2018) EB yield multiplier from CT Hounsfield Units."""
    if include_adipose:
        return _calculated().eb_yield_model.evaluate_hu(hu)
    ty = isd_calculator._data()["tissue_eb_yield"]
    return np.interp(
        np.asarray(hu, dtype=np.float64),
        np.asarray(ty["hu_no_adipose"], dtype=np.float64),
        np.asarray(ty["hu_no_adipose_multiplier"], dtype=np.float64),
    )


@dataclass(frozen=True)
class Y90EmissionMaps:
    """Effective Y-90 bremsstrahlung emission maps and activity scaling factors."""

    eb_map: np.ndarray
    ib_map: np.ndarray
    combined_map: np.ndarray
    eb_activity_scale: float
    ib_activity_scale: float
    combined_activity_scale: float
    ib_fraction: float


def apply_isotropic_beta_range(
    activity_zyx: Any,
    density_g_cm3_zyx: Any,
    voxel_size_mm: Sequence[float],
    *,
    ib_fraction: Optional[float] = None,
    window_kev: tuple[float, float] = (75.0, 225.0),
    ib_scale: float = 1.0,
    include_tissue_yield: bool = True,
    include_density_range: bool = True,
    tissue_yield_map: Optional[Any] = None,
    num_directions: int = 32,
    max_wepl_cm: float = 1.2,
    max_physical_cm: float = 5.0,
    step_voxels: float = 0.35,
    min_density_g_cm3: float = 0.01,
    carrier_eb_scale: float = 1.0,
    legacy_transport: bool = False,
) -> Y90EmissionMaps:
    """Spread Y-90 EB activity isotropically using density-scaled WEPL stepping.

    ``combined_map`` weights EB and IB by emitted photons, so its absolute counts
    are approximate when tissue changes the EB yield. Use
    :func:`run_y90_two_component` for absolute counts.

    Set ``legacy_transport`` to reproduce the original v2.1.0 EB deposition
    when comparing against a reference generated with that implementation.
    """
    if not math.isfinite(carrier_eb_scale) or carrier_eb_scale < 0.0:
        raise ValueError(
            f"carrier_eb_scale must be finite and >= 0, got {carrier_eb_scale!r}"
        )
    if ib_fraction is None:
        ib_frac = build_y90_spectrum("ebib", ib_scale=ib_scale).ib_fraction_in_window(
            window_kev[0], window_kev[1]
        )
    else:
        ib_frac = float(ib_fraction)
        if not (0.0 <= ib_frac <= 1.0):
            raise ValueError(f"ib_fraction must be in [0, 1], got {ib_frac!r}")

    ib_map = np.maximum(np.asarray(activity_zyx, dtype=np.float64), 0.0).copy()
    act_sum = float(np.sum(ib_map))
    if act_sum <= 0.0 or ib_frac >= 1.0:
        eb_map = np.zeros_like(ib_map)
        comb = ib_frac * ib_map
        return Y90EmissionMaps(
            eb_map=eb_map,
            ib_map=ib_map,
            combined_map=comb,
            eb_activity_scale=0.0,
            ib_activity_scale=1.0 if act_sum > 0.0 else 0.0,
            combined_activity_scale=float(np.sum(comb) / act_sum)
            if act_sum > 0.0
            else 0.0,
            ib_fraction=ib_frac,
        )

    tbl = _calculated()
    eb_map, eb_scale = apply_isotropic_wepl_transport(
        ib_map,
        density_g_cm3_zyx,
        voxel_size_mm,
        range_cdf=tbl.eb_range_cdf,
        yield_model=tbl.eb_yield_model if include_tissue_yield else None,
        tissue_yield_map=tissue_yield_map,
        include_density_range=include_density_range,
        num_directions=num_directions,
        max_wepl_cm=max_wepl_cm,
        max_physical_cm=max_physical_cm,
        step_voxels=step_voxels,
        min_density_g_cm3=min_density_g_cm3,
        yield_scale=carrier_eb_scale,
        legacy_transport=legacy_transport,
    )
    combined_map = ib_frac * ib_map + (1.0 - ib_frac) * eb_map
    return Y90EmissionMaps(
        eb_map=eb_map,
        ib_map=ib_map,
        combined_map=combined_map,
        eb_activity_scale=eb_scale,
        ib_activity_scale=1.0,
        combined_activity_scale=float(np.sum(combined_map)) / act_sum,
        ib_fraction=ib_frac,
    )


def configure_y90_simind(
    connector: Any,
    *,
    source: Optional[Any] = None,
    density: Optional[Any] = None,
    voxel_size_mm: Union[float, Sequence[float]] = 4.0,
    activity_mbq: Optional[float] = None,
    time_per_projection_s: float = 1.0,
    component: str = "ebib",
    ib_scale: float = 1.0,
    min_energy_kev: float = 60.0,
    max_energy_kev: Optional[float] = None,
    window_low_kev: Sequence[float] = (75.0,),
    window_high_kev: Sequence[float] = (225.0,),
    backscatter_cm: Optional[float] = None,
    collimator: Optional[str] = "ma-mlegp",
    isd_prefix: Optional[str] = None,
    isd_path: Optional[Union[str, Path]] = None,
    **beta_range_kwargs: Any,
) -> Y90Spectrum:
    """Set up a Y-90 simulation: source, activity, spectrum and energy windows.

    Pass the activity map as ``source`` (z, y, x), ``density`` in g/cm^3 and
    ``activity_mbq``. EB is moved away from the decay before the source is
    written, so do not call ``configure_voxel_phantom`` or ``set_activity``
    yourself. One SIMIND run then covers EB and IB, sharing the average EB:IB
    ratio of the energy windows. :func:`run_y90_two_component` runs them
    separately instead.

    Without ``source``, only the spectrum and windows are set and EB stays at the
    decay; this warns for the combined spectrum. ``beta_range_kwargs`` go to
    :func:`apply_isotropic_beta_range`.
    """
    spec = build_y90_spectrum(
        component=component,
        ib_scale=ib_scale,
        min_energy_kev=min_energy_kev,
        max_energy_kev=max_energy_kev,
        isd_path=isd_path,
    )
    if source is None:
        if density is not None or activity_mbq is not None or beta_range_kwargs:
            raise ValueError("density and activity_mbq need source")
        if component == "ebib":
            warnings.warn(
                "External bremsstrahlung stays at the decay. Pass source, density "
                "and activity_mbq to move it.",
                UserWarning,
                stacklevel=2,
            )
    else:
        if component != "ebib":
            raise ValueError('source needs component="ebib"')
        if density is None or activity_mbq is None:
            raise ValueError("source needs density and activity_mbq")
        if hasattr(connector, "python_connector"):
            raise ValueError("source needs a SimindPythonConnector, not an adaptor")
        voxel = (
            (float(voxel_size_mm),) * 3
            if np.ndim(voxel_size_mm) == 0
            else tuple(voxel_size_mm)
        )
        maps = apply_isotropic_beta_range(
            source,
            density,
            voxel,
            ib_fraction=spec.ib_fraction_in_window(
                min(window_low_kev), max(window_high_kev)
            ),
            **beta_range_kwargs,
        )
        connector.configure_voxel_phantom(
            maps.combined_map, density, voxel_size_mm, mu_map_type="density"
        )
        connector.set_activity(
            activity_mbq * maps.combined_activity_scale, time_per_projection_s
        )
    prefix = isd_prefix or f"y90_{component}"
    configure_simind_spectrum(
        connector,
        spec.to_emission_spectrum(name=prefix),
        window_low_kev=window_low_kev,
        window_high_kev=window_high_kev,
        backscatter_cm=backscatter_cm,
        collimator=collimator,
        isd_prefix=prefix,
    )
    return spec


@dataclass(frozen=True)
class Y90TwoComponentResult:
    """Combined and per-component outputs from a two-component Y-90 run."""

    total_outputs: dict[str, Any]
    eb_outputs: dict[str, Any]
    ib_outputs: dict[str, Any]
    maps: Y90EmissionMaps
    eb_spectrum: Y90Spectrum
    ib_spectrum: Y90Spectrum


def run_y90_two_component(
    run_component_fn: Callable[[str, np.ndarray, Y90Spectrum, float], dict[str, Any]],
    activity_zyx: Any,
    density_g_cm3_zyx: Any,
    voxel_size_mm: Sequence[float],
    *,
    total_activity_mbq: float,
    ib_scale: float = 1.0,
    min_energy_kev: float = 60.0,
    max_energy_kev: Optional[float] = None,
    window_kev: tuple[float, float] = (75.0, 225.0),
    include_tissue_yield: bool = True,
    tissue_yield_map: Optional[np.ndarray] = None,
    carrier_eb_scale: float = 1.0,
    isd_path: Optional[Union[str, Path]] = None,
    **beta_range_kwargs: Any,
) -> Y90TwoComponentResult:
    """Run exact two-component Y-90 simulation via :func:`run_multi_component`."""
    eb_comp, ib_comp = y90_components(
        ib_scale=ib_scale,
        min_energy_kev=min_energy_kev,
        max_energy_kev=max_energy_kev,
        include_tissue_yield=include_tissue_yield,
        tissue_yield_map=tissue_yield_map,
        carrier_eb_scale=carrier_eb_scale,
        isd_path=isd_path,
    )
    eb_spec = _wrap_y90_spectrum(eb_comp.spectrum, ib_scale)
    ib_spec = _wrap_y90_spectrum(ib_comp.spectrum, ib_scale)
    spec_lookup = {"eb": eb_spec, "ib": ib_spec}
    eb_yield = eb_comp.spectrum.yield_in_window(*window_kev)
    ib_yield = ib_comp.spectrum.yield_in_window(*window_kev)
    window_yield = eb_yield + ib_yield
    if window_yield <= 0.0:
        raise ValueError(f"No photon yield in energy window {window_kev} keV")
    ib_frac = ib_yield / window_yield

    multi = run_multi_component(
        lambda name, src, _spec, act_mbq: run_component_fn(
            name, src, spec_lookup[name], act_mbq
        ),
        (eb_comp, ib_comp),
        activity_zyx,
        density_g_cm3_zyx,
        voxel_size_mm,
        total_activity_mbq=total_activity_mbq,
        **beta_range_kwargs,
    )

    eb_map = multi.component_maps["eb"]
    ib_map = multi.component_maps["ib"]
    combined_map = ib_frac * ib_map + (1.0 - ib_frac) * eb_map
    act_sum = float(np.sum(ib_map))
    maps = Y90EmissionMaps(
        eb_map=eb_map,
        ib_map=ib_map,
        combined_map=combined_map,
        eb_activity_scale=multi.component_scales["eb"],
        ib_activity_scale=multi.component_scales["ib"],
        combined_activity_scale=(float(np.sum(combined_map)) / act_sum)
        if act_sum > 0.0
        else 0.0,
        ib_fraction=ib_frac,
    )
    return Y90TwoComponentResult(
        total_outputs=multi.total_outputs,
        eb_outputs=multi.component_outputs["eb"],
        ib_outputs=multi.component_outputs["ib"],
        maps=maps,
        eb_spectrum=eb_spec,
        ib_spectrum=ib_spec,
    )


__all__ = [
    "Y90EmissionMaps",
    "Y90Spectrum",
    "Y90TwoComponentResult",
    "apply_isotropic_beta_range",
    "build_y90_spectrum",
    "configure_y90_simind",
    "run_y90_two_component",
    "tissue_eb_yield_from_density",
    "tissue_eb_yield_from_hu",
    "y90_components",
    "y90_table",
]
