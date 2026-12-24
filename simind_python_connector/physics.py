"""Isotope-agnostic emission, range, tissue-yield, and multi-component transport.

Pure NumPy + stdlib only (no optional dependencies). Designed so any
``beta-`` bremsstrahlung emitter or multi-daughter decay chain (such as
Y-90, Ho-166, Lu-177, or Ac-225) can be described declaratively from data tables
and simulated with SIMIND.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Optional, Sequence, Union

import numpy as np

from simind_python_connector.connectors.python_connector import (
    ProjectionResult,
    find_simind_file,
)
from simind_python_connector.core.config import RuntimeSwitches
from simind_python_connector.core.types import ScoringRoutine
from simind_python_connector.data import data_path
from simind_python_connector.utils.interfile import normalise_key
from simind_python_connector.utils.simind_utils import (
    validate_energy_window_prefix,
    validate_energy_windows,
)


_VALID_SPECTRUM_MODES = ("continuous", "discrete")
_VALID_BREM_COMPONENTS = ("ebib", "eb", "ib")
_GOLDEN_ANGLE = math.pi * (3.0 - math.sqrt(5.0))


@dataclass(frozen=True)
class EmissionSpectrum:
    """Discretised photon emission spectrum (continuous or discrete lines).

    Attributes:
        name: Short identifier (also used as default ``.isd`` file stem).
        energies_kev: 1D photon energies in keV.
        yields_per_decay: 1D photon yields per parent decay (same shape).
        mode: ``"continuous"`` (writes ``CONTINUOUS=<bin_width_kev>`` header)
            or ``"discrete"`` (line emissions, no ``CONTINUOUS=`` header).
        bin_width_kev: Energy bin width in keV for ``"continuous"`` spectra.
        metadata: Optional free-form provenance/component metadata.
    """

    name: str
    energies_kev: np.ndarray
    yields_per_decay: np.ndarray
    mode: str = "continuous"
    bin_width_kev: Optional[float] = 10.0
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.mode not in _VALID_SPECTRUM_MODES:
            raise ValueError(
                f"mode must be one of {_VALID_SPECTRUM_MODES}, got {self.mode!r}"
            )
        e = np.asarray(self.energies_kev, dtype=np.float64)
        y = np.asarray(self.yields_per_decay, dtype=np.float64)
        if e.ndim != 1 or y.ndim != 1 or e.shape != y.shape or e.size == 0:
            raise ValueError(
                "energies_kev and yields_per_decay must be non-empty 1D arrays "
                "with identical shape"
            )
        if not np.all(np.isfinite(e)) or np.any(e < 0.0):
            raise ValueError("energies_kev must be finite and >= 0")
        if not np.all(np.isfinite(y)) or np.any(y < 0.0):
            raise ValueError("yields_per_decay must be finite and >= 0")
        if self.mode == "continuous":
            if (
                self.bin_width_kev is None
                or not math.isfinite(self.bin_width_kev)
                or self.bin_width_kev <= 0.0
            ):
                raise ValueError(
                    "bin_width_kev must be finite and > 0 for continuous spectra"
                )
        object.__setattr__(self, "energies_kev", e)
        object.__setattr__(self, "yields_per_decay", y)

    @property
    def photons_per_decay(self) -> float:
        """Total photons per decay across all spectrum entries."""
        return float(np.sum(self.yields_per_decay))

    def yield_in_window(self, low_kev: float, high_kev: float) -> float:
        """Sum photon yields whose energy falls within ``[low_kev, high_kev]``."""
        if high_kev < low_kev:
            raise ValueError(f"high_kev ({high_kev}) must be >= low_kev ({low_kev})")
        mask = (self.energies_kev >= float(low_kev)) & (
            self.energies_kev <= float(high_kev)
        )
        return float(np.sum(self.yields_per_decay[mask]))

    def truncate(
        self,
        min_energy_kev: float = 0.0,
        max_energy_kev: Optional[float] = None,
    ) -> "EmissionSpectrum":
        """Return a new spectrum restricted to ``[min_energy_kev, max_energy_kev]``."""
        if not math.isfinite(min_energy_kev) or min_energy_kev < 0.0:
            raise ValueError(
                f"min_energy_kev must be finite and >= 0, got {min_energy_kev!r}"
            )
        if max_energy_kev is not None and (
            not math.isfinite(max_energy_kev) or max_energy_kev < min_energy_kev
        ):
            raise ValueError(
                f"max_energy_kev must be finite and >= min_energy_kev "
                f"({min_energy_kev}), got {max_energy_kev!r}"
            )
        mask = self.energies_kev >= float(min_energy_kev)
        if max_energy_kev is not None:
            mask &= self.energies_kev <= float(max_energy_kev)
        if not np.any(mask):
            raise ValueError(
                f"No spectrum entries in [{min_energy_kev}, {max_energy_kev}] keV"
            )
        new_meta = dict(self.metadata)
        for key in ("eb_yield", "ib_yield"):
            if key in new_meta and isinstance(new_meta[key], np.ndarray):
                new_meta[key] = new_meta[key][mask].copy()
        return EmissionSpectrum(
            name=self.name,
            energies_kev=self.energies_kev[mask].copy(),
            yields_per_decay=self.yields_per_decay[mask].copy(),
            mode=self.mode,
            bin_width_kev=self.bin_width_kev,
            metadata=new_meta,
        )

    def scaled(
        self, factor: float, *, name: Optional[str] = None
    ) -> "EmissionSpectrum":
        """Return a copy with yields multiplied by ``factor``."""
        f = float(factor)
        if not math.isfinite(f) or f < 0.0:
            raise ValueError(f"factor must be finite and >= 0, got {factor!r}")
        new_meta = dict(self.metadata)
        for key in ("eb_yield", "ib_yield"):
            if key in new_meta and isinstance(new_meta[key], np.ndarray):
                new_meta[key] = new_meta[key] * f
        return EmissionSpectrum(
            name=name if name is not None else self.name,
            energies_kev=self.energies_kev.copy(),
            yields_per_decay=self.yields_per_decay * f,
            mode=self.mode,
            bin_width_kev=self.bin_width_kev,
            metadata=new_meta,
        )

    def combine(
        self, other: "EmissionSpectrum", *, name: Optional[str] = None
    ) -> "EmissionSpectrum":
        """Sum two spectra sharing identical mode, bin width, and energy grid."""
        if self.mode != other.mode or self.bin_width_kev != other.bin_width_kev:
            raise ValueError(
                "Cannot combine spectra with different mode or bin_width_kev"
            )
        if self.energies_kev.shape != other.energies_kev.shape or not np.allclose(
            self.energies_kev, other.energies_kev
        ):
            raise ValueError("Cannot combine spectra with different energy grids")
        return EmissionSpectrum(
            name=name if name is not None else f"{self.name}+{other.name}",
            energies_kev=self.energies_kev.copy(),
            yields_per_decay=self.yields_per_decay + other.yields_per_decay,
            mode=self.mode,
            bin_width_kev=self.bin_width_kev,
            metadata={"combined_from": (self.name, other.name)},
        )

    def format_isd(self) -> str:
        """Format as a SIMIND ``.isd`` file **without** ``BREMSSTRAHLUNG=``.

        Spatial beta transport is handled separately by
        :func:`apply_isotropic_wepl_transport`.
        """
        lines: list[str] = []
        if self.mode == "continuous":
            assert self.bin_width_kev is not None
            bw = float(self.bin_width_kev)
            bw_str = f"{bw:.1f}" if bw.is_integer() else f"{bw:g}"
            lines.append(f"CONTINUOUS={bw_str}")
            for energy, abundance in zip(self.energies_kev, self.yields_per_decay):
                lines.append(f"{energy:.4E}\t{abundance:.4E}")
        else:
            for energy, abundance in zip(self.energies_kev, self.yields_per_decay):
                lines.append(f"{energy:.4f}\t{abundance:.4E}")
        return "\n".join(lines) + "\n"

    def write_isd(self, path: Union[str, Path]) -> Path:
        """Write this spectrum to a SIMIND ``.isd`` file and return its path."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(self.format_isd(), encoding="utf-8")
        return out_path


def read_isd(source: Union[str, Path]) -> EmissionSpectrum:
    """Read a SIMIND ``.isd`` file.

    ``source`` is a path, or the name of an isotope file in SIMIND's ``smc_dir``
    such as ``"y90"``, ``"fr221"`` or ``"bi213"``.
    """
    path = Path(source)
    if path.suffix != ".isd":
        path = find_simind_file(f"{source}.isd")
    width = None
    rows = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.split("#", 1)[0].strip()
        if line.upper().startswith("CONTINUOUS="):
            width = float(line.split("=", 1)[1])
        elif line and "=" not in line and ":" not in line:
            rows.append([float(value) for value in line.split()[:2]])
    if not rows:
        raise ValueError(f"{path} contains no photon energies")
    energies, yields = np.array(rows).T
    return EmissionSpectrum(
        name=path.stem,
        energies_kev=energies,
        yields_per_decay=yields,
        mode="discrete" if width is None else "continuous",
        bin_width_kev=width,
        metadata={"source": str(path)},
    )


@dataclass(frozen=True)
class RadialRangeCDF:
    """Isotropic radial emission CDF in unit-density water (``r`` in cm)."""

    r_water_cm: np.ndarray
    cdf: np.ndarray
    name: str = ""

    def __post_init__(self) -> None:
        r = np.asarray(self.r_water_cm, dtype=np.float64)
        c = np.asarray(self.cdf, dtype=np.float64)
        if r.ndim != 1 or c.ndim != 1 or r.shape != c.shape or r.size == 0:
            raise ValueError(
                "r_water_cm and cdf must be non-empty 1D arrays with identical shape"
            )
        if not np.all(np.isfinite(r)) or r[0] != 0.0 or np.any(np.diff(r) < 0.0):
            raise ValueError("r_water_cm must be finite, non-decreasing, start at 0.0")
        if (
            not np.all(np.isfinite(c))
            or np.any(c < 0.0)
            or np.any(c > 1.0)
            or np.any(np.diff(c) < 0.0)
            or not math.isclose(float(c[-1]), 1.0, rel_tol=0.0, abs_tol=1e-6)
        ):
            raise ValueError("cdf must be finite, non-decreasing in [0, 1], end at 1.0")
        object.__setattr__(self, "r_water_cm", r)
        object.__setattr__(self, "cdf", c)

    @classmethod
    def zero_range(cls, name: str = "zero") -> "RadialRangeCDF":
        """Return a zero-range (point-emission) CDF."""
        return cls(
            r_water_cm=np.array([0.0], dtype=np.float64),
            cdf=np.array([1.0], dtype=np.float64),
            name=name,
        )

    @property
    def is_zero_range(self) -> bool:
        """True when all emissions occur at the decay site (``r == 0``)."""
        return self.r_water_cm.size <= 1 or float(self.r_water_cm[-1]) <= 0.0

    @property
    def mean_radius_mm(self) -> float:
        """Expected 3D radius in unit-density water, in millimetres."""
        if self.is_zero_range:
            return 0.0
        dp = np.diff(self.cdf)
        r_mid = 0.5 * (self.r_water_cm[:-1] + self.r_water_cm[1:])
        return float(np.sum(dp * r_mid)) * 10.0


@dataclass(frozen=True)
class TissueYieldModel:
    """Piecewise-linear tissue-dependent emission yield multiplier."""

    name: str
    density_g_cm3: np.ndarray
    density_multiplier: np.ndarray
    hu_knots: Optional[np.ndarray] = None
    hu_multiplier: Optional[np.ndarray] = None

    def __post_init__(self) -> None:
        d = np.asarray(self.density_g_cm3, dtype=np.float64)
        dm = np.asarray(self.density_multiplier, dtype=np.float64)
        if d.ndim != 1 or dm.ndim != 1 or d.shape != dm.shape or d.size == 0:
            raise ValueError(
                "density_g_cm3 and density_multiplier must be matching 1D arrays"
            )
        object.__setattr__(self, "density_g_cm3", d)
        object.__setattr__(self, "density_multiplier", dm)
        if (self.hu_knots is None) != (self.hu_multiplier is None):
            raise ValueError("Provide both hu_knots and hu_multiplier, or neither")
        if self.hu_knots is not None and self.hu_multiplier is not None:
            hk = np.asarray(self.hu_knots, dtype=np.float64)
            hm = np.asarray(self.hu_multiplier, dtype=np.float64)
            if hk.ndim != 1 or hm.ndim != 1 or hk.shape != hm.shape or hk.size == 0:
                raise ValueError(
                    "hu_knots and hu_multiplier must be matching 1D arrays"
                )
            object.__setattr__(self, "hu_knots", hk)
            object.__setattr__(self, "hu_multiplier", hm)

    @classmethod
    def uniform(cls, value: float = 1.0, name: str = "uniform") -> "TissueYieldModel":
        """Return a constant tissue-independent yield model."""
        v = float(value)
        return cls(
            name=name,
            density_g_cm3=np.array([0.0, 2.0], dtype=np.float64),
            density_multiplier=np.array([v, v], dtype=np.float64),
            hu_knots=np.array([-1000.0, 2000.0], dtype=np.float64),
            hu_multiplier=np.array([v, v], dtype=np.float64),
        )

    def evaluate_density(self, density_g_cm3: Any) -> np.ndarray:
        """Evaluate yield multiplier from physical density (g/cm^3)."""
        return np.interp(
            np.asarray(density_g_cm3, dtype=np.float64),
            self.density_g_cm3,
            self.density_multiplier,
        )

    def evaluate_hu(self, hu: Any) -> np.ndarray:
        """Evaluate yield multiplier from CT Hounsfield Units."""
        if self.hu_knots is None or self.hu_multiplier is None:
            raise ValueError(f"TissueYieldModel {self.name!r} defines no HU curve")
        return np.interp(
            np.asarray(hu, dtype=np.float64),
            self.hu_knots,
            self.hu_multiplier,
        )


def _antipodal_fibonacci_directions(num_directions: int) -> np.ndarray:
    """Return ``(N, 3)`` unit vectors in ``(z, y, x)`` with exact zero vector sum."""
    if num_directions < 2 or num_directions % 2 != 0:
        raise ValueError(
            f"num_directions must be an even integer >= 2, got {num_directions!r}"
        )
    half = num_directions // 2
    idx = np.arange(half, dtype=np.float64) + 0.5
    z = idx / half
    r = np.sqrt(np.maximum(1.0 - z * z, 0.0))
    phi = _GOLDEN_ANGLE * np.arange(half, dtype=np.float64)
    hemi = np.column_stack([z, r * np.sin(phi), r * np.cos(phi)])
    return np.vstack([hemi, -hemi])


def _trilinear_sample(
    volume: np.ndarray,
    pz: np.ndarray,
    py: np.ndarray,
    px: np.ndarray,
) -> np.ndarray:
    """Trilinearly interpolate ``volume`` at voxel coordinates ``(pz, py, px)``."""
    nz, ny, nx = volume.shape
    z0 = np.clip(np.floor(pz).astype(np.int64), 0, nz - 1)
    y0 = np.clip(np.floor(py).astype(np.int64), 0, ny - 1)
    x0 = np.clip(np.floor(px).astype(np.int64), 0, nx - 1)
    z1 = np.minimum(z0 + 1, nz - 1)
    y1 = np.minimum(y0 + 1, ny - 1)
    x1 = np.minimum(x0 + 1, nx - 1)

    fz = np.clip(pz - z0, 0.0, 1.0)
    fy = np.clip(py - y0, 0.0, 1.0)
    fx = np.clip(px - x0, 0.0, 1.0)

    c00 = volume[z0, y0, x0] * (1.0 - fx) + volume[z0, y0, x1] * fx
    c01 = volume[z0, y1, x0] * (1.0 - fx) + volume[z0, y1, x1] * fx
    c10 = volume[z1, y0, x0] * (1.0 - fx) + volume[z1, y0, x1] * fx
    c11 = volume[z1, y1, x0] * (1.0 - fx) + volume[z1, y1, x1] * fx
    c0 = c00 * (1.0 - fy) + c01 * fy
    c1 = c10 * (1.0 - fy) + c11 * fy
    return c0 * (1.0 - fz) + c1 * fz


def _trilinear_splat(
    out: np.ndarray,
    pz: np.ndarray,
    py: np.ndarray,
    px: np.ndarray,
    weights: np.ndarray,
    non_air: Optional[np.ndarray] = None,
) -> None:
    """Deposit weights with the trilinear stencil restricted to tissue if given."""
    if non_air is not None:
        deposited = weights > 0.0
        pz, py, px = pz[deposited], py[deposited], px[deposited]
        # Redistribute each deposition over its tissue neighbours. The local
        # density and emission yield are already accounted for in weights.
        weights = weights[deposited] / _trilinear_sample(non_air, pz, py, px)
    nz, ny, nx = out.shape
    z0 = np.floor(pz).astype(np.int64)
    y0 = np.floor(py).astype(np.int64)
    x0 = np.floor(px).astype(np.int64)
    fz = pz - z0
    fy = py - y0
    fx = px - x0

    for dz in (0, 1):
        zz = z0 + dz
        wz = fz if dz else (1.0 - fz)
        mz = (zz >= 0) & (zz < nz)
        for dy in (0, 1):
            yy = y0 + dy
            wy = fy if dy else (1.0 - fy)
            mzy = mz & (yy >= 0) & (yy < ny)
            for dx in (0, 1):
                xx = x0 + dx
                wx = fx if dx else (1.0 - fx)
                m = mzy & (xx >= 0) & (xx < nx)
                if np.any(m):
                    indices = (zz[m], yy[m], xx[m])
                    local_weights = weights[m] * (wz[m] * wy[m] * wx[m])
                    if non_air is not None:
                        local_weights *= non_air[indices]
                    np.add.at(out, indices, local_weights)


def apply_isotropic_wepl_transport(
    activity_zyx: Any,
    density_g_cm3_zyx: Any,
    voxel_size_mm: Sequence[float],
    range_cdf: Optional[RadialRangeCDF] = None,
    *,
    yield_model: Optional[TissueYieldModel] = None,
    tissue_yield_map: Optional[Any] = None,
    include_density_range: bool = True,
    num_directions: int = 32,
    max_wepl_cm: Optional[float] = None,
    max_physical_cm: float = 5.0,
    step_voxels: float = 0.35,
    min_density_g_cm3: float = 0.01,
    yield_scale: float = 1.0,
    legacy_transport: bool = False,
) -> tuple[np.ndarray, float]:
    """Spread ``activity_zyx`` isotropically via density-scaled WEPL ray stepping.

    Returns ``(emission_map, activity_scale)`` where ``activity_scale`` equals
    ``emission_map.sum() / max(activity_zyx, 0).sum()`` (or ``0.0`` for empty
    sources). When ``range_cdf`` is ``None`` or zero-range, skips ray-marching
    and applies only the local tissue yield / ``yield_scale`` factor.

    ``legacy_transport`` reproduces the original v2.1.0 finite-range deposition
    for comparisons with previously generated projections.
    """
    act = np.maximum(np.asarray(activity_zyx, dtype=np.float64), 0.0)
    rho = np.asarray(density_g_cm3_zyx, dtype=np.float64)
    if act.ndim != 3 or rho.ndim != 3:
        raise ValueError("activity_zyx and density_g_cm3_zyx must be 3D arrays")
    if act.shape != rho.shape:
        raise ValueError(
            f"activity_zyx shape {act.shape} != density_g_cm3_zyx shape {rho.shape}"
        )
    if len(voxel_size_mm) != 3:
        raise ValueError("voxel_size_mm must have length 3: (dz, dy, dx)")
    vox_mm = np.asarray(voxel_size_mm, dtype=np.float64)
    if not np.all(np.isfinite(vox_mm)) or np.any(vox_mm <= 0.0):
        raise ValueError(f"voxel_size_mm must be finite and > 0, got {voxel_size_mm!r}")
    if step_voxels <= 0.0 or max_physical_cm <= 0.0:
        raise ValueError("step_voxels and max_physical_cm must be positive")
    if not math.isfinite(yield_scale) or yield_scale < 0.0:
        raise ValueError(f"yield_scale must be finite and >= 0, got {yield_scale!r}")

    act_sum = float(np.sum(act))
    if act_sum <= 0.0:
        return np.zeros_like(act, dtype=np.float64), 0.0

    non_air = rho >= float(min_density_g_cm3)
    if tissue_yield_map is not None:
        w_raw = np.asarray(tissue_yield_map, dtype=np.float64)
        if w_raw.shape != act.shape:
            raise ValueError(
                f"tissue_yield_map shape {w_raw.shape} != activity shape {act.shape}"
            )
        w_vol = np.where(non_air, w_raw * float(yield_scale), 0.0)
    elif yield_model is not None:
        w_vol = np.where(
            non_air, yield_model.evaluate_density(rho) * float(yield_scale), 0.0
        )
    else:
        w_vol = np.where(non_air, float(yield_scale), 0.0)

    # Zero-range fast path (point emission at the decay site, e.g. IB or gammas).
    if range_cdf is None or range_cdf.is_zero_range:
        if tissue_yield_map is not None or yield_model is not None:
            out_map = act * w_vol
        else:
            out_map = act * float(yield_scale)
        return out_map, float(np.sum(out_map)) / act_sum

    r_edges = range_cdf.r_water_cm
    cdf_edges = range_cdf.cdf
    if max_wepl_cm is None:
        wepl_cap = float(r_edges[-1])
    else:
        if max_wepl_cm <= 0.0:
            raise ValueError("max_wepl_cm must be positive")
        wepl_cap = min(float(max_wepl_cm), float(r_edges[-1]))

    eff_rho = (
        np.where(non_air, rho, 0.0)
        if include_density_range
        else np.where(non_air, 1.0, 0.0)
    )
    out_map = np.zeros_like(act, dtype=np.float64)
    if not legacy_transport:
        point_mass = np.interp(0.0, r_edges, cdf_edges)
        if point_mass > 0.0:
            out_map += point_mass * act * w_vol
    nz, ny, nx = act.shape
    iz, iy, ix = np.nonzero(act > 0.0)
    act_active = act[iz, iy, ix]
    pz0 = iz.astype(np.float64)
    py0 = iy.astype(np.float64)
    px0 = ix.astype(np.float64)

    dirs = _antipodal_fibonacci_directions(num_directions)
    ds_mm = float(np.min(vox_mm)) * float(step_voxels)
    ds_cm = ds_mm / 10.0
    n_steps = max(1, int(math.ceil(float(max_physical_cm) / ds_cm)))
    step_vox = dirs * (ds_mm / vox_mm[None, :])
    ray_scale = act_active / float(num_directions)
    splat_mask = None if legacy_transport else non_air

    for d_idx in range(num_directions):
        dz_s, dy_s, dx_s = step_vox[d_idx]
        if not legacy_transport:
            # Ray endpoints in units of one step. Integrate the partial final
            # step up to the physical half-voxel boundary or the distance cap.
            end = np.full(act_active.shape, float(max_physical_cm) / ds_cm)
            for start, delta, size in zip(
                (pz0, py0, px0), (dz_s, dy_s, dx_s), (nz, ny, nx)
            ):
                if delta != 0.0:
                    boundary = size - 0.5 if delta > 0.0 else -0.5
                    np.minimum(end, (boundary - start) / delta, out=end)
        wepl = np.zeros(act_active.shape, dtype=np.float64)
        alive = np.ones(act_active.shape, dtype=bool)
        for step in range(n_steps):
            if not np.any(alive):
                break
            idx_alive = np.nonzero(alive)[0]
            if legacy_transport:
                mid = step + 0.5
                step_cm = ds_cm
            else:
                step_end = np.minimum(end[idx_alive], step + 1)
                mid = (step + step_end) * 0.5
                step_cm = (step_end - step) * ds_cm
            pz = pz0[idx_alive] + mid * dz_s
            py = py0[idx_alive] + mid * dy_s
            px = px0[idx_alive] + mid * dx_s

            if legacy_transport:
                in_bounds = (
                    (pz >= 0.0)
                    & (pz <= nz - 1)
                    & (py >= 0.0)
                    & (py <= ny - 1)
                    & (px >= 0.0)
                    & (px <= nx - 1)
                )
                if not np.any(in_bounds):
                    alive[idx_alive] = False
                    break
                if not np.all(in_bounds):
                    alive[idx_alive[~in_bounds]] = False
                    idx_alive = idx_alive[in_bounds]
                    pz = pz[in_bounds]
                    py = py[in_bounds]
                    px = px[in_bounds]
            else:
                # Hold the edge sample constant within the half-voxel margin.
                pz = np.clip(pz, 0.0, nz - 1)
                py = np.clip(py, 0.0, ny - 1)
                px = np.clip(px, 0.0, nx - 1)
            rho_m = _trilinear_sample(eff_rho, pz, py, px)
            w_m = _trilinear_sample(w_vol, pz, py, px)
            wepl_prev = wepl[idx_alive]
            wepl_next = wepl_prev + rho_m * step_cm
            cdf_prev = np.interp(np.minimum(wepl_prev, wepl_cap), r_edges, cdf_edges)
            cdf_next = np.interp(np.minimum(wepl_next, wepl_cap), r_edges, cdf_edges)
            dp = np.maximum(cdf_next - cdf_prev, 0.0) * w_m
            deposit = ray_scale[idx_alive] * dp
            if np.any(deposit > 0.0):
                _trilinear_splat(out_map, pz, py, px, deposit, splat_mask)

            wepl[idx_alive] = wepl_next
            done = wepl_next >= wepl_cap
            if not legacy_transport:
                done |= step_end >= end[idx_alive]
            if np.any(done):
                alive[idx_alive[done]] = False

    return out_map, float(np.sum(out_map)) / act_sum


@dataclass(frozen=True)
class EmissionComponent:
    """One emission component in a single-isotope or decay-chain simulation."""

    name: str
    spectrum: EmissionSpectrum
    range_cdf: Optional[RadialRangeCDF] = None
    yield_model: Optional[TissueYieldModel] = None
    activity_weight: float = 1.0
    activity_zyx: Optional[np.ndarray] = None
    yield_scale: float = 1.0
    tissue_yield_map: Optional[np.ndarray] = None


def prepare_component_maps(
    components: Sequence[EmissionComponent],
    activity_zyx: Any,
    density_g_cm3_zyx: Any,
    voxel_size_mm: Sequence[float],
    **wepl_kwargs: Any,
) -> tuple[dict[str, np.ndarray], dict[str, float]]:
    """Build per-component effective emission maps and total-activity scales."""
    if not components:
        raise ValueError("components must not be empty")
    names = [c.name for c in components]
    if len(set(names)) != len(names):
        raise ValueError(f"component names must be unique, got {names!r}")

    base_act = np.maximum(np.asarray(activity_zyx, dtype=np.float64), 0.0)
    base_sum = float(np.sum(base_act))

    maps: dict[str, np.ndarray] = {}
    scales: dict[str, float] = {}
    for comp in components:
        src = base_act if comp.activity_zyx is None else comp.activity_zyx
        comp_map, local_scale = apply_isotropic_wepl_transport(
            src,
            density_g_cm3_zyx,
            voxel_size_mm,
            range_cdf=comp.range_cdf,
            yield_model=comp.yield_model,
            tissue_yield_map=comp.tissue_yield_map,
            yield_scale=comp.yield_scale,
            **wepl_kwargs,
        )
        if comp.activity_zyx is not None and base_sum > 0.0:
            src_sum = float(np.sum(np.maximum(np.asarray(src, dtype=np.float64), 0.0)))
            rel = src_sum / base_sum
        else:
            rel = 1.0
        maps[comp.name] = comp_map
        scales[comp.name] = float(comp.activity_weight) * rel * local_scale
    return maps, scales


def _unwrap_connector(connector: Any) -> Any:
    return getattr(connector, "python_connector", connector)


def configure_simind_spectrum(
    connector: Any,
    spectrum: EmissionSpectrum,
    *,
    window_low_kev: Sequence[float],
    window_high_kev: Sequence[float],
    energy_kev: Optional[float] = None,
    backscatter_cm: Optional[float] = None,
    collimator: Optional[str] = None,
    isd_prefix: Optional[str] = None,
) -> Path:
    """Write ``spectrum`` into ``connector``'s output dir and configure SIMIND.

    Set Index 83 to zero so SIMIND preserves the requested scatter order.
    """
    core = _unwrap_connector(connector)
    config = core.get_config()
    if len(window_low_kev) == 0 or len(window_low_kev) != len(window_high_kev):
        raise ValueError(
            "window_low_kev and window_high_kev must be non-empty and equal length"
        )
    lows, highs, orders = validate_energy_windows(
        window_low_kev, window_high_kev, [0] * len(window_low_kev)
    )
    core._validate_output_prefix(core.output_prefix)
    validate_energy_window_prefix(core.output_prefix)
    prefix = isd_prefix or spectrum.name
    if (
        not isinstance(prefix, str)
        or not prefix
        or prefix in (".", "..")
        or any(c in prefix for c in ("/", "\\", ":", "\0"))
        or any(c.isspace() for c in prefix)
    ):
        raise ValueError("isd_prefix or spectrum.name must be a simple file stem")
    try:
        ref_energy = (
            lows[0] / 2.0 + highs[0] / 2.0
            if energy_kev is None
            else abs(float(energy_kev))
        )
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("energy_kev must be finite and non-zero") from exc
    if not math.isfinite(ref_energy) or ref_energy <= 0.0:
        raise ValueError("energy_kev must be finite and non-zero")
    thickness = None
    if backscatter_cm is not None:
        try:
            thickness = float(backscatter_cm)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("backscatter_cm must be finite and >= 0") from exc
        if not math.isfinite(thickness) or thickness < 0.0:
            raise ValueError(
                f"backscatter_cm must be finite and >= 0, got {backscatter_cm!r}"
            )
    # Validate switches before writing an existing spectrum or changing config.
    switches = RuntimeSwitches()
    switches.set_switch("FI", prefix)
    if collimator is not None:
        switches.set_switch("CC", collimator)

    if len(config.data) < 84:
        # Short SMCs omit trailing zero-valued indices, which SIMIND's writer
        # already pads. Materialize the slots for the cutoff and scoring routine.
        config.data.extend([0.0] * (84 - len(config.data)))
    isd_path = Path(core.output_dir) / f"{prefix}.isd"
    spectrum.write_isd(isd_path)

    connector.add_runtime_switch("FI", prefix)
    connector.add_config_value(1, -ref_energy)
    connector.add_config_value(83, 0.0)
    if collimator is not None:
        connector.add_runtime_switch("CC", collimator)

    routine = config.get_value(84)
    if (
        routine == ScoringRoutine.PENETRATE.value
        or getattr(connector, "_scoring_routine", None) is ScoringRoutine.PENETRATE
    ):
        connector.add_config_value(21, lows[0])
        connector.add_config_value(20, highs[0])
    connector.set_energy_windows(lows, highs, orders)

    if thickness is not None:
        config.set_value(11, thickness)
        config.set_flag(7, thickness > 0.0)

    return isd_path


_PROJECTION_GRID_KEYS = {
    "direction of rotation",
    "extent of rotation",
    "first projection angle",
    "number of projections",
    "orbit",
    "radii",
    "radius",
    "start angle",
}
_PROJECTION_GRID_PREFIXES = (
    "matrix size [",
    "scaling factor (mm/pixel) [",
    "first pixel offset (mm) [",
)


def _projection_grid(result: ProjectionResult) -> dict[str, str]:
    grid = {}
    for key, value in result.metadata.items():
        key = normalise_key(key)
        if key in _PROJECTION_GRID_KEYS or key.startswith(_PROJECTION_GRID_PREFIXES):
            grid[key] = value
    return grid


def _grid_value(value: str) -> Union[str, tuple[float, ...]]:
    try:
        return tuple(float(v) for v in value.strip("{} ").split(","))
    except ValueError:
        return value.strip().casefold()


def _sum_component_outputs(
    component_outputs: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    if not component_outputs:
        return {}
    first_name, first = next(iter(component_outputs.items()))
    for name, outputs in component_outputs.items():
        if outputs.keys() != first.keys():
            raise ValueError(
                f"Projection output keys for {name!r} differ from {first_name!r}: "
                f"missing {sorted(first.keys() - outputs.keys())}, "
                f"extra {sorted(outputs.keys() - first.keys())}"
            )
    if len(component_outputs) == 1:
        return first.copy()

    total_outputs = {}
    for key, first_value in first.items():
        wrapped = hasattr(first_value, "projection")
        acc = first_value.projection if wrapped else first_value
        shape = np.shape(acc)
        grid = (
            _projection_grid(first_value)
            if isinstance(first_value, ProjectionResult)
            else None
        )
        for name, outputs in component_outputs.items():
            if name == first_name:
                continue
            value = outputs[key]
            context = f"output {key!r} for {name!r} compared with {first_name!r}"
            if type(value) is not type(first_value) and (
                wrapped or hasattr(value, "projection")
            ):
                raise ValueError(f"Projection output type mismatch for {context}")
            array = value.projection if wrapped else value
            if np.shape(array) != shape:
                raise ValueError(f"Projection output shape mismatch for {context}")
            if grid is not None:
                other_grid = _projection_grid(value)
                for grid_field in grid.keys() | other_grid.keys():
                    left = grid.get(grid_field)
                    right = other_grid.get(grid_field)
                    if (
                        left is None
                        or right is None
                        or _grid_value(left) != _grid_value(right)
                    ):
                        raise ValueError(
                            f"Projection grid mismatch in {grid_field!r} for {context}"
                        )
            acc = acc + array
        if grid is not None:
            total_outputs[key] = replace(
                first_value,
                projection=acc,
                header_path=None,
                data_path=None,
                metadata={**grid, "combined_from": json.dumps(list(component_outputs))},
            )
        elif wrapped:
            total_outputs[key] = replace(first_value, projection=acc)
        else:
            total_outputs[key] = acc
    return total_outputs


@dataclass(frozen=True)
class MultiComponentResult:
    """Combined and per-component outputs from :func:`run_multi_component`."""

    total_outputs: dict[str, Any]
    component_outputs: dict[str, dict[str, Any]]
    component_maps: dict[str, np.ndarray]
    component_scales: dict[str, float]
    components: tuple[EmissionComponent, ...]


def run_multi_component(
    run_component_fn: Callable[
        [str, np.ndarray, EmissionSpectrum, float], dict[str, Any]
    ],
    components: Sequence[EmissionComponent],
    activity_zyx: Any,
    density_g_cm3_zyx: Any,
    voxel_size_mm: Sequence[float],
    *,
    total_activity_mbq: float,
    **wepl_kwargs: Any,
) -> MultiComponentResult:
    """Execute a multi-component emission or decay-chain simulation and sum outputs.

    ``run_component_fn(name, source_zyx, spectrum, activity_mbq)`` is called once
    per emitting component in order. It must return projection outputs with the
    same keys, array shapes, and declared projection grids across all runs.
    Components with zero photon yield or effective activity have empty outputs.
    """
    comp_tuple = tuple(components)
    activity = float(total_activity_mbq)
    if not math.isfinite(activity) or activity < 0.0:
        raise ValueError("total_activity_mbq must be finite and >= 0")
    comp_maps, comp_scales = prepare_component_maps(
        comp_tuple,
        activity_zyx,
        density_g_cm3_zyx,
        voxel_size_mm,
        **wepl_kwargs,
    )
    component_activity = {name: activity * scale for name, scale in comp_scales.items()}
    if any(
        not math.isfinite(value) or value < 0.0 for value in component_activity.values()
    ):
        raise ValueError("Effective component activity must be finite and >= 0")
    active_outputs: dict[str, dict[str, Any]] = {}
    for comp in comp_tuple:
        if (
            component_activity[comp.name] > 0.0
            and comp.spectrum.photons_per_decay > 0.0
        ):
            active_outputs[comp.name] = run_component_fn(
                comp.name,
                comp_maps[comp.name],
                comp.spectrum,
                component_activity[comp.name],
            )

    return MultiComponentResult(
        total_outputs=_sum_component_outputs(active_outputs),
        component_outputs={
            comp.name: active_outputs.get(comp.name, {}) for comp in comp_tuple
        },
        component_maps=comp_maps,
        component_scales=comp_scales,
        components=comp_tuple,
    )


@dataclass(frozen=True)
class BremsstrahlungTable:
    """Data-driven physics table for any ``beta-`` bremsstrahlung emitter."""

    name: str
    eb_spectrum_kev: np.ndarray
    eb_photons_per_decay: np.ndarray
    ib_fraction_knots_kev: np.ndarray
    ib_fraction_values: np.ndarray
    eb_range_cdf: RadialRangeCDF
    eb_yield_model: TissueYieldModel
    bin_width_kev: float = 10.0
    references: dict[str, str] = field(default_factory=dict)
    ib_photons_per_decay: Optional[np.ndarray] = None

    def write_isd(self, path: Union[str, Path], component: str = "ebib") -> Path:
        """Write the EB, IB or combined spectrum as a SIMIND ``.isd`` file."""
        return build_bremsstrahlung_spectrum(self, component).write_isd(path)

    def ib_fraction_at_energies(
        self, energies_kev: np.ndarray, ib_scale: float = 1.0
    ) -> np.ndarray:
        """Evaluate ``IB / (EB + IB)`` at ``energies_kev`` in log-energy space."""
        log_knots = np.log(self.ib_fraction_knots_kev)
        log_e = np.log(np.maximum(energies_kev, 1e-6))
        idx = np.clip(
            np.searchsorted(log_knots, log_e, side="right") - 1,
            0,
            len(log_knots) - 2,
        )
        t = (log_e - log_knots[idx]) / (log_knots[idx + 1] - log_knots[idx])
        base = np.clip(
            self.ib_fraction_values[idx]
            + t * (self.ib_fraction_values[idx + 1] - self.ib_fraction_values[idx]),
            0.0,
            0.99,
        )
        if ib_scale == 1.0:
            return base
        ratio = ib_scale * (base / (1.0 - base))
        return ratio / (1.0 + ratio)


def load_bremsstrahlung_table(source: Union[str, Path]) -> BremsstrahlungTable:
    """Load a bremsstrahlung physics table from a packaged resource or file path."""
    path = Path(source)
    if path.is_file():
        raw = json.loads(path.read_text(encoding="utf-8"))
        name = path.stem
    else:
        with data_path(str(source)).open("r", encoding="utf-8") as stream:
            raw = json.load(stream)
        name = Path(str(source)).stem

    energies = np.asarray(raw["eb_spectrum_kev"], dtype=np.float64)
    eb_yields = np.asarray(raw["eb_photons_per_decay"], dtype=np.float64)
    if "bin_width_kev" in raw:
        bin_w = float(raw["bin_width_kev"])
    elif energies.size > 1:
        bin_w = float(np.median(np.diff(energies)))
    else:
        bin_w = 10.0

    ty = raw["tissue_eb_yield"]
    yield_model = TissueYieldModel(
        name=f"{name}_tissue_eb_yield",
        density_g_cm3=np.asarray(ty["density_g_cm3"], dtype=np.float64),
        density_multiplier=np.asarray(ty["density_multiplier"], dtype=np.float64),
        hu_knots=(
            np.asarray(ty["hu_with_adipose"], dtype=np.float64)
            if "hu_with_adipose" in ty
            else None
        ),
        hu_multiplier=(
            np.asarray(ty["hu_with_adipose_multiplier"], dtype=np.float64)
            if "hu_with_adipose_multiplier" in ty
            else None
        ),
    )
    range_cdf = RadialRangeCDF(
        r_water_cm=np.asarray(raw["eb_range_water_r_cm"], dtype=np.float64),
        cdf=np.asarray(raw["eb_range_water_cdf"], dtype=np.float64),
        name=f"{name}_eb_range_water",
    )
    return BremsstrahlungTable(
        name=raw.get("name", name),
        eb_spectrum_kev=energies,
        eb_photons_per_decay=eb_yields,
        ib_fraction_knots_kev=np.asarray(
            raw["ib_fraction_knots_kev"], dtype=np.float64
        ),
        ib_fraction_values=np.asarray(raw["ib_fraction_values"], dtype=np.float64),
        eb_range_cdf=range_cdf,
        eb_yield_model=yield_model,
        bin_width_kev=bin_w,
        references=dict(raw.get("references", {})),
    )


def build_bremsstrahlung_spectrum(
    table: BremsstrahlungTable,
    component: str = "ebib",
    *,
    ib_scale: float = 1.0,
    min_energy_kev: float = 30.0,
    max_energy_kev: Optional[float] = None,
) -> EmissionSpectrum:
    """Build an EB, IB, or combined EB+IB :class:`EmissionSpectrum` from ``table``."""
    if component not in _VALID_BREM_COMPONENTS:
        raise ValueError(
            f"component must be one of {_VALID_BREM_COMPONENTS}, got {component!r}"
        )
    if not math.isfinite(ib_scale) or ib_scale < 0.0:
        raise ValueError(f"ib_scale must be finite and >= 0, got {ib_scale!r}")

    eb = table.eb_photons_per_decay.copy()
    if table.ib_photons_per_decay is not None:
        ib = table.ib_photons_per_decay * float(ib_scale)
    else:
        ib_frac = table.ib_fraction_at_energies(table.eb_spectrum_kev, float(ib_scale))
        ib = eb * (ib_frac / (1.0 - ib_frac))
    if component == "eb":
        total = eb.copy()
    elif component == "ib":
        total = ib.copy()
    else:
        total = eb + ib

    spec = EmissionSpectrum(
        name=f"{table.name}_{component}",
        energies_kev=table.eb_spectrum_kev.copy(),
        yields_per_decay=total,
        mode="continuous",
        bin_width_kev=table.bin_width_kev,
        metadata={
            "component": component,
            "ib_scale": float(ib_scale),
            "eb_yield": eb if component != "ib" else np.zeros_like(eb),
            "ib_yield": ib if component != "eb" else np.zeros_like(ib),
        },
    )
    return spec.truncate(min_energy_kev=min_energy_kev, max_energy_kev=max_energy_kev)


def build_bremsstrahlung_components(
    table: BremsstrahlungTable,
    *,
    ib_scale: float = 1.0,
    min_energy_kev: float = 60.0,
    max_energy_kev: Optional[float] = None,
    include_tissue_yield: bool = True,
    tissue_yield_map: Optional[np.ndarray] = None,
    carrier_eb_scale: float = 1.0,
) -> tuple[EmissionComponent, EmissionComponent]:
    """Return ``(eb_component, ib_component)`` ready for :func:`run_multi_component`."""
    eb_spec = build_bremsstrahlung_spectrum(
        table,
        "eb",
        ib_scale=ib_scale,
        min_energy_kev=min_energy_kev,
        max_energy_kev=max_energy_kev,
    )
    ib_spec = build_bremsstrahlung_spectrum(
        table,
        "ib",
        ib_scale=ib_scale,
        min_energy_kev=min_energy_kev,
        max_energy_kev=max_energy_kev,
    )
    eb_comp = EmissionComponent(
        name="eb",
        spectrum=eb_spec,
        range_cdf=table.eb_range_cdf,
        yield_model=table.eb_yield_model if include_tissue_yield else None,
        activity_weight=1.0,
        yield_scale=float(carrier_eb_scale),
        tissue_yield_map=tissue_yield_map,
    )
    ib_comp = EmissionComponent(
        name="ib",
        spectrum=ib_spec,
        range_cdf=RadialRangeCDF.zero_range("ib_zero_range"),
        yield_model=None,
        activity_weight=1.0,
        yield_scale=1.0,
    )
    return eb_comp, ib_comp


__all__ = [
    "BremsstrahlungTable",
    "EmissionComponent",
    "EmissionSpectrum",
    "MultiComponentResult",
    "RadialRangeCDF",
    "TissueYieldModel",
    "apply_isotropic_wepl_transport",
    "build_bremsstrahlung_components",
    "build_bremsstrahlung_spectrum",
    "configure_simind_spectrum",
    "load_bremsstrahlung_table",
    "prepare_component_maps",
    "read_isd",
    "run_multi_component",
]
