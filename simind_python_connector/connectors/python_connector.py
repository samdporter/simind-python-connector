"""
Backend-agnostic SIMIND connector returning NumPy projection outputs.
"""

from __future__ import annotations

import contextlib
import copy
import functools
import logging
import math
import numbers
import os
import platform
import re
import shutil
import warnings
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Dict, Optional, Union

import numpy as np

from simind_python_connector import phantoms
from simind_python_connector.connectors.base import BaseConnector
from simind_python_connector.converters.attenuation import (
    attenuation_to_density,
    hu_to_density_schneider,
)
from simind_python_connector.converters.simind_to_stir import SimindToStirConverter
from simind_python_connector.core.config import RuntimeSwitches, SimulationConfig
from simind_python_connector.core.executor import (
    _OUTPUT_PREFIX_MAX_LENGTH,
    SimindExecutor,
)
from simind_python_connector.core.types import (
    DEFAULT_QUANTIZATION_SCALE,
    MAX_SOURCE,
    OUTPUT_PREFIX_PATTERN,
    SIMIND_VOXEL_UNIT_CONVERSION,
    PenetrateOutputType,
    ScoringRoutine,
    SimulationError,
)
from simind_python_connector.phantoms import (
    AnalyticPhantom,
    CardiacSource,
    LibraryPhantom,
    MultipleInserts,
    VoxelPhantom,
)
from simind_python_connector.utils.interfile import (
    InterfileHeader,
    ProjectionGeometry,
    load_interfile_array,
)
from simind_python_connector.utils.simind_utils import (
    create_window_file,
    validate_energy_window_prefix,
    validate_energy_windows,
)


ConfigSource = Union[str, os.PathLike[str], SimulationConfig]
PathLike = Union[str, os.PathLike[str]]

ZERO_HISTORY_WARNING_FRACTION = 0.01


@functools.lru_cache(maxsize=1)
def _rotation_area_operator(height: int, width: int, angle: float):
    """Build reusable sparse overlap weights for one 2-D map and angle."""
    radians = math.radians(angle)
    cosine, sine = math.cos(radians), math.sin(radians)
    # The transform sign compensates for SIMIND's signed camera-angle convention.
    cx, cy = (width - 1) / 2, (height - 1) / 2

    def clip(poly, axis, bound, keep_greater):
        if not poly:
            return []
        output = []
        for first, second in zip(poly, poly[1:] + poly[:1]):
            a, b = first[axis], second[axis]
            inside_a = a >= bound if keep_greater else a <= bound
            inside_b = b >= bound if keep_greater else b <= bound
            if inside_a:
                output.append(first)
            if inside_a != inside_b:
                fraction = (bound - a) / (b - a)
                point = (
                    first[0] + fraction * (second[0] - first[0]),
                    first[1] + fraction * (second[1] - first[1]),
                )
                output.append(point)
        return output

    contributions = []
    for sy in range(height):
        for sx in range(width):
            corners = [(-0.5, -0.5), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5)]
            poly = [
                (
                    cx + cosine * (sx + dx - cx) + sine * (sy + dy - cy),
                    cy - sine * (sx + dx - cx) + cosine * (sy + dy - cy),
                )
                for dx, dy in corners
            ]
            min_x = max(0, math.floor(min(p[0] for p in poly) + 0.5))
            max_x = min(width - 1, math.floor(max(p[0] for p in poly) + 0.5))
            min_y = max(0, math.floor(min(p[1] for p in poly) + 0.5))
            max_y = min(height - 1, math.floor(max(p[1] for p in poly) + 0.5))
            for dy in range(min_y, max_y + 1):
                for dx in range(min_x, max_x + 1):
                    overlap = poly
                    overlap = clip(overlap, 0, dx - 0.5, True)
                    overlap = clip(overlap, 0, dx + 0.5, False)
                    overlap = clip(overlap, 1, dy - 0.5, True)
                    overlap = clip(overlap, 1, dy + 0.5, False)
                    if len(overlap) >= 3:
                        local = [(p[0] - dx, p[1] - dy) for p in overlap]
                        area = (
                            abs(
                                sum(
                                    p[0] * q[1] - q[0] * p[1]
                                    for p, q in zip(local, local[1:] + local[:1])
                                )
                            )
                            / 2
                        )
                        if area > 1e-14:
                            contributions.append(
                                (sy * width + sx, dy * width + dx, area)
                            )
    source_indices, destination_indices, weights = map(np.asarray, zip(*contributions))
    coverage = np.bincount(source_indices, weights=weights, minlength=height * width)
    return source_indices, destination_indices, weights, coverage


def _rotate_map_forward(array: np.ndarray, angle: float) -> np.ndarray:
    """Rotate voxel squares using their exact area overlap with output pixels."""
    depth, height, width = array.shape
    source_indices, destination_indices, weights, coverage = _rotation_area_operator(
        height, width, angle
    )
    plane = array.reshape(depth, height * width).astype(float)
    rotated = np.zeros_like(plane)
    # Chunk the sparse multiply to bound temporary memory for large volumes.
    for start in range(0, len(weights), 4096):
        end = start + 4096
        np.add.at(
            rotated,
            (slice(None), destination_indices[start:end]),
            plane[:, source_indices[start:end]] * weights[start:end],
        )
    # The overlap areas form a convex partition; guard only its floating point
    # roundoff so the returned map respects the per-plane input bounds.
    np.minimum(rotated, plane.max(axis=1)[:, None], out=rotated)
    result = rotated.reshape(array.shape)
    return result, coverage.reshape(height, width)


# The Interfile connector can only read the projection outputs of these
# routines; LIST_MODE and FORCED_COLLIMATION write formats it cannot consume.
_SUPPORTED_SCORING_ROUTINES = (
    ScoringRoutine.DUMMY,
    ScoringRoutine.SCATTWIN,
    ScoringRoutine.PENETRATE,
)

_MU_MAP_TYPES = ("attenuation", "density", "hu")

_PHANTOM_SWITCHES = ("PX", "TH", "IF", "BG", "HO", "CO", "FZ") + tuple(
    f"{letter}{n}"
    for letter, count in (("A", 3), ("L", 6), ("M", 4))
    for n in range(1, count + 1)
)

_ZUB_TABLE = "phantom.zub"

_PENETRATE_SLUGS = frozenset(member.slug for member in PenetrateOutputType)
_SUB_OUTPUT_SUFFIXES = {".h00", ".hs", ".a00", ".s"}


def _require_positive_finite(name: str, value: Any) -> float:
    """Validate that value is a non-boolean finite number > 0 and return float."""
    try:
        valid = (
            not isinstance(value, (bool, np.bool_))
            and math.isfinite(float(value))
            and float(value) > 0
        )
    except (TypeError, ValueError, OverflowError):
        valid = False
    if not valid:
        raise ValueError(f"{name} must be finite and > 0, got {value!r}")
    return float(value)


def _find_zub_table() -> Path:
    """Locate the phantom.zub code table in the installed SIMIND tree."""
    roots = []
    for variable in ("SIMIND_SMC_DIR", "SMC_DIR", "SIMIND_DATA_DIR"):
        directory = os.environ.get(variable)
        if directory:
            roots.append(Path(directory).expanduser().resolve().parent)
    root = os.environ.get("SIMIND_ROOT")
    if root:
        roots.append(Path(root).expanduser().resolve())
    for executable in (os.environ.get("SIMIND_BIN"), "simind"):
        located = (
            shutil.which(SimindExecutor._resolve_executable(executable))
            if executable
            else None
        )
        if located:
            roots.append(Path(located).resolve().parent)

    for base in roots:
        for directory in ("tutorial", "smc_dir"):
            candidate = base / directory / _ZUB_TABLE
            if candidate.is_file():
                return candidate
    raise FileNotFoundError(
        f"Could not find SIMIND's {_ZUB_TABLE} code table; look for it in a "
        "tutorial/ or smc_dir/ below SIMIND_ROOT, SMC_DIR or the simind binary"
    )


def _split_voxel_size(voxel_size_mm) -> tuple[float, float]:
    """Return (slice thickness, in-plane size) in mm from a scalar or (z, y, x)."""
    if np.ndim(voxel_size_mm) == 0:
        if isinstance(voxel_size_mm, (bool, np.bool_)):
            raise ValueError("voxel_size_mm must be > 0 and finite")
        try:
            size = float(voxel_size_mm)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(
                "voxel_size_mm must be a scalar or a (z, y, x) tuple"
            ) from exc
        if not math.isfinite(size) or size <= 0:
            raise ValueError("voxel_size_mm must be > 0 and finite")
        return size, size
    try:
        raw = tuple(voxel_size_mm)
    except TypeError as exc:
        raise ValueError("voxel_size_mm must be a scalar or a (z, y, x) tuple") from exc
    if len(raw) != 3:
        raise ValueError("voxel_size_mm must be a scalar or a (z, y, x) tuple")
    if any(isinstance(v, (bool, np.bool_)) for v in raw):
        raise ValueError("voxel_size_mm must be > 0 and finite")
    try:
        size_z, size_y, size_x = (float(v) for v in raw)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("voxel_size_mm must be a scalar or a (z, y, x) tuple") from exc
    if not all(math.isfinite(v) and v > 0 for v in (size_z, size_y, size_x)):
        raise ValueError("voxel_size_mm must be > 0 and finite")
    if abs(size_y - size_x) > 1e-3:
        raise ValueError(
            f"SIMIND needs square in-plane voxels, got y={size_y} mm and x={size_x} mm"
        )
    return size_z, size_x


def _same_file_entry(a: Path, b: Path) -> bool:
    """True when both paths name the same directory entry, links included."""
    try:
        return os.path.samestat(os.lstat(a), os.lstat(b))
    except OSError:
        return False


def _file_identity(path: Path) -> set[tuple[int, int]]:
    """Device/inode of a path and, when it is a link, of its referent.

    The link's own identity catches a hardlink alias of the file; the
    dereferenced identity catches a symlink alias.
    """
    identities = set()
    for stat_fn in (os.lstat, os.stat):
        try:
            details = stat_fn(path)
        except OSError:
            continue
        identities.add((details.st_dev, details.st_ino))
    return identities


def _same_real_file(a: Path, b: Path) -> bool:
    """True when a and b dereference to the same device and inode.

    A symlink, hardlink or differently-cased spelling of either path is
    caught, because the comparison follows links to the referent.
    """
    try:
        a_stat = os.stat(a)
        b_stat = os.stat(b)
    except OSError:
        return False
    return (a_stat.st_dev, a_stat.st_ino) == (b_stat.st_dev, b_stat.st_ino)


def _quantize_source_to_target(
    source_array: np.ndarray,
    target_photons: int,
) -> tuple[np.ndarray, int, float]:
    """Quantize a non-negative source map toward ``target_photons`` per projection.

    Keeps ``NN = 1`` until the peak voxel reaches ``MAX_SOURCE`` (32767) and
    only increases ``NN`` to the minimum integer multiplier required when
    ``target_photons`` exceeds the maximum ``int16`` voxel sum. A single scale
    keeps equal source weights equal after rounding, so some budgets cannot
    be represented exactly.
    """
    source_max = float(source_array.max())
    if source_max <= 0.0:
        return np.zeros(source_array.shape, dtype=np.uint16), 1, 0.0

    norm = source_array.astype(np.float64) / source_max
    nz = norm[norm > 0.0]

    def _smi_sum(scale: float) -> int:
        return int(
            np.clip(np.round(nz * (scale * MAX_SOURCE)), 0, MAX_SOURCE)
            .astype(np.uint64)
            .sum()
        )

    f_max = _smi_sum(1.0)
    if target_photons <= f_max:
        nn = 1
        target_smi = float(target_photons)
    else:
        nn = int(math.ceil(target_photons / f_max))
        target_smi = float(target_photons) / nn

    nz_sum = float(nz.sum())
    s0 = min(1.0, target_smi / max(nz_sum * MAX_SOURCE, 1e-30))
    s0_sum = _smi_sum(s0)
    if s0_sum < target_smi:
        lo = s0
        hi = min(1.0, max(s0 * 2.0, 1.0 / MAX_SOURCE))
        while hi < 1.0 and _smi_sum(hi) < target_smi:
            lo = hi
            hi = min(1.0, hi * 2.0)
    else:
        lo = 0.0
        hi = s0

    best_scale = hi
    best_err = float("inf")
    for cand_scale, cand_sum in ((lo, _smi_sum(lo)), (hi, _smi_sum(hi))):
        if cand_sum >= 1:
            err = abs(cand_sum - target_smi)
            if err < best_err:
                best_err = err
                best_scale = cand_scale

    for _ in range(36):
        mid = 0.5 * (lo + hi)
        mid_sum = _smi_sum(mid)
        if mid_sum >= 1:
            err = abs(mid_sum - target_smi)
            if err < best_err:
                best_err = err
                best_scale = mid
        if mid_sum < target_smi:
            lo = mid
        elif mid_sum > target_smi:
            hi = mid
        else:
            best_scale = mid
            break

    source_u16 = np.clip(
        np.round(norm * (best_scale * MAX_SOURCE)), 0, MAX_SOURCE
    ).astype(np.uint16)
    return source_u16, nn, float(best_scale)


@dataclass(frozen=True)
class ProjectionResult:
    """Projection array with file references when backed by SIMIND output.

    In-memory sums of component projections have no header or data path.
    """

    projection: np.ndarray
    header_path: Optional[Path]
    data_path: Optional[Path]
    metadata: dict[str, str]


@dataclass
class RuntimeOperator:
    """Runtime modifiers applied when invoking SIMIND."""

    switches: Dict[str, Any] = field(default_factory=dict)
    orbit_file: Optional[PathLike] = None


class SimindPythonConnector(BaseConnector):
    """Pure Python connector for SIMIND with NumPy-first outputs."""

    def __init__(
        self,
        config_source: ConfigSource,
        output_dir: PathLike,
        output_prefix: str = "output",
        quantization_scale: float = DEFAULT_QUANTIZATION_SCALE,
        simind_version: Optional[int] = None,
        *,
        target_photons_per_projection: Optional[int] = None,
        center_config_voxel_maps: bool = True,
    ) -> None:
        """Initialize a SIMIND connector.

        Args:
            config_source: Path to ``.smc``/``.yaml``/``.yml`` or ``SimulationConfig``.
            output_dir: Directory where SIMIND inputs and outputs are written.
            output_prefix: Lowercase alphanumeric/underscore file prefix.
            quantization_scale: Fraction of the signed ``int16`` range
                ``[0, 32767]`` used to quantize voxel source maps. Defaults to
                ``500 / 32767`` (~0.01526), so ``quantization_scale=1.0`` is
                ~65.5x the default photon-history budget (not 1x). Both
                ``quantization_scale`` and the ``NN`` runtime switch scale
                photon histories linearly, but ``quantization_scale`` also
                increases ``int16`` source-map dynamic range/precision: leave
                ``NN = 1`` and raise ``quantization_scale`` up to ``1.0`` first,
                and only raise ``NN > 1`` once ``quantization_scale == 1.0``.
            center_config_voxel_maps: Centre unshifted v9 configuration-defined
                voxel maps. Set False to preserve all raw configuration shifts,
                including explicit zero shifts.
            simind_version: Target SIMIND major version (8 or 9); defaults to
                the ``SIMIND_VERSION`` environment variable or ``8``.
            target_photons_per_projection: Optional positive integer specifying
                an approximate budget of ``NN * sum(source_u16)`` histories per
                projection. Uses one scale for the source map, so equally active
                voxels keep equal weights after rounding. Warns if rounding
                puts the configured budget more than 1% from the target.
                Overrides ``quantization_scale`` and selects ``NN`` automatically
                unless a per-run runtime switch overrides it.
        """
        self.logger = logging.getLogger(__name__)
        version_value = (
            os.environ.get("SIMIND_VERSION", "8")
            if simind_version is None
            else simind_version
        )
        if version_value not in (8, 9, "8", "9"):
            raise ValueError("simind_version must be 8 or 9")
        self.simind_version = int(version_value)
        self._validate_output_prefix(output_prefix)
        self.output_dir = Path(output_dir).expanduser().resolve()
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.output_prefix = output_prefix
        scale_error = (
            "quantization_scale must be in (0, 1]: the source maximum is scaled "
            f"to {MAX_SOURCE} x quantization_scale before voxel-wise rounding "
            f"(default {DEFAULT_QUANTIZATION_SCALE:.5f} = 500/{MAX_SOURCE}, so "
            "1.0 is ~65.5x the default budget). Leave NN=1 and raise "
            "quantization_scale up to 1.0 first for finer int16 source-map "
            "dynamic range/precision; only raise NN > 1 once "
            "quantization_scale == 1.0."
        )
        try:
            self.quantization_scale = float(quantization_scale)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(scale_error) from exc
        if (
            not math.isfinite(self.quantization_scale)
            or self.quantization_scale <= 0
            or self.quantization_scale > 1
        ):
            raise ValueError(scale_error)

        if target_photons_per_projection is not None:
            if (
                isinstance(target_photons_per_projection, (bool, np.bool_))
                or not isinstance(target_photons_per_projection, numbers.Integral)
                or int(target_photons_per_projection) < 1
            ):
                raise ValueError(
                    "target_photons_per_projection must be a positive integer"
                )
            self.target_photons_per_projection: Optional[int] = int(
                target_photons_per_projection
            )
        else:
            self.target_photons_per_projection = None

        self._resolved_target_nn: Optional[int] = None
        self._last_source_weight_sum: Optional[int] = None
        self._last_photon_multiplier: Optional[int] = None
        self._last_effective_quantization_scale: Optional[float] = None

        self.center_config_voxel_maps = center_config_voxel_maps
        self.config = self._initialize_config(config_source)
        self.runtime_switches = RuntimeSwitches()
        self.executor = SimindExecutor()
        self.converter = SimindToStirConverter()

        self._outputs: Optional[dict[str, ProjectionResult]] = None
        self._window_file_path: Optional[Path] = None
        self._mpi: Optional[tuple[int, bool]] = None
        self._derived_keys: dict[str, str] = {}
        self._acquisition: Optional[ProjectionGeometry] = None
        self._acquisition_radii_cm: Optional[list[float]] = None
        self._phantom_extent_mm: Optional[tuple[float, float]] = None
        self._phantom_mode: Optional[str] = None
        self._phantom_saved_flags: dict[int, bool] = {}
        self._phantom_saved_values: dict[int, Any] = {}
        self._orbit_source_paths: tuple[Path, ...] = ()

    @property
    def last_photons_per_projection(self) -> Optional[int]:
        """Voxel-source histories per projection using the last reported NN."""
        if self._last_source_weight_sum is None or self._last_photon_multiplier is None:
            return None
        return self._last_source_weight_sum * self._last_photon_multiplier

    @property
    def last_photon_multiplier(self) -> Optional[int]:
        """Configured voxel-source ``NN``, updated with the multiplier used in a run."""
        return self._last_photon_multiplier

    @property
    def last_effective_quantization_scale(self) -> Optional[float]:
        """Effective quantization scale used for the last configured voxel source."""
        return self._last_effective_quantization_scale

    @staticmethod
    def _validate_output_prefix(prefix: str) -> None:
        """Accept only prefixes SIMIND keeps unchanged in its file names.

        SIMIND lowercases file names on Unix, a dot would be taken for a file
        extension, and glob characters would break output discovery. SIMIND
        treats '-' as an argument delimiter, so a hyphenated prefix would
        split the positional filename arguments and produce no output. The
        length cap keeps the engine's output names inside its fixed
        60-character buffer.
        """
        if not isinstance(prefix, str) or not re.fullmatch(
            OUTPUT_PREFIX_PATTERN, prefix
        ):
            raise ValueError(
                "output_prefix must contain only lowercase letters, digits and "
                f"'_', never '-' (SIMIND treats '-' as an argument delimiter), "
                f"got {prefix!r}"
            )
        if len(prefix) > _OUTPUT_PREFIX_MAX_LENGTH:
            raise ValueError(
                f"output_prefix must be at most {_OUTPUT_PREFIX_MAX_LENGTH} "
                f"characters, got {len(prefix)}"
            )

    @staticmethod
    def _initialize_config(config_source: ConfigSource) -> SimulationConfig:
        if isinstance(config_source, SimulationConfig):
            return config_source

        if not isinstance(config_source, (str, os.PathLike)):
            # importlib.resources Traversable from configs.get(): hand it to
            # SimulationConfig untouched (supports zipped installs).
            return SimulationConfig(config_source)

        config_path = Path(config_source).expanduser().resolve()
        if not config_path.exists():
            raise FileNotFoundError(f"Configuration file not found: {config_source}")

        suffix = config_path.suffix.lower()
        if suffix not in {".smc", ".yaml", ".yml"}:
            raise ValueError(
                f"Unsupported configuration file extension {suffix!r}. "
                "Expected one of .smc, .yaml, .yml"
            )

        return SimulationConfig(str(config_path))

    def add_runtime_switch(self, switch: str, value: Any) -> None:
        """Set a single runtime switch."""
        self.runtime_switches.set_switch(switch, value)

    def add_config_value(self, index: int, value: Any) -> None:
        """Set a SIMIND config value."""
        self.config.set_value(index, value)

    def set_mpi(
        self, processes: Optional[int], split_projections: bool = False
    ) -> None:
        """Run SIMIND under MPI (mpirun + simind_mpi), or turn MPI off with None.

        By default every MPI process simulates all projections and SIMIND
        sums the results; run() then refuses a fixed RR switch, which would
        make every process repeat the same histories. With
        split_projections=True, /MP shares the projections out; the number of
        projections (Index 29) must then be a multiple of processes, and the
        PENETRATE scoring routine is refused because simind_mpi writes only
        the primary process's PENETRATE projections.
        """
        if processes is None:
            if split_projections:
                raise ValueError("split_projections needs processes")
            self._mpi = None
            return
        if (
            isinstance(processes, bool)
            or not isinstance(processes, (int, np.integer))
            or processes < 1
        ):
            raise ValueError(f"processes must be an integer >= 1, got {processes!r}")
        self._mpi = (int(processes), bool(split_projections))

    def set_activity(
        self, activity_mbq: float, time_per_projection_s: float = 1.0
    ) -> None:
        """Tell SIMIND the source activity, so projections come out on that scale.

        SIMIND Index 25 holds activity x acquisition time per projection
        (MBq x s); the manual assumes 1 s per projection otherwise. Index 25
        does not change the number of photon histories: the source map's
        integer weights (controlled by ``quantization_scale``, default
        ``500 / 32767`` ~0.01526 where ``1.0`` is ~65.5x the default budget)
        and ``NN`` set those. Leave ``NN = 1`` and raise ``quantization_scale``
        up to ``1.0`` first before raising ``NN > 1``.
        """
        product = _require_positive_finite(
            "activity_mbq", activity_mbq
        ) * _require_positive_finite("time_per_projection_s", time_per_projection_s)
        if not math.isfinite(product) or product <= 0:
            raise ValueError(f"product must be finite and > 0, got {product!r}")
        self.config.set_value(25, product)

    def _set_phantom_flag(self, index: int, value: bool) -> None:
        if index not in self._phantom_saved_flags:
            self._phantom_saved_flags[index] = self.config.get_flag(index)
        self.config.set_flag(index, value)

    def _set_phantom_value(self, index: int, value: Any) -> None:
        if index not in self._phantom_saved_values:
            self._phantom_saved_values[index] = self.config.get_value(index)
        self.config.set_value(index, value)

    def _reset_phantom_settings(self) -> None:
        """Remove the switches and map files of an earlier phantom, and restore
        any baseline config flags and indices mutated by phantom configuration."""
        for index, value in self._phantom_saved_flags.items():
            self.config.set_flag(index, value)
        self._phantom_saved_flags.clear()
        for index, value in self._phantom_saved_values.items():
            self.config.set_value(index, value)
        self._phantom_saved_values.clear()
        for switch in _PHANTOM_SWITCHES:
            self.runtime_switches.set_switch(switch, None)
        self.config.set_data_file(5, "none")
        self.config.set_data_file(6, "none")
        self._phantom_extent_mm = None
        self._phantom_mode = None

    def configure_voxel_phantom(
        self,
        source: np.ndarray,
        mu_map: np.ndarray,
        voxel_size_mm: Union[float, tuple[float, float, float]] = 4.0,
        scoring_routine: Optional[Union[ScoringRoutine, int]] = None,
        mu_map_type: str = "attenuation",
        mu_map_energy_kev: Optional[float] = None,
    ) -> tuple[Path, Path]:
        """
        Configure voxel geometry and write source/density input files.

        The projection size (Index 28, 76, 77) comes from the configuration or
        configure_acquisition, not from the phantom. The connector reads SPECT
        Interfile output, so this sets Flag 5 (SPECT) and Flag 14 (Interfile
        headers).

        The voxel source array is quantized to signed ``int16`` weights with its
        maximum mapped to ``32767 * quantization_scale``. Because
        ``DEFAULT_QUANTIZATION_SCALE = 500 / 32767`` (~0.01526),
        ``quantization_scale=1.0`` is ~65.5x the default photon-history budget
        (not 1x). Both ``quantization_scale`` and ``NN`` scale histories
        linearly, but ``quantization_scale`` also increases ``int16`` source-map
        dynamic range/precision: leave ``NN = 1`` and raise
        ``quantization_scale`` up to ``1.0`` first; only raise ``NN > 1`` once
        ``quantization_scale == 1.0``.

        Args:
            source: Activity distribution in array order (z, y, x).
            mu_map: Attenuator, interpreted according to mu_map_type.
            voxel_size_mm: One size, or (z, y, x); y and x must be equal.
            scoring_routine: Optional override for Index 84; None keeps the
                configuration value.
            mu_map_type: "attenuation" (cm^-1 at mu_map_energy_kev), "density"
                (g/cm^3) or "hu" (CT Hounsfield units, converted to density with
                the Schneider2000 model).
            mu_map_energy_kev: Energy the attenuation map is defined at;
                defaults to abs(Index 1).

        Returns:
            Tuple of (source_file_path, density_file_path).
        """
        self._validate_output_prefix(self.output_prefix)
        if mu_map_type not in _MU_MAP_TYPES:
            raise ValueError(
                f"mu_map_type must be one of {', '.join(_MU_MAP_TYPES)}, "
                f"got {mu_map_type!r}"
            )
        if mu_map_energy_kev is not None:
            try:
                valid_mu_map_energy = (
                    not isinstance(mu_map_energy_kev, (bool, np.bool_))
                    and math.isfinite(float(mu_map_energy_kev))
                    and float(mu_map_energy_kev) > 0
                )
            except (TypeError, ValueError, OverflowError):
                valid_mu_map_energy = False
            if not valid_mu_map_energy:
                raise ValueError(
                    f"mu_map_energy_kev must be > 0 and finite, got "
                    f"{mu_map_energy_kev!r}"
                )

        source_array = np.asarray(source, dtype=np.float32)
        mu_map_array = np.asarray(mu_map, dtype=np.float32)

        if source_array.ndim != 3 or mu_map_array.ndim != 3:
            raise ValueError("source and mu_map must both be 3D arrays")
        if source_array.shape != mu_map_array.shape:
            raise ValueError("source and mu_map must have identical shapes")

        slice_mm, pixel_mm = _split_voxel_size(voxel_size_mm)
        slice_cm = slice_mm / SIMIND_VOXEL_UNIT_CONVERSION
        pixel_cm = pixel_mm / SIMIND_VOXEL_UNIT_CONVERSION
        if not all(math.isfinite(v) and v > 0 for v in (slice_cm, pixel_cm)):
            raise ValueError("voxel_size_mm must be > 0")
        if source_array.size == 0 or mu_map_array.size == 0:
            raise ValueError("source and mu_map must not be empty")
        if not np.isfinite(source_array).all() or not np.isfinite(mu_map_array).all():
            raise ValueError("source and mu_map must contain only finite values")
        if (source_array < 0).any() or (
            mu_map_type != "hu" and (mu_map_array < 0).any()
        ):
            raise ValueError("source and mu_map must be non-negative")
        if source_array.size == 1:
            raise ValueError(
                "SIMIND does not support a 1x1x1 voxel phantom; pad it to at "
                "least two voxels in one dimension."
            )

        if scoring_routine is None:
            routine = self._config_scoring_routine()
        elif isinstance(scoring_routine, ScoringRoutine):
            routine = scoring_routine
        elif isinstance(scoring_routine, numbers.Integral) and not isinstance(
            scoring_routine, (bool, np.bool_)
        ):
            try:
                routine = ScoringRoutine(int(scoring_routine))
            except ValueError as exc:
                raise ValueError(
                    f"scoring_routine {scoring_routine!r} is not a valid "
                    "ScoringRoutine value"
                ) from exc
        else:
            raise ValueError(
                "scoring_routine must be None, a ScoringRoutine or int, got "
                f"{type(scoring_routine).__name__}"
            )
        self._validate_supported_scoring_routine(routine)
        dim_z, dim_y, dim_x = (int(v) for v in source_array.shape)

        # Quantize before mutating the configuration or writing inputs so a
        # scale that erases the source cannot leave a half-written run behind.
        source_max = float(source_array.max())
        target_photons = self.target_photons_per_projection
        if target_photons is not None:
            source_u16, resolved_nn, eff_scale = _quantize_source_to_target(
                source_array, target_photons
            )
            nn_value = resolved_nn
        else:
            if source_max > 0:
                source_scaled = (
                    source_array / source_max * (MAX_SOURCE * self.quantization_scale)
                )
            else:
                source_scaled = np.zeros_like(source_array)
            source_u16 = np.clip(np.round(source_scaled), 0, MAX_SOURCE).astype(
                np.uint16
            )
            resolved_nn = None
            eff_scale = self.quantization_scale
            nn_value = int(self.runtime_switches.switches.get("NN", 1))
        source_weight_sum = int(source_u16.sum(dtype=np.uint64))
        if source_max > 0 and source_weight_sum == 0:
            raise ValueError(
                "quantization_scale rounds the non-zero source to all zeros; "
                "increase quantization_scale."
            )
        photons_per_projection = source_weight_sum * nn_value
        if (
            target_photons is not None
            and source_weight_sum > 0
            and abs(photons_per_projection - target_photons) * 100 > target_photons
        ):
            warnings.warn(
                f"target_photons_per_projection={target_photons:,} requested, "
                f"but source-map quantization yields {photons_per_projection:,} "
                "photon histories per projection (more than 1% from the target). "
                "Equal source weights are rounded together.",
                UserWarning,
                stacklevel=2,
            )

        # Reset after validation so an invalid input cannot clear an earlier
        # phantom's settings or its maps.
        self._reset_phantom_settings()
        cfg = self.config
        cfg.set_flag(5, True)
        cfg.set_value(15, -1)
        cfg.set_value(14, -1)
        cfg.set_flag(14, True)
        if scoring_routine is not None:
            cfg.set_value(84, routine.value)

        # Index 2 and 5 are half-lengths along the slice axis; SIMIND derives
        # the slice thickness from them and the number of slices.
        cfg.set_value(2, dim_z * slice_cm / 2.0)
        cfg.set_value(3, dim_x * pixel_cm / 2.0)
        cfg.set_value(4, dim_y * pixel_cm / 2.0)

        # Density geometry
        cfg.set_value(5, dim_z * slice_cm / 2.0)
        cfg.set_value(6, dim_x * pixel_cm / 2.0)
        cfg.set_value(7, dim_y * pixel_cm / 2.0)
        cfg.set_value(31, pixel_cm)
        cfg.set_value(33, 1)
        cfg.set_value(34, dim_z)
        cfg.set_value(78, dim_x)  # density map i
        cfg.set_value(79, dim_x)  # source map i
        cfg.set_value(81, dim_y)  # density map j
        cfg.set_value(82, dim_y)  # source map j

        self.runtime_switches.set_switch("PX", pixel_cm)
        self.runtime_switches.set_switch(
            "TH", slice_cm if abs(slice_cm - pixel_cm) > 1e-9 else None
        )
        self._phantom_extent_mm = (max(dim_x, dim_y) * pixel_mm, dim_z * slice_mm)

        total_activity = float(source_array.sum())
        if total_activity > 0:
            zero_history_fraction = (
                float(source_array[source_u16 == 0].sum()) / total_activity
            )
            if zero_history_fraction > ZERO_HISTORY_WARNING_FRACTION:
                self.logger.warning(
                    "%.1f%% of the source activity is in voxels below the integer "
                    "resolution and gets no photon histories; increase "
                    "quantization_scale up to 1.0 (before raising NN > 1) to keep it",
                    100 * zero_history_fraction,
                )

        src_prefix = f"{self.output_prefix}_src"
        source_path = self.output_dir / f"{src_prefix}.smi"
        source_u16.tofile(source_path)
        cfg.set_data_file(6, src_prefix)

        if cfg.get_flag(11):
            density = (
                self._density_from_mu_map(mu_map_array, mu_map_type, mu_map_energy_kev)
                * 1000.0
            )
        else:
            density = np.zeros_like(mu_map_array)

        density_u16 = np.clip(np.round(density), 0, np.iinfo(np.int16).max).astype(
            np.uint16
        )
        positive_mu = mu_map_array > 0
        positive_mu_count = int(np.count_nonzero(positive_mu))
        underflow_count = int(np.count_nonzero(positive_mu & (density_u16 == 0)))
        underflow_fraction = (
            underflow_count / positive_mu_count if positive_mu_count else 0.0
        )
        if (
            cfg.get_flag(11)
            and mu_map_type == "attenuation"
            and underflow_fraction > 0.5
        ):
            effective_energy = (
                float(mu_map_energy_kev)
                if mu_map_energy_kev is not None
                else abs(float(cfg.get_value("photon_energy")))
            )
            if underflow_count == positive_mu_count:
                self.logger.warning(
                    "Non-zero attenuation map converted at %.3g keV rounded to an "
                    "all-zero density map; check Index 1 (photon_energy), pass "
                    "mu_map_energy_kev explicitly, or supply mu_map_type='density' "
                    "or 'hu'",
                    effective_energy,
                )
            else:
                self.logger.warning(
                    "%.1f%% of positive attenuation voxels converted at %.3g keV "
                    "rounded to zero density (%d/%d voxels); check Index 1 "
                    "(photon_energy), pass mu_map_energy_kev explicitly, or supply "
                    "mu_map_type='density' or 'hu'",
                    100.0 * underflow_fraction,
                    effective_energy,
                    underflow_count,
                    positive_mu_count,
                )
        dns_prefix = f"{self.output_prefix}_dns"
        density_path = self.output_dir / f"{dns_prefix}.dmi"
        density_u16.tofile(density_path)
        cfg.set_data_file(5, dns_prefix)

        self._phantom_mode = "voxel"
        self._resolved_target_nn = resolved_nn
        self._last_source_weight_sum = source_weight_sum
        self._last_photon_multiplier = nn_value
        self._last_effective_quantization_scale = eff_scale
        return source_path, density_path

    def _density_from_mu_map(
        self,
        mu_map_array: np.ndarray,
        mu_map_type: str,
        mu_map_energy_kev: Optional[float],
    ) -> np.ndarray:
        """Convert the mu-map input to density in g/cm^3."""
        if mu_map_type == "density":
            return mu_map_array
        if mu_map_type == "hu":
            return hu_to_density_schneider(mu_map_array)
        if mu_map_energy_kev is None:
            # A negative Index 1 asks SIMIND to read photon energies from the
            # isotope file; its absolute value is still the window energy.
            mu_map_energy_kev = abs(float(self.config.get_value("photon_energy")))
        return attenuation_to_density(mu_map_array, mu_map_energy_kev)

    def configure_phantom(
        self,
        phantom: Union[AnalyticPhantom, LibraryPhantom, VoxelPhantom],
        *,
        time_per_projection_s: float = 1.0,
        scoring_routine: Optional[Union[ScoringRoutine, int]] = None,
    ) -> None:
        """Simulate an analytic, library or voxel phantom (see phantoms).

        A VoxelPhantom has a known activity, so SIMIND is given it through
        Index 25 (normalisation route 1); time_per_projection_s is only used for
        VoxelPhantom. The last configure_phantom/configure_voxel_phantom call wins.
        scoring_routine overrides Index 84 for a VoxelPhantom only; None keeps
        the configuration value. Phantom interactions follow Flag 11 from the
        configuration, except that an AnalyticPhantom sets it from whether it
        has an attenuator.
        """
        self._validate_output_prefix(self.output_prefix)
        if isinstance(phantom, VoxelPhantom):
            self.configure_voxel_phantom(
                source=phantom.activity_mbq,
                mu_map=phantom.density_g_cm3,
                voxel_size_mm=phantom.voxel_size_mm,
                scoring_routine=scoring_routine,
                mu_map_type="density",
            )
            baseline_activity = self.config.get_value(25)
            self.set_activity(
                float(np.sum(phantom.activity_mbq)), time_per_projection_s
            )
            self._phantom_saved_values.setdefault(25, baseline_activity)
            return
        if isinstance(phantom, LibraryPhantom):
            self._reset_phantom_settings()
            self._configure_library_phantom(phantom)
            self._phantom_mode = "library"
            return
        if isinstance(phantom, AnalyticPhantom):
            self._reset_phantom_settings()
            self._configure_analytic_phantom(phantom)
            self._phantom_mode = "analytic"
            return
        raise TypeError(
            "phantom must be an AnalyticPhantom, LibraryPhantom or VoxelPhantom, "
            f"got {type(phantom).__name__}"
        )

    def _configure_analytic_phantom(self, phantom: AnalyticPhantom) -> None:
        cfg = self.config
        cfg.set_flag(14, True)
        code, half_dims = phantoms._code_and_half_dims(phantom.source)
        cfg.set_value(15, code)
        for index, value in zip((2, 3, 4), half_dims):
            cfg.set_value(index, value)
        for index, value in zip((16, 17, 18), phantom.source_shift_cm):
            self._set_phantom_value(index, value)

        if phantom.attenuator is None:
            # A box around the source keeps SIMIND away from the voxel maps of
            # an earlier set-up; with Flag 11 off it does not attenuate.
            phantom_code, phantom_dims = 2, half_dims
            self._set_phantom_flag(11, False)
        else:
            phantom_code, phantom_dims = phantoms._code_and_half_dims(
                phantom.attenuator
            )
            self._set_phantom_flag(11, True)
        cfg.set_value(14, phantom_code)
        for index, value in zip((5, 6, 7), phantom_dims):
            cfg.set_value(index, value)

        source = phantom.source
        if isinstance(source, MultipleInserts):
            rows = "".join(
                phantoms._insert_row(insert) + "\n" for insert in source.inserts
            )
            (self.output_dir / f"{self.output_prefix}.inp").write_text(rows)
            self.runtime_switches.set_switch("IF", f"{self.output_prefix}.inp")
            if source.background is not None:
                self.runtime_switches.set_switch("BG", source.background)
            if source.mode == "hot":
                self.runtime_switches.set_switch("HO", True)
            elif source.mode == "cold":
                self.runtime_switches.set_switch("CO", True)
        elif isinstance(source, CardiacSource):
            for switch, value in phantoms._cardiac_switches(source).items():
                self.runtime_switches.set_switch(switch, value)

    def _configure_library_phantom(self, phantom: LibraryPhantom) -> None:
        cfg = self.config
        cfg.set_flag(14, True)
        code, base_name, zub_section = phantom.value
        cfg.set_value(14, code)
        cfg.set_value(15, code)
        cfg.set_data_file(5, base_name)
        cfg.set_data_file(6, base_name)
        self._set_phantom_flag(15, True)  # write the aligned density, the ground truth
        # SIMIND resolves /FZ against its working directory, so the code table
        # has to sit next to the run's inputs.
        shutil.copy2(_find_zub_table(), self.output_dir / _ZUB_TABLE)
        self._set_phantom_value(45, zub_section)
        self.runtime_switches.set_switch("FZ", Path(_ZUB_TABLE).stem)
        if phantom is LibraryPhantom.NEMA_IQ:
            # SIMIND manual, voxel phantom table; the file is 364 wide, although
            # the table says 384.
            self._set_phantom_value(31, 0.1)
            self._set_phantom_value(2, 11.0)
            self._set_phantom_value(5, 11.0)
            self._set_phantom_value(33, 1)
            self._set_phantom_value(34, 110)
            for index in (78, 79, 81, 82):
                self._set_phantom_value(index, 364)

    def configure_acquisition(self, geometry: ProjectionGeometry) -> None:
        """Use the projection geometry of a measured acquisition.

        Index 30 is the signed rotation range (negative is counter-clockwise).
        An extent within the 0.5-degree geometry tolerance above 360 is
        written as a full turn, leaving the passed geometry untouched.
        STIR's start angle is SIMIND's plus 180 degrees, which the
        converter adds back to the outputs.
        """
        if (
            isinstance(geometry.num_projections, (bool, np.bool_))
            or not isinstance(geometry.num_projections, numbers.Integral)
            or geometry.num_projections <= 0
        ):
            raise ValueError(
                "num_projections must be a positive integer, "
                f"got {geometry.num_projections!r}"
            )
        bin_size_mm = _require_positive_finite("bin_size_mm", geometry.bin_size_mm)
        axial_size_mm = _require_positive_finite(
            "axial_size_mm", geometry.axial_size_mm
        )
        if abs(bin_size_mm - axial_size_mm) > 1e-3:
            raise ValueError(
                "SIMIND has one projection pixel size, but the bin size "
                f"({geometry.bin_size_mm} mm) and axial size "
                f"({geometry.axial_size_mm} mm) differ"
            )
        if not 0.0 < geometry.extent_deg <= 360.5:
            raise ValueError(
                f"extent of rotation must be in (0, 360.5], got {geometry.extent_deg}"
            )
        if geometry.radii_mm is not None:
            if len(geometry.radii_mm) != geometry.num_projections:
                raise ValueError(
                    f"{len(geometry.radii_mm)} radii given for "
                    f"{geometry.num_projections} projections"
                )
            for radius in geometry.radii_mm:
                _require_positive_finite("radii_mm values", radius)
        elif geometry.radius_mm is None:
            raise ValueError("either radius_mm or radii_mm must be provided")
        else:
            _require_positive_finite("radius_mm", geometry.radius_mm)

        cfg = self.config
        cfg.set_flag(5, True)
        cfg.set_value(29, geometry.num_projections)
        # SIMIND rejects extents beyond a full circle, but STIR templates
        # measured against a full turn report 360.001: that difference sits
        # inside the 0.5-degree geometry tolerance, so SIMIND gets 360.
        extent_deg = min(geometry.extent_deg, 360.0)
        sign = 1.0 if geometry.direction == "CW" else -1.0
        cfg.set_value(30, sign * extent_deg)
        cfg.set_value(41, (geometry.start_angle_deg + 180.0) % 360.0)
        cfg.set_value(28, geometry.bin_size_mm / SIMIND_VOXEL_UNIT_CONVERSION)
        cfg.set_value(76, geometry.num_bins)
        cfg.set_value(77, geometry.num_axial)
        # A negative Index 42 makes SIMIND contour the phantom and ignore the radius.
        cfg.set_value(42, 1.0)

        if geometry.radii_mm is not None and len(set(geometry.radii_mm)) == 1:
            cfg.set_value(12, geometry.radii_mm[0] / SIMIND_VOXEL_UNIT_CONVERSION)
            self._acquisition_radii_cm = None
            self._acquisition = geometry
            return

        if geometry.radii_mm is None:
            cfg.set_value(12, geometry.radius_mm / SIMIND_VOXEL_UNIT_CONVERSION)
            self._acquisition_radii_cm = None
        else:
            radii_cm = [r / SIMIND_VOXEL_UNIT_CONVERSION for r in geometry.radii_mm]
            cfg.set_value(12, float(np.mean(radii_cm)))
            self._acquisition_radii_cm = radii_cm
        self._acquisition = geometry

    def set_energy_windows(
        self,
        lower_bounds: Union[float, list[float]],
        upper_bounds: Union[float, list[float]],
        scatter_orders: Union[int, list[int]],
    ) -> None:
        """Write the connector-owned window file selected by a later run().

        A SCATTWIN run uses the file automatically when it has no explicit
        ``FW`` switch; an explicit ``FW`` still takes precedence. Selection
        happens in run(), so changing ``output_prefix`` afterwards is rejected
        there.
        """
        self._validate_output_prefix(self.output_prefix)
        validate_energy_window_prefix(self.output_prefix)
        window_path = self.output_dir / f"{self.output_prefix}.win"
        create_window_file(
            lower_bounds,
            upper_bounds,
            scatter_orders,
            output_filename=str(window_path),
        )
        self._window_file_path = window_path
        if self._config_scoring_routine() is ScoringRoutine.DUMMY:
            lower, upper, _ = validate_energy_windows(
                lower_bounds, upper_bounds, scatter_orders
            )
            self.config.set_value(20, max(upper))
            self.config.set_value(21, min(lower))

    def clear_energy_windows(self) -> None:
        """Stop selecting a window file previously written by this connector."""
        self._window_file_path = None

    def _validate_runtime_operator(
        self,
        runtime_operator: Optional[RuntimeOperator],
        *,
        write_paths: tuple[Path, ...] = (),
    ) -> RuntimeSwitches:
        """Validate the effective switch set and orbit without writing files.

        Builds the switch set run() starts from (operator values override
        automatic and persistent ones, and None removes them) and serialises
        it through the executor, so an illegal switch is rejected before
        phantom inputs, an acquisition orbit or a config are written. run()
        may add a run-local FW for a connector-written window and rechecks the
        final set before any side effect.

        write_paths are the files an adaptor is about to write for this run;
        a supplied orbit that is one of them, or the config destination, is
        rejected dereferenced so a real input is never overwritten by staging.
        """
        if self._window_file_path is not None:
            try:
                validate_energy_window_prefix(self.output_prefix)
            except ValueError as exc:
                raise ValueError(
                    f"{exc}; call set_energy_windows() again after changing "
                    "output_prefix"
                ) from exc
            expected_window_path = self.output_dir / f"{self.output_prefix}.win"
            if self._window_file_path != expected_window_path:
                raise ValueError(
                    "output_prefix changed after set_energy_windows(); call "
                    "set_energy_windows() again before running"
                )

        run_switches_holder = RuntimeSwitches()
        for key, value in self.runtime_switches.switches.items():
            run_switches_holder.set_switch(key, value)
        if (
            self._phantom_mode == "voxel"
            and self.target_photons_per_projection is not None
            and self._resolved_target_nn is not None
        ):
            run_switches_holder.set_switch("NN", self._resolved_target_nn)
        if runtime_operator is not None:
            for key, value in runtime_operator.switches.items():
                run_switches_holder.set_switch(key, value)

        self.executor._serialize_switches(run_switches_holder.switches)

        if runtime_operator is not None and runtime_operator.orbit_file is not None:
            orbit_path = Path(runtime_operator.orbit_file).expanduser().resolve()
            if not orbit_path.exists():
                raise FileNotFoundError(f"Orbit file not found: {orbit_path}")
            if not orbit_path.is_file():
                raise ValueError(f"orbit_file must be a regular file: {orbit_path}")
            self._reject_orbit_write_conflict(orbit_path, write_paths)

        return run_switches_holder

    def _reject_orbit_write_conflict(
        self, orbit_path: Path, write_paths: tuple[Path, ...]
    ) -> None:
        """Reject an orbit this run would overwrite as its config or an input.

        The comparison is dereferenced so a symlink, hardlink or differently
        cased spelling of a destination is caught, while the caller's file is
        left in place rather than detached or renamed.
        """
        destinations = (self.output_dir / f"{self.output_prefix}.smc", *write_paths)
        for destination in destinations:
            if _same_real_file(orbit_path, destination):
                raise ValueError(
                    f"orbit_file {orbit_path} is the same file as this run's "
                    f"destination {destination}; refusing to overwrite it"
                )

    def _voxel_offsets(self, switches: dict) -> tuple[tuple[int, float], ...]:
        if self._phantom_mode == "voxel":
            di = switches.get("DI", 0)
            density_direction = self.config.get_value(32)
            orientation = switches.get("OR")
            if di != 0 or density_direction != 0 or orientation is not None:
                if self.simind_version == 9:
                    raise ValueError(
                        "v9 voxel centring requires DI=0, Index32=0 and default OR"
                    )
                warnings.warn(
                    "DI, Index 32 or OR change the voxel-map orientation, which "
                    "this connector's geometry (and the STIR/SIRF templates) "
                    "assumes is the default. SIMIND v8 accepts them silently, so "
                    "the projections may not match the voxel geometry. Use DI=0, "
                    "Index32=0 and no OR unless you mean to.",
                    UserWarning,
                    stacklevel=3,
                )
        if self.simind_version != 9:
            return ()

        def is_map(code: float, slot: int) -> bool:
            if code in (-1, -5):
                return True
            names = {-2: "vox_man", -3: "vox_brn", -4: "vox_man3"}
            if code not in names:
                return False
            try:
                return Path(self.config.get_data_file(slot)).stem.lower() == names[code]
            except (KeyError, TypeError, ValueError):
                return False

        default_orientation = (
            self.config.get_value(32) == 0
            and switches.get("DI", 0) == 0
            and switches.get("OR") is None
        )
        if self._phantom_mode == "voxel":
            # Config values can be changed after configure_voxel_phantom().
            # Only map components need the voxel-coordinate correction.
            source_map = is_map(self.config.get_value(15), 6)
            density_map = is_map(self.config.get_value(14), 5)
        elif self._phantom_mode == "library" and default_orientation:
            source_map = is_map(self.config.get_value(15), 6)
            density_map = is_map(self.config.get_value(14), 5)
        elif (
            self._phantom_mode is None
            and self.center_config_voxel_maps
            and default_orientation
        ):
            # Preserve each component's explicit shifts independently.
            source_map = (
                is_map(self.config.get_value(15), 6)
                and all(self.config.get_value(i) == 0 for i in (16, 17, 18))
                and switches.get("PU") is None
            )
            density_map = is_map(self.config.get_value(14), 5) and all(
                self.config.get_value(i) == 0 for i in (36, 37, 39)
            )
        else:
            return ()

        if source_map and switches.get("PU") is not None:
            # /PU changes source coordinates to pixel units. Preserve the
            # caller's coordinates and continue centring the density map.
            warnings.warn(
                "With /PU, source shifts are in pixel units and must be set "
                "by the caller. The connector leaves them unchanged.",
                UserWarning,
                stacklevel=3,
            )
            source_map = False

        offsets = []
        if source_map:
            try:
                if "PX" in switches:
                    source_pixel_cm = float(switches["PX"])
                else:
                    # SIMIND defaults the source pixel size to Index 31.
                    source_pixel_cm = float(self.config.get_value(31))
            except (TypeError, ValueError, ZeroDivisionError):
                source_pixel_cm = 0.0
            if math.isfinite(source_pixel_cm) and source_pixel_cm > 0:
                offsets.extend(((17, source_pixel_cm), (18, -source_pixel_cm)))
        if density_map and (self._phantom_mode == "voxel" or self.config.get_flag(11)):
            try:
                density_pixel_cm = 0.5 * float(self.config.get_value(31))
            except (TypeError, ValueError):
                density_pixel_cm = 0.0
            # v9 density maps need a half-pixel shift for mirror-symmetric
            # attenuation. The source map uses its full pixel size.
            if math.isfinite(density_pixel_cm) and density_pixel_cm > 0:
                offsets.extend(((36, density_pixel_cm), (37, -density_pixel_cm)))
        return tuple(offsets)

    def _offset_config(
        self, offsets: tuple[tuple[int, float], ...]
    ) -> SimulationConfig:
        config = copy.deepcopy(self.config)
        for index, offset in offsets:
            config.set_value(index, config.get_value(index) + offset)
        return config

    def config_for_export(self) -> SimulationConfig:
        """Copy the configuration with voxel centring for the selected SIMIND version.

        Use this when writing an SMC for a separate SIMIND invocation. Use the
        same runtime switches as the connector, including the source pixel size.
        """
        return self._offset_config(self._voxel_offsets(self.runtime_switches.switches))

    def run(
        self,
        runtime_operator: Optional[RuntimeOperator] = None,
        *,
        timeout: Optional[float] = None,
        rotate_views: bool = False,
    ) -> dict[str, ProjectionResult]:
        """Run SIMIND and return projection outputs as NumPy arrays.

        For voxel source maps, emits a ``UserWarning`` when the ``NN`` runtime
        switch is ``> 1`` while ``quantization_scale < 1.0`` (default
        ``500 / 32767`` ~0.01526, so ``1.0`` is ~65.5x the default budget):
        raising ``quantization_scale`` up to ``1.0`` scales histories linearly
        with finer ``int16`` dynamic range/precision, so ``NN`` should remain
        ``1`` until ``quantization_scale == 1.0``.

        rotate_views=True runs a voxel phantom one view at a time, rotating the
        maps so that each view is at SIMIND's 0 degrees, where
        strongly oblique photons are attenuated correctly. Seeds are RR (default
        1) plus the view number; .res and .spe files describe the last view.
        """
        if rotate_views:
            return self._run_rotated_views(runtime_operator, timeout)
        if (
            self._phantom_mode == "voxel"
            and self.config.get_value(53) == 1
            and (self.config.get_value(29) > 1 or self.config.get_value(41) % 360)
        ):
            self.logger.warning(
                "SIMIND attenuates strongly oblique photons wrongly away from its "
                "0 degree view; use run(rotate_views=True)"
            )
        self._outputs = None
        self._orbit_source_paths = ()

        # Fail before writing a generated acquisition orbit, staging a supplied
        # orbit, saving the config or clearing stale outputs when the run cannot
        # be supported or the prefix is no longer safe.
        self._validate_output_prefix(self.output_prefix)
        routine = self._config_scoring_routine()
        run_switches_holder = self._validate_runtime_operator(runtime_operator)

        # Resolve the one window file SIMIND and derivation will share before
        # staging an orbit, saving the config or clearing stale outputs. An
        # existing default-named scattwin.win is never selected implicitly.
        window_file = self._resolve_window_file(routine, run_switches_holder)

        nn = int(run_switches_holder.switches.get("NN", 1))
        if (
            self._phantom_mode == "voxel"
            and self.target_photons_per_projection is None
            and nn > 1
            and self.quantization_scale < 1.0
        ):
            warnings.warn(
                f"NN={nn} is set with quantization_scale={self.quantization_scale:.5g} "
                f"< 1.0 (default {DEFAULT_QUANTIZATION_SCALE:.5f} = 500/{MAX_SOURCE}, "
                "so 1.0 is ~65.5x the default budget). Both scale photon histories "
                "linearly, but raising quantization_scale up to 1.0 gives finer "
                "int16 source-map dynamic range/precision; leave NN=1 until "
                "quantization_scale == 1.0.",
                UserWarning,
                stacklevel=2,
            )

        if (
            routine is ScoringRoutine.SCATTWIN
            and self.simind_version == 9
            and platform.system() == "Linux"
        ):
            warnings.warn(
                "Earlier SIMIND v9.0 Linux builds could crash or silently corrupt "
                "SCATTWIN projections. Check the build date in the .res file. "
                "The 23 December 2026 Intel build passed our smoke tests.",
                RuntimeWarning,
                stacklevel=2,
            )

        try:
            cutoff_kev = float(self.config.get_value(83))
        except (IndexError, TypeError, ValueError):
            cutoff_kev = 0.0
        if cutoff_kev != 0.0:
            warnings.warn(
                f"Index 83 (CutoffEnergy)={cutoff_kev:g} sets MaxScatterOrder "
                "to 10. Set Index 83 to 0 to control scatter order explicitly, "
                "including primary-only runs (/SC:0).",
                UserWarning,
                stacklevel=2,
            )

        voxel_offsets = self._voxel_offsets(run_switches_holder.switches)

        if self._phantom_mode is None:
            self.logger.warning(
                "No phantom configured; SIMIND will use the phantom defined by "
                "the configuration (Index 14/15 and any files it references)."
            )

        mpi_kwargs = {}
        if self._mpi is not None:
            processes, split = self._mpi
            if split:
                raw_projections = self.config.get_value(29)
                if isinstance(raw_projections, (bool, np.bool_)):
                    raise ValueError(
                        "split_projections needs the number of projections "
                        f"(Index 29) to be an integer > 0, got "
                        f"{type(raw_projections).__name__}"
                    )
                try:
                    proj_float = float(raw_projections)
                    if not math.isfinite(proj_float) or not proj_float.is_integer():
                        raise ValueError("not an integer")
                    num_projections = int(proj_float)
                except (TypeError, ValueError, OverflowError) as exc:
                    # Report only the type: interpolating a repr() of a huge
                    # int/Fraction can itself raise the int-string digit limit.
                    raise ValueError(
                        "split_projections needs the number of projections "
                        f"(Index 29) to be an integer, got "
                        f"{type(raw_projections).__name__}"
                    ) from exc
                if num_projections <= 0:
                    raise ValueError(
                        "split_projections needs the number of projections "
                        f"(Index 29) to be > 0, got {num_projections}"
                    )
                if num_projections % processes != 0:
                    raise ValueError(
                        f"split_projections needs the number of projections "
                        f"({num_projections}) to be a multiple of the MPI "
                        f"processes ({processes})"
                    )
                # simind_mpi /MP gathers SCATTWIN images, but PENETRATE writes
                # only the primary process's share of the projections.
                if self._is_penetrate_routine():
                    raise ValueError(
                        "split_projections does not work with the PENETRATE "
                        "scoring routine: simind_mpi writes only the primary "
                        "process's projections"
                    )
            elif processes > 1 and "RR" in run_switches_holder.switches:
                # Every process seeds from the same RR, so all of them repeat
                # the same histories and the summed result equals a serial run.
                raise ValueError(
                    "A fixed RR seed gives every MPI process the same histories, "
                    "so replicate MPI adds no statistics; remove RR (simind_mpi then "
                    "seeds process r as RR=r+1) or use split_projections"
                )
            mpi_kwargs = {"mpi_processes": processes, "split_projections": split}

        # The effective switches are validated and serialised above, before an
        # explicit orbit is staged or the acquisition orbit below is written.
        # An explicit runtime orbit wins: the acquisition orbit is only
        # generated when none was supplied, so a supplied orbit at (or aliased
        # to) the acquisition pathname is never overwritten before staging.
        orbit_file = None
        if runtime_operator is not None and runtime_operator.orbit_file is not None:
            orbit_file = self._prepare_orbit_file(runtime_operator.orbit_file)
        elif self._acquisition_radii_cm is not None:
            orbit_file = self.output_dir / f"{self.output_prefix}_acquisition.cor"
            # SIMIND's own .cor layout (Index 42 < 0 writes one radius per line
            # in cm at %12.3f followed by the centre bin, Index 76 / 2, at %6d).
            # Written here so a matrix size changed after the template counts.
            centre_bin = int(self.config.get_value(76)) // 2
            orbit_file.write_text(
                "".join(
                    f"{r:12.3f}{centre_bin:6d}\n" for r in self._acquisition_radii_cm
                )
            )

        if self._phantom_extent_mm is not None:
            bin_mm = float(self.config.get_value(28)) * SIMIND_VOXEL_UNIT_CONVERSION
            width_mm, length_mm = self._phantom_extent_mm
            fov_width_mm = float(self.config.get_value(76)) * bin_mm
            fov_length_mm = float(self.config.get_value(77)) * bin_mm
            if width_mm > fov_width_mm:
                self.logger.warning(
                    "The phantom (%.1f mm across) is wider than the projection "
                    "field of view (%.1f mm)",
                    width_mm,
                    fov_width_mm,
                )
            if length_mm > fov_length_mm:
                self.logger.warning(
                    "The phantom (%.1f mm axially) is longer than the projection "
                    "field of view (%.1f mm)",
                    length_mm,
                    fov_length_mm,
                )

        # Configuration-defined phantoms also need Interfile SPECT outputs.
        self.config.set_flag(5, True)
        self.config.set_flag(14, True)

        run_config = (
            self._offset_config(voxel_offsets) if voxel_offsets else self.config
        )
        config_path = self.output_dir / self.output_prefix
        run_config.save_file(config_path)

        self._clear_previous_outputs(window_file)
        self.executor.run_simulation(
            self.output_prefix,
            orbit_file,
            run_switches_holder.switches,
            cwd=self.output_dir,
            timeout=timeout,
            **mpi_kwargs,
        )
        if self._phantom_mode == "voxel":
            self._last_photon_multiplier = nn

        header_files = self._ensure_interfile_headers()
        header_files = header_files + self._derive_primary_headers(
            header_files, window_file
        )
        self._outputs = self._load_projection_outputs(header_files)
        return self._outputs

    def _run_rotated_views(
        self,
        runtime_operator: Optional[RuntimeOperator],
        timeout: Optional[float],
    ) -> dict[str, ProjectionResult]:
        operator = runtime_operator or RuntimeOperator()
        switches = self._validate_runtime_operator(operator).switches
        self._outputs = None
        if (
            self._phantom_mode != "voxel"
            or self._mpi is not None
            or operator.orbit_file is not None
            or switches.keys()
            & {"12", "29", "30", "41", "DI", "FD", "FS", "OR", "PR", "PU"}
            or any(self.config.get_value(i) for i in (16, 17, 18, 32, 36, 37, 39))
        ):
            raise ValueError(
                "rotate_views needs a voxel phantom from configure_voxel_phantom "
                "with default orientation and no map shifts, MPI, orbit file or "
                "geometry switches"
            )
        n_views = int(self.config.get_value(29))
        extent = float(self.config.get_value(30))
        start = float(self.config.get_value(41))
        shape = tuple(int(self.config.get_value(i)) for i in (34, 81, 78))
        paths = [
            self.output_dir / f"{self.output_prefix}{suffix}"
            for suffix in ("_src.smi", "_dns.dmi")
        ]
        maps = [np.fromfile(path, np.uint16).reshape(shape) for path in paths]
        y, x = np.indices(shape[1:]) - (np.array(shape[1:]) - 1)[:, None, None] / 2
        outside = np.hypot(y, x) > min(shape[1:]) / 2
        # Density is in mg/cm^3; air in the corners may be lost.
        if maps[0][:, outside].any() or (maps[1][:, outside] > 100).any():
            raise ValueError(
                "rotate_views needs the source and attenuator inside the inscribed "
                "cylinder of the maps; pad them"
            )
        radii = self._acquisition_radii_cm
        seed = int(switches.get("RR", 1))
        views, radii_mm, contoured = [], [], False
        try:
            self.config.set_value(29, 1)
            self.config.set_value(41, 0.0)
            for view in range(n_views):
                angle = (start + view * extent / n_views) % 360
                for path, array in zip(paths, maps):
                    turned, coverage = _rotate_map_forward(array, angle)
                    if path is paths[0]:
                        # Largest-remainder quantization preserves the exact
                        # integer history total without changing the activity
                        # distribution through a global renormalization.
                        if not np.isfinite(turned).all():
                            raise ValueError(
                                f"rotate_views produced non-finite source weights at "
                                f"view {view} (angle {angle:g} degrees)"
                            )
                        if not math.isclose(
                            float(turned.sum()),
                            float(array.sum()),
                            rel_tol=1e-10,
                            abs_tol=1e-8,
                        ):
                            raise ValueError(
                                f"rotate_views lost source-map weight at view {view} "
                                f"(angle {angle:g} degrees); pad the source map"
                            )
                        fractions = turned - np.floor(turned)
                        turned = np.floor(turned)
                        remainder = int(array.sum()) - int(turned.sum())
                        if remainder < 0 or remainder > fractions.size:
                            raise ValueError(
                                "rotate_views could not quantize source map"
                            )
                        if remainder:
                            order = np.argsort(fractions.ravel(), kind="stable")
                            turned.ravel()[order[-remainder:]] += 1
                        if turned.max(initial=0) > MAX_SOURCE:
                            raise ValueError(
                                "rotate_views source map exceeds SIMIND's per-voxel "
                                "source limit after rotation; reduce quantization scale"
                            )
                    else:
                        significant = array > 100
                        lost_density = float(
                            (array * (1 - coverage[None, :, :]) * significant).sum()
                        )
                        expected_density = float((array * significant).sum())
                        if lost_density > max(1e-8, expected_density * 1e-6):
                            raise ValueError(
                                f"rotate_views lost significant attenuator density at "
                                f"view {view} (angle {angle:g} degrees); pad the map"
                            )
                        turned = np.rint(turned)
                        if turned.max(initial=0) > np.iinfo(np.uint16).max:
                            raise ValueError(
                                "rotate_views density exceeds uint16 range"
                            )
                    np.round(turned).astype(np.uint16).tofile(path)
                if radii is not None:
                    self._acquisition_radii_cm = [radii[view]]
                run_operator = RuntimeOperator({**switches, "RR": seed + view})
                views.append(self.run(run_operator, timeout=timeout))
                # Single-view headers have no orbit. SIMIND writes .cor when it
                # contours the phantom (Index 42 < 0).
                orbit = self.output_dir / f"{self.output_prefix}.cor"
                if radii is not None:
                    radius_cm = radii[view]
                elif orbit.is_file():
                    radius_cm, contoured = float(orbit.read_text().split()[0]), True
                else:
                    radius_cm = self.config.get_value(12)
                radii_mm.append(round(radius_cm * SIMIND_VOXEL_UNIT_CONVERSION, 1))
        finally:
            self.config.set_value(29, n_views)
            self.config.set_value(41, start)
            self._acquisition_radii_cm = radii
            for path, array in zip(paths, maps):
                array.tofile(path)
            self.config_for_export().save_file(self.output_dir / self.output_prefix)
            self._outputs = None

        outputs = {}
        for key, last in views[-1].items():
            np.concatenate([v[key].projection for v in views]).tofile(last.data_path)
            header = InterfileHeader.from_file(last.header_path)
            duration = float(header.get("image duration (sec) [1]"))
            header.set("image duration (sec) [1]", duration * n_views)
            header.set("!number of projections", n_views)
            header.set("!extent of rotation", abs(extent))
            header.set("!direction of rotation", "CCW" if extent < 0 else "CW")
            header.set("start angle", (start + 180) % 360)
            circular = radii is None and not contoured
            header.set("orbit", "circular" if circular else "non-circular")
            header.set(
                "Radius" if circular else "Radii",
                radii_mm[0] if circular else radii_mm,
            )
            header.write(last.header_path)
            # SIMIND's own header still describes a single view.
            last.header_path.with_suffix(".h00").unlink(missing_ok=True)
            stacked = load_interfile_array(last.header_path)
            outputs[key] = replace(
                last,
                projection=stacked.array,
                metadata={**last.metadata, **stacked.metadata},
            )
        for path in self.output_dir.glob(f"{self.output_prefix}.h[0-9][0-9]"):
            path.unlink()
        self._outputs = outputs
        return outputs

    def get_outputs(self) -> dict[str, ProjectionResult]:
        """Return cached outputs from the last completed run."""
        if self._outputs is None:
            raise RuntimeError("No outputs are available. Run the connector first.")
        return self._outputs

    def get_config(self) -> SimulationConfig:
        return self.config

    def get_scoring_routine(self) -> ScoringRoutine:
        """Return the scoring routine configured for this connector."""
        return self._config_scoring_routine()

    _OUTPUT_SUFFIXES = {".h00", ".hs", ".a00", ".s", ".win"}

    def _window_file_for_run(self, switches: dict) -> Optional[Path]:
        """Select a window file from the run-local switches, if any.

        An explicit ``FW`` wins. Otherwise a SCATTWIN run may select the file
        this instance last wrote with set_energy_windows(), while it still
        belongs to the current output directory. An existing default-named
        scattwin.win is never selected implicitly.
        """
        fw = switches.get("FW")
        if fw:
            return self.output_dir / f"{fw}.win"
        if (
            self._window_file_path is not None
            and self._window_file_path.parent == self.output_dir
        ):
            return self._window_file_path
        return None

    def _resolve_window_file(
        self,
        routine: ScoringRoutine,
        run_switches: RuntimeSwitches,
    ) -> Optional[Path]:
        """Resolve and validate the single window file this run will use.

        Runs once per run() before any side effect. An explicit FW is used
        unchanged; otherwise the connector-written window is selected by
        injecting FW into the run-local holder, never into persistent or
        caller-supplied switch objects. An existing scattwin.win with no
        selection is refused for SCATTWIN so the engine cannot silently reuse
        it, while other routines leave such a file untouched and unselected.
        """
        explicit_fw = bool(run_switches.switches.get("FW"))
        window_file = (
            self._window_file_for_run(run_switches.switches)
            if explicit_fw or routine is ScoringRoutine.SCATTWIN
            else None
        )
        if window_file is not None and not run_switches.switches.get("FW"):
            run_switches.set_switch("FW", self.output_prefix)

        # Re-check the final effective switches, including an injected FW,
        # before orbit staging, config saving, cleanup or execution.
        self.executor._serialize_switches(run_switches.switches)

        if window_file is None:
            stale_default = self.output_dir / "scattwin.win"
            if routine is ScoringRoutine.SCATTWIN and stale_default.is_file():
                raise ValueError(
                    "scattwin.win exists in the output directory but this "
                    "SCATTWIN run has no selected window file; delete or move "
                    "the stale file, call set_energy_windows() to select the "
                    "connector-written window, or pass FW='scattwin' to use the "
                    "existing file explicitly"
                )
            return None

        if not window_file.is_file():
            raise FileNotFoundError(
                f"Selected window file not found: {window_file}; call "
                "set_energy_windows() again or choose an existing FW file"
            )
        return window_file

    @staticmethod
    def _read_window_orders(window_file: Path) -> list[Optional[int]]:
        """Scatter order of each window line; None for keyword or malformed lines."""
        orders: list[Optional[int]] = []
        for line in window_file.read_text().splitlines():
            lowered = line.lower()
            fields = line.split(",")
            if "dew" in lowered or "tew" in lowered or len(fields) != 3:
                orders.append(None)
                continue
            try:
                value = float(fields[2])
            except ValueError:
                orders.append(None)
                continue
            orders.append(int(value) if value.is_integer() else None)
        return orders

    def _clear_previous_outputs(self, window_file: Optional[Path] = None) -> None:
        """Delete stale outputs from earlier runs sharing this prefix.

        Connector-written inputs (``{prefix}_src.smi`` / ``{prefix}_dns.dmi``)
        and the selected window file are protected because SIMIND still needs
        them on disk. A caller's default-named ``scattwin.win`` is never
        treated as a deletable output. The caller-supplied orbit source is
        protected too, by name and by file identity, so cleanup cannot delete
        it through a symlink, a hardlink or a differently-cased spelling on a
        case-insensitive filesystem.
        """
        if window_file is None:
            window_file = self._window_file_for_run({})
        protected = {
            f"{self.output_prefix}_src.smi",
            f"{self.output_prefix}_dns.dmi",
            "scattwin.win",
        }
        for win in (window_file, self._window_file_path):
            if win is not None and win.parent == self.output_dir:
                protected.add(win.name)
        for slot in (5, 6):
            try:
                protected.add(self.config.get_data_file(slot))
            except KeyError:
                pass
        protected_ids: set[tuple[int, int]] = set()
        for orbit_source in self._orbit_source_paths:
            if orbit_source.parent.resolve() == self.output_dir:
                protected.add(orbit_source.name)
            protected_ids |= _file_identity(orbit_source)

        def is_protected(path: Path) -> bool:
            return path.name in protected or bool(_file_identity(path) & protected_ids)

        sub_prefix = f"{self.output_prefix}_"
        for path in sorted(self.output_dir.iterdir()):
            if not path.is_file() or is_protected(path):
                continue
            if path.stem == self.output_prefix:
                if path.suffix in self._OUTPUT_SUFFIXES or re.fullmatch(
                    r"\.[hb]\d{2,}", path.suffix
                ):
                    path.unlink()
            elif path.stem.startswith(sub_prefix) and (
                path.suffix in _SUB_OUTPUT_SUFFIXES
                or re.fullmatch(r"\.h\d{2,}", path.suffix)
            ):
                rest = path.stem[len(sub_prefix) :]
                base = rest.removesuffix("_tmpl")
                if (
                    re.fullmatch(r"(?:tot|sca|pri|air|ai2)_w\d+", base)
                    or re.fullmatch(r"component_\d+", rest)
                    or re.fullmatch(r"b\d{2}", base)
                    or base in _PENETRATE_SLUGS
                    or rest == f"{self.output_prefix}_tmpl"
                ):
                    path.unlink()

        for suffix in (".res", ".bis", ".spe", ".cor", ".hct", ".ict"):
            stale = self.output_dir / f"{self.output_prefix}{suffix}"
            if stale.is_file() and not is_protected(stale):
                stale.unlink()

    def _prepare_orbit_file(self, orbit_file: Optional[PathLike]) -> Optional[Path]:
        if orbit_file is None:
            return None

        supplied_path = Path(orbit_file).expanduser()
        orbit_path = supplied_path.resolve()
        if not orbit_path.exists():
            raise FileNotFoundError(f"Orbit file not found: {orbit_path}")
        if not orbit_path.is_file():
            raise ValueError(f"orbit_file must be a regular file: {orbit_path}")
        self._orbit_source_paths = (supplied_path, orbit_path)

        # SIMIND lowercases file names, so pass it a lower-case copy staged
        # under a connector-owned name. The caller's orbit may share its
        # basename with a protected input, so it is never used in place.
        target = self.output_dir / f"{self.output_prefix}_orbit.cor"
        if orbit_path == target or _same_file_entry(target, supplied_path):
            return target

        # Drop a pre-existing alias at the target (for example a symlink to
        # the orbit source) so copy2 writes a real file instead of following
        # the link. Never unlink the caller's own file: on a case-insensitive
        # filesystem, or when the supplied path is an external symlink whose
        # referent is the target, the target is that same directory entry.
        if target.is_symlink() or target.exists():
            if _same_file_entry(target, supplied_path) or _same_file_entry(
                target, orbit_path
            ):
                return target
            target.unlink()
        shutil.copy2(orbit_path, target)
        return target

    def _ensure_interfile_headers(self) -> list[Path]:
        if self._is_penetrate_routine():
            h00_file = self.converter.find_penetrate_h00_file(
                self.output_prefix, str(self.output_dir)
            )
            if h00_file is None:
                raise FileNotFoundError(
                    f"No PENETRATE .h00 file found for prefix {self.output_prefix!r} "
                    f"in {self.output_dir}"
                )
            self.converter.create_penetrate_headers_from_template(
                h00_file, self.output_prefix, str(self.output_dir)
            )
            hs_files = sorted(
                self.output_dir.glob(f"{self.output_prefix}_component_*.hs")
            )
        else:
            h00_files = sorted(
                set(self.output_dir.glob(f"{self.output_prefix}_*.h00"))
                | set(self.output_dir.glob(f"{self.output_prefix}.h00"))
            )
            for h00_file in h00_files:
                hs_file = h00_file.with_suffix(".hs")
                self.converter.convert_file(str(h00_file), str(hs_file))

            hs_files = sorted(
                set(self.output_dir.glob(f"{self.output_prefix}_*.hs"))
                | {h00_file.with_suffix(".hs") for h00_file in h00_files}
            )
        if not hs_files:
            raise FileNotFoundError(
                f"No projection headers (.hs) found for prefix {self.output_prefix!r} "
                f"in {self.output_dir}"
            )

        return hs_files

    def _derive_primary_headers(
        self,
        header_files: list[Path],
        window_file: Optional[Path],
    ) -> list[Path]:
        """Derive the missing order-0 scatter/primary image from available pairs.

        Uses the single window file selected for this run, if any.
        """
        self._derived_keys = {}
        if window_file is None or not window_file.is_file():
            return []
        orders = self._read_window_orders(window_file)
        names = {path.name for path in header_files}
        tot_prefix = f"{self.output_prefix}_tot_w"
        derived = []
        for tot_header in header_files:
            if not tot_header.stem.startswith(tot_prefix):
                continue
            window = tot_header.stem[len(tot_prefix) :]
            index = int(window) - 1
            if index >= len(orders) or orders[index] != 0:
                continue
            sca_header = tot_header.with_name(f"{self.output_prefix}_sca_w{window}.hs")
            pri_header = tot_header.with_name(f"{self.output_prefix}_pri_w{window}.hs")
            derive_pri = pri_header.name not in names and sca_header.name in names
            derive_sca = sca_header.name not in names and pri_header.name in names
            if not (derive_pri or derive_sca):
                continue
            try:
                total = load_interfile_array(tot_header).array
            except Exception as exc:
                raise SimulationError(
                    f"Could not load SIMIND output {tot_header}: {exc}"
                ) from exc
            component_header = sca_header if derive_pri else pri_header
            try:
                component = load_interfile_array(component_header).array
            except Exception as exc:
                raise SimulationError(
                    f"Could not load SIMIND output {component_header}: {exc}"
                ) from exc
            if total.shape != component.shape:
                raise SimulationError(
                    f"Could not derive an order-0 component from {tot_header} and "
                    f"{component_header}: shape mismatch ({total.shape} vs "
                    f"{component.shape})"
                )
            target_header = pri_header if derive_pri else sca_header
            target_data = target_header.with_suffix(".a00")
            (total - component).astype("<f4").tofile(target_data)
            header = InterfileHeader.from_file(tot_header)
            header.set("!name of data file", target_data.name)
            header.set("!number format", "float")
            header.set("!number of bytes per pixel", 4)
            header.set("imagedata byte order", "LITTLEENDIAN")
            header.set("!data offset in bytes", 0)
            header.write(target_header)
            derived.append(target_header)
            names.add(target_header.name)
            self._derived_keys[self._extract_output_key(target_header)] = (
                "tot - sca" if derive_pri else "tot - pri"
            )
        return derived

    def _load_projection_outputs(
        self, header_files: list[Path]
    ) -> dict[str, ProjectionResult]:
        outputs: dict[str, ProjectionResult] = {}

        for header_path in header_files:
            try:
                interfile = load_interfile_array(header_path)
            except Exception as exc:
                raise SimulationError(
                    f"Could not load SIMIND output {header_path}: {exc}"
                ) from exc

            key = self._extract_output_key(header_path)
            if key in outputs:
                raise SimulationError(
                    f"Multiple SIMIND output headers map to output key {key!r}: "
                    f"{outputs[key].header_path} and {header_path}"
                )
            outputs[key] = ProjectionResult(
                projection=interfile.array,
                header_path=interfile.header_path,
                data_path=interfile.data_path,
                metadata=(
                    {**interfile.metadata, "derived": self._derived_keys[key]}
                    if key in self._derived_keys
                    else interfile.metadata
                ),
            )

        if not outputs:
            raise RuntimeError(
                f"No valid outputs were parsed from headers in {self.output_dir}"
            )

        return outputs

    def _extract_output_key(self, header_path: Path) -> str:
        stem = header_path.stem

        component_prefix = f"{self.output_prefix}_component_"
        if stem.startswith(component_prefix):
            suffix = stem[len(component_prefix) :]
            if suffix.isdigit():
                component_id = int(suffix)
                with contextlib.suppress(ValueError):
                    return PenetrateOutputType(component_id).slug
                return f"b{component_id:02d}"

        if stem.startswith(self.output_prefix):
            stem = stem[len(self.output_prefix) :]
        return stem.lstrip("_") or header_path.stem

    @staticmethod
    def _coerce_scoring_routine(value: Any, source: str) -> ScoringRoutine:
        """Return a ScoringRoutine for a config value without rounding it."""
        if isinstance(value, (bool, np.bool_)):
            raise ValueError(
                f"scoring_routine {value!r} from {source} is not a valid "
                "ScoringRoutine value"
            )
        if isinstance(value, numbers.Integral):
            integral = int(value)
        else:
            try:
                integral = int(value)
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValueError(
                    f"scoring_routine {value!r} from {source} is not a valid "
                    "ScoringRoutine value"
                ) from exc
            # Compare against the original value so an exact non-integral
            # Decimal/Fraction is not collapsed to an int by a lossy float.
            if value != integral:
                raise ValueError(
                    f"scoring_routine {value!r} from {source} is not an integral "
                    "ScoringRoutine value"
                )
        try:
            return ScoringRoutine(integral)
        except ValueError as exc:
            raise ValueError(
                f"scoring_routine {value!r} from {source} is not a valid "
                "ScoringRoutine value"
            ) from exc

    @staticmethod
    def _validate_supported_scoring_routine(routine: ScoringRoutine) -> None:
        if routine not in _SUPPORTED_SCORING_ROUTINES:
            raise ValueError(
                f"scoring_routine {routine.name} ({routine.value}) is not "
                "supported by the Interfile connector; supported routines are "
                "DUMMY (0), SCATTWIN (1) and PENETRATE (4)."
            )

    def _config_scoring_routine(self) -> ScoringRoutine:
        try:
            value = self.config.get_value("scoring_routine")
        except IndexError:
            # A short config omits Index 84 entirely. SIMIND's serializer pads
            # it to zero, so an absent routine is effectively DUMMY.
            return ScoringRoutine.DUMMY
        routine = self._coerce_scoring_routine(value, source="the configuration")
        self._validate_supported_scoring_routine(routine)
        return routine

    def _is_penetrate_routine(self) -> bool:
        return self._config_scoring_routine() is ScoringRoutine.PENETRATE


__all__ = [
    "ProjectionResult",
    "RuntimeOperator",
    "SimindPythonConnector",
]
