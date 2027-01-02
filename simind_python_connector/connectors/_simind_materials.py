"""Read the SIMIND phantom material attenuation model when it is installed."""

from __future__ import annotations

import os
import re
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

from simind_python_connector.converters.attenuation import get_attenuation_coefficient


_DEFAULT_DENSITY_THRESHOLD_MG_CM3 = 1170.0
_UNSET = object()
_INI_VALUE_PATTERN = re.compile(
    r"^\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[Ee][+-]?\d+)?)\s*"
    r"!\s*(\d+)\.\s*(.*?)\s*$"
)


@dataclass(frozen=True)
class MaterialTable:
    """Material density and mass attenuation from a SIMIND cross-section file."""

    name: str
    reference_density_g_cm3: float
    energies_kev: np.ndarray
    mass_mu_cm2_g: np.ndarray
    fallback_kind: Optional[str] = None

    def mass_attenuation(self, energy_kev: float) -> float:
        """Interpolate mass attenuation linearly, matching SIMIND's grid use."""
        if self.fallback_kind is not None:
            return float(
                get_attenuation_coefficient(self.fallback_kind, energy_kev)
                / self.reference_density_g_cm3
            )
        return float(np.interp(energy_kev, self.energies_kev, self.mass_mu_cm2_g))


@dataclass(frozen=True)
class SimindMaterialModel:
    """The two phantom materials and aligned-map mode used by a SIMIND run."""

    main9: MaterialTable
    main10: MaterialTable
    density_threshold_g_cm3: float
    aligned_map_mode: int


def _settings_candidates(
    executor: object, working_dir: Optional[Path]
) -> tuple[list[Path], bool]:
    """Return likely active SMC directories and whether one was explicitly set."""
    candidates: list[Path] = []
    explicit = False
    for variable in ("SMC_DIR", "SIMIND_SMC_DIR", "SIMIND_DATA_DIR"):
        raw = os.environ.get(variable)
        if raw:
            explicit = True
            path = Path(raw).expanduser()
            if not path.is_absolute() and working_dir is not None:
                path = working_dir / path
            path = path.resolve()
            candidates.extend((path, path / "smc_dir", path / "tutorial"))

    root = os.environ.get("SIMIND_ROOT")
    if root:
        explicit = True
        root_path = Path(root).expanduser()
        if not root_path.is_absolute() and working_dir is not None:
            root_path = working_dir / root_path
        root_path = root_path.resolve()
        candidates.extend((root_path / "smc_dir", root_path / "tutorial"))

    executable = getattr(executor, "executable", None)
    if isinstance(executable, (str, os.PathLike)):
        executable_text = os.fspath(executable)
        if os.sep in executable_text or (os.altsep and os.altsep in executable_text):
            resolved = Path(executable_text).expanduser().resolve()
        else:
            executable_path = shutil.which(executable_text)
            resolved = Path(executable_path).resolve() if executable_path else None
        if resolved is not None:
            binary_dir = resolved.parent
            candidates.extend((binary_dir / "smc_dir", binary_dir / "tutorial"))

    unique: list[Path] = []
    seen: set[Path] = set()
    for candidate in candidates:
        if candidate not in seen:
            unique.append(candidate)
            seen.add(candidate)
    return unique, explicit


def find_simind_settings_dir(
    executor: object, working_dir: Optional[Path] = None
) -> Optional[Path]:
    """Find the settings directory belonging to explicit env or the executable."""
    candidates, explicitly_configured = _settings_candidates(executor, working_dir)
    for candidate in candidates:
        if (candidate / "simind.ini").is_file():
            return candidate
    if explicitly_configured:
        raise FileNotFoundError(
            "Could not find simind.ini under the configured SIMIND settings "
            "directory or SIMIND_ROOT"
        )
    return None


def _ini_parameters(settings_dir: Optional[Path]) -> dict[int, tuple[float, str]]:
    if settings_dir is None:
        return {}
    ini_path = settings_dir / "simind.ini"
    parameters: dict[int, tuple[float, str]] = {}
    try:
        lines = ini_path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError as exc:
        raise FileNotFoundError(
            f"Could not read active SIMIND settings: {ini_path}"
        ) from exc
    for line in lines:
        match = _INI_VALUE_PATTERN.match(line)
        if match:
            value, index, description = match.groups()
            parameters[int(index)] = (float(value), description)
    return parameters


def _runtime_ini_overrides(switches: dict) -> dict[int, float]:
    """Read numeric ``/IN:xNN,valuex`` overrides for material-related fields."""
    value = switches.get("IN")
    if value is None:
        return {}
    if not isinstance(value, str):
        raise ValueError("SIMIND /IN material overrides must be supplied as text")
    overrides: dict[int, float] = {}
    pattern = r"x(\d+)\s*,\s*([^x]*)x"
    for match in re.finditer(pattern, value, re.IGNORECASE):
        index, raw_value = match.groups()
        field = int(index)
        if field in {14, 15, 21, 22}:
            try:
                overrides[field] = float(raw_value.strip())
            except ValueError as exc:
                raise ValueError(
                    f"SIMIND /IN override for field {field} must be numeric"
                ) from exc
    return overrides


def _read_material_table(path: Path, exclusions: int) -> MaterialTable:
    """Read a SIMIND .cr4/.cr5 XCOM table and sum enabled interaction columns."""
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError as exc:
        raise FileNotFoundError(f"Could not read SIMIND material file: {path}") from exc

    density = None
    table_start = None
    for index, line in enumerate(lines):
        lowered = line.lower()
        if "density of the material" in lowered:
            try:
                density = float(line.split()[0])
            except (ValueError, IndexError) as exc:
                raise ValueError(
                    f"Invalid material reference density in {path}"
                ) from exc
        if re.search(r"\benergy\s+photo\s+compton\s+coherent\s+pair\b", lowered):
            table_start = index + 1
            break
    if density is None or not np.isfinite(density) or density <= 0:
        raise ValueError(f"SIMIND material file has no valid reference density: {path}")
    if table_start is None:
        raise ValueError(f"SIMIND material file has no XCOM component table: {path}")

    rows: list[tuple[float, float, float, float, float]] = []
    for line in lines[table_start:]:
        fields = line.split()
        if len(fields) < 5:
            if rows:
                break
            continue
        try:
            row = tuple(float(field) for field in fields[:5])
        except ValueError:
            if rows:
                break
            continue
        if not np.isfinite(row).all():
            raise ValueError(f"SIMIND material table has non-finite values: {path}")
        rows.append(row)  # energy, photo, Compton, coherent, pair
    if len(rows) < 2:
        raise ValueError(f"SIMIND material file has too few XCOM rows: {path}")

    values = np.asarray(rows, dtype=np.float64)
    energies = values[:, 0]
    if np.any(np.diff(energies) <= 0):
        raise ValueError(f"SIMIND material energies must increase strictly: {path}")
    components = values[:, 1:]
    excluded_columns = {1: 2, 2: 1, 3: 3}
    if exclusions not in range(5):
        raise ValueError(f"Invalid SIMIND cross-section exclusion mode {exclusions}")
    if exclusions == 4:
        components = components[:, :1]
    elif exclusions:
        components = np.delete(components, excluded_columns[exclusions], axis=1)
    mass_mu = components.sum(axis=1)
    return MaterialTable(
        name=path.stem,
        reference_density_g_cm3=density,
        energies_kev=energies,
        mass_mu_cm2_g=mass_mu,
    )


def _fallback_material_table(name: str) -> MaterialTable:
    normalized = Path(name).stem.lower()
    if normalized in {"h2o", "water"}:
        return MaterialTable(
            "h2o", 1.0, np.array([], dtype=float), np.array([], dtype=float), "water"
        )
    if normalized == "bone":
        return MaterialTable(
            "bone", 1.85, np.array([], dtype=float), np.array([], dtype=float), "bone"
        )
    raise ValueError(
        f"Unsupported phantom material {name!r}: no active SIMIND table or "
        "packaged XCOM fallback is available"
    )


def _material_table(
    name: str,
    settings_dir: Optional[Path],
    exclusions: int,
) -> MaterialTable:
    if settings_dir is None:
        return _fallback_material_table(name)
    raw = Path(name).expanduser()
    candidates: list[Path] = []
    if raw.is_absolute() or raw.parent != Path("."):
        candidates.append(raw if raw.is_absolute() else settings_dir / raw)
    else:
        suffixes = (
            (raw.suffix,)
            if raw.suffix.lower() in {".cr4", ".cr5"}
            else (".cr4", ".cr5")
        )
        candidates.extend(settings_dir / f"{raw.stem}{suffix}" for suffix in suffixes)
    for candidate in candidates:
        if candidate.is_file():
            return _read_material_table(candidate, exclusions)
    raise FileNotFoundError(
        f"Configured SIMIND phantom material {name!r} was not found in {settings_dir}"
    )


def resolve_material_model(
    config: object,
    runtime_switches: object,
    executor: object,
    *,
    working_dir: Optional[Path] = None,
    settings_dir: object = _UNSET,
) -> SimindMaterialModel:
    """Resolve Main9/Main10, threshold and aligned map mode for a connector."""
    if settings_dir is _UNSET:
        active_settings_dir = find_simind_settings_dir(executor, working_dir)
    else:
        active_settings_dir = settings_dir
    parameters = _ini_parameters(active_settings_dir)
    runtime = (
        runtime_switches
        if isinstance(runtime_switches, dict)
        else getattr(runtime_switches, "switches", {})
    )
    for field, value in _runtime_ini_overrides(runtime).items():
        parameters[field] = (value, "runtime /IN override")
    threshold_mg = parameters.get(21, (_DEFAULT_DENSITY_THRESHOLD_MG_CM3, ""))[0]
    map_mode = _integer_parameter(parameters, 22, 1, range(1, 7))
    if threshold_mg < 0 or not np.isfinite(threshold_mg):
        raise ValueError("SIMIND density threshold field 21 must be finite and >= 0")
    if map_mode not in range(1, 7):
        raise ValueError(f"Unsupported SIMIND aligned-map mode in field 22: {map_mode}")

    material1 = runtime.get("X1") or config.get_data_file(1)
    material2 = runtime.get("X2") or config.get_data_file(2)
    exclusion1 = _integer_parameter(parameters, 14, 0, range(5))
    exclusion2 = _integer_parameter(parameters, 15, 0, range(5))
    return SimindMaterialModel(
        main9=_material_table(str(material1), active_settings_dir, exclusion1),
        main10=_material_table(str(material2), active_settings_dir, exclusion2),
        density_threshold_g_cm3=threshold_mg / 1000.0,
        aligned_map_mode=map_mode,
    )


def _integer_parameter(
    parameters: dict[int, tuple[float, str]], field: int, default: int, allowed
) -> int:
    value = parameters.get(field, (float(default), ""))[0]
    if not np.isfinite(value) or not float(value).is_integer():
        raise ValueError(f"SIMIND field {field} must be an integer, got {value!r}")
    integer = int(value)
    if integer not in allowed:
        raise ValueError(f"Invalid SIMIND field {field} value {integer}")
    return integer


__all__ = ["MaterialTable", "SimindMaterialModel", "resolve_material_model"]
