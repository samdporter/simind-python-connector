"""Interfile header parsing and editing, and loading Interfile data into NumPy."""

from __future__ import annotations

import os
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Union

import numpy as np


PathLike = Union[str, os.PathLike]

_KEY_PREFIX = re.compile(r"^[!\s]+")
_WHITESPACE = re.compile(r"\s+")
_BRACKET = re.compile(r"\s*\[")
_INDEX = re.compile(r"\[ *(\d+) *\]")
_MATRIX_SIZE_KEY = re.compile(r"matrix size \[(\d+)\]")


def normalise_key(key: str) -> str:
    """Canonical form of an Interfile key, used for every lookup.

    Only '!', '_', letter case and spacing are ignored: they differ between
    SIMIND, STIR and our own builders, and STIR normalises '_' as a space.
    A leading '#' is not a key prefix; a '#' line is a comment.
    """
    key = key.replace("_", " ").replace("!", " ")
    key = _KEY_PREFIX.sub("", key.strip())
    key = _WHITESPACE.sub(" ", key).strip()
    key = _BRACKET.sub(" [", key)
    # STIR parses bracket indices numerically, so '[ 1 ]' and '[01]' are '[1]'.
    key = _INDEX.sub(lambda match: f"[{int(match.group(1))}]", key)
    return key.lower()


def _expand_env(line: str) -> str:
    """Replace '${NAME}' with the environment variable, as STIR's reader does.

    An unset variable becomes an empty string; an unterminated '${' is left as is.
    """
    while "${" in line:
        start = line.find("${")
        end = line.find("}", start + 2)
        if end == -1:
            break
        line = (
            line[:start] + os.environ.get(line[start + 2 : end], "") + line[end + 1 :]
        )
    return line


def _find_keyword_end(line: str) -> int:
    """Where STIR's get_keyword ends the keyword, or -1 if it runs to the end.

    The keyword stops at ':=' or at an index '['. A ':' is skipped only when
    another character follows and it is not '='; a ':' in the last column
    stops the scan, so the keyword ends before it.
    """
    start = 0
    while True:
        colon = line.find(":", start)
        bracket = line.find("[", start)
        if bracket != -1 and (colon == -1 or bracket < colon):
            return bracket
        if colon == -1:
            return -1
        if colon + 1 < len(line) and line[colon + 1] != "=":
            start = colon + 1
            continue
        return colon


def parse_interfile_line(line: str) -> tuple[Optional[str], Optional[str]]:
    """Return (key, value) for a 'key := value' line, else (None, None).

    Follows STIR's reader: '${ENV}' is expanded first; comments are ';' lines,
    or any line whose first non-blank character is '#'; the key ends at ':=' or
    at an index '[', skipping any ':' that has a following character other
    than '='. Blank lines, section headers and value-less keys are skipped
    too.
    Keys are returned as written; use normalise_key() to compare them.
    """
    line = _expand_env(line).strip()
    if not line or line.startswith((";", "#")):
        return None, None
    end = _find_keyword_end(line)
    if end == -1:
        return None, None
    if line[end] == "[":
        close = line.find("]", end)
        key = line[: close + 1] if close != -1 else line[:end]
    else:
        key = line[:end]
    equals = line.find("=")
    if equals == -1:
        return None, None
    value = line[equals + 1 :].strip()
    if not value:
        return None, None
    return key.strip(), value


def _is_interfile_terminator(line: str) -> bool:
    """True for '!END OF INTERFILE' (any RHS): STIR stops parsing there.

    `line` must already be continuation-joined; '${ENV}' is expanded here,
    as during parsing.
    """
    stripped = _expand_env(line).strip()
    if not stripped:
        return False
    end = _find_keyword_end(stripped)
    keyword = stripped if end == -1 else stripped[:end]
    return normalise_key(keyword).strip() == "end of interfile"


def _continuation_lines(text: str) -> list[tuple[str, str]]:
    """Join physical lines ending in '\\', as STIR's reader does.

    Returns (raw, logical) pairs: raw is the original text, so writing the
    header back is lossless, and logical is what the parser sees.
    """
    pairs: list[tuple[str, str]] = []
    raw = ""
    logical = ""
    for line in text.splitlines(keepends=True):
        raw += line
        logical += line.rstrip("\r\n")
        if logical.endswith("\\"):
            logical = logical[:-1]
            continue
        pairs.append((raw, logical))
        raw = ""
        logical = ""
    if raw:
        pairs.append((raw, logical))
    return pairs


def _format_value(value) -> str:
    if isinstance(value, (tuple, list)):
        return "{" + ", ".join(str(v) for v in value) + "}"
    return str(value)


@dataclass
class InterfileEntry:
    """One line of a header; key and value are None for non-key lines.

    text is the raw source, kept for lossless writing, and logical is the
    continuation-joined line the parser sees. It defaults to text, so the
    three-argument constructor keeps working.
    """

    text: str
    key: Optional[str]
    value: Optional[str]
    logical: Optional[str] = None

    def __post_init__(self) -> None:
        if self.logical is None:
            self.logical = self.text

    @classmethod
    def from_line(cls, line: str, logical: Optional[str] = None) -> "InterfileEntry":
        """One entry from `line`; `logical` is parsed instead when a
        continuation has joined several physical lines into one."""
        if logical is None:
            logical = line
        key, value = parse_interfile_line(logical)
        if not line.endswith("\n"):
            line = line + "\n"
        return cls(text=line, key=key, value=value, logical=logical)

    @classmethod
    def from_key_value(cls, key: str, value) -> "InterfileEntry":
        value_str = _format_value(value)
        logical = f"{key} := {value_str}"
        return cls(text=f"{logical}\n", key=key, value=value_str, logical=logical)

    def set_value(self, value) -> None:
        self.value = _format_value(value)
        self.logical = f"{self.key} := {self.value}"
        self.text = f"{self.logical}\n"


class InterfileHeader:
    """Editable Interfile header that keeps the original lines when written."""

    def __init__(self, entries: list[InterfileEntry]):
        self._entries = entries

    @classmethod
    def from_file(cls, path: PathLike) -> "InterfileHeader":
        with open(path, "r") as file:
            return cls.from_text(file.read())

    @classmethod
    def from_text(cls, text: str) -> "InterfileHeader":
        entries: list[InterfileEntry] = []
        terminated = False
        for raw, logical in _continuation_lines(text):
            entry = InterfileEntry.from_line(raw, logical)
            if terminated:
                entry = InterfileEntry(
                    text=entry.text, key=None, value=None, logical=entry.logical
                )
            elif _is_interfile_terminator(logical):
                terminated = True
            entries.append(entry)
        return cls(entries)

    def copy(self) -> "InterfileHeader":
        return InterfileHeader(
            [InterfileEntry(e.text, e.key, e.value, e.logical) for e in self._entries]
        )

    def _find_last(self, key: str) -> Optional[InterfileEntry]:
        wanted = normalise_key(key)
        for entry in reversed(self._entries):
            if entry.key is not None and normalise_key(entry.key) == wanted:
                return entry
        return None

    def get(self, key: str, default: Optional[str] = None) -> Optional[str]:
        entry = self._find_last(key)
        return entry.value if entry is not None else default

    def set(self, key: str, value) -> None:
        entry = self._find_last(key)
        if entry is not None:
            entry.set_value(value)
            return
        new_entry = InterfileEntry.from_key_value(key, value)
        # STIR stops parsing at !END OF INTERFILE, so a new key must go
        # before it to be seen. The terminator line parses without a key.
        terminator = next(
            (
                index
                for index, entry in enumerate(self._entries)
                if _is_interfile_terminator(entry.logical)
            ),
            None,
        )
        if terminator is None:
            self._entries.append(new_entry)
        else:
            self._entries.insert(terminator, new_entry)

    def remove(self, key: str) -> None:
        """Drop every entry whose normalised key matches."""
        wanted = normalise_key(key)
        self._entries = [
            entry
            for entry in self._entries
            if entry.key is None or normalise_key(entry.key) != wanted
        ]

    def set_all(self, key: str, value) -> None:
        """Update every entry whose normalised key matches, inserting if none."""
        wanted = normalise_key(key)
        matched = False
        for entry in self._entries:
            if entry.key is not None and normalise_key(entry.key) == wanted:
                entry.set_value(value)
                matched = True
        if not matched:
            self.set(key, value)

    def insert(self, index: int, key: str, value) -> None:
        index = max(0, min(index, len(self._entries)))
        self._entries.insert(index, InterfileEntry.from_key_value(key, value))

    def items(self) -> list[tuple[str, str]]:
        return [(e.key, e.value) for e in self._entries if e.key is not None]

    def as_dict(self) -> dict[str, str]:
        return {normalise_key(key): value for key, value in self.items()}

    def write(self, path: PathLike) -> None:
        with open(path, "w") as file:
            for entry in self._entries:
                file.write(entry.text)


def read_header(source) -> InterfileHeader:
    """Read a header from a path, or from an object that can write itself."""
    if isinstance(source, (str, os.PathLike)):
        return InterfileHeader.from_file(source)
    writer = getattr(source, "write", None) or getattr(source, "write_to_file", None)
    if writer is None:
        raise TypeError("source must be a path or an object with a write(path) method")
    with tempfile.TemporaryDirectory() as tmp_dir:
        header_path = Path(tmp_dir) / "header.hs"
        writer(str(header_path))
        return InterfileHeader.from_file(header_path)


@dataclass(frozen=True)
class InterfileArray:
    """NumPy payload and file references parsed from an Interfile header."""

    array: np.ndarray
    header_path: Path
    data_path: Path
    metadata: dict[str, str]


def _matrix_shape(values: dict[str, str]) -> tuple[int, ...]:
    sizes: dict[int, int] = {}
    for key, raw in values.items():
        match = _MATRIX_SIZE_KEY.fullmatch(key)
        if match:
            sizes[int(match.group(1))] = int(raw)
    if not sizes:
        raise ValueError("No 'matrix size [i]' entries found in Interfile header")
    # STIR sizes its matrix-information vectors from the declared dimension
    # count; without 'number of dimensions' the entries present define it.
    declared = values.get("number of dimensions")
    if declared is None:
        count, basis = len(sizes), "with no gaps"
    else:
        try:
            count = int(declared)
        except ValueError as exc:
            raise ValueError(
                f"Invalid 'number of dimensions' in Interfile header: {declared!r}"
            ) from exc
        basis = "as declared by 'number of dimensions'"
    if sorted(sizes) != list(range(1, count + 1)):
        raise ValueError(
            f"'matrix size [i]' entries must be 1..{count} {basis}, "
            f"found {sorted(sizes)}"
        )
    ordered = [sizes[index] for index in sorted(sizes)]
    if any(size <= 0 for size in ordered):
        raise ValueError(f"Invalid matrix sizes in header: {ordered}")
    # Interfile axis [1] changes fastest, so it is the last NumPy axis.
    return tuple(reversed(ordered))


def _number_dtype(values: dict[str, str]) -> np.dtype:
    number_format = values.get("number format", "float").strip()
    bytes_raw = values.get("number of bytes per pixel")
    bytes_per_pixel = int(float(bytes_raw)) if bytes_raw else 4
    lowered = number_format.lower()
    if "float" in lowered:
        kind = "f"
    elif "unsigned" in lowered:
        kind = "u"
    elif "signed" in lowered or "integer" in lowered:
        kind = "i"
    else:
        raise ValueError(f"Unsupported Interfile number format: {number_format!r}")
    dtype = np.dtype(f"{kind}{bytes_per_pixel}")
    byte_order = values.get("imagedata byte order", "").lower()
    if "big" in byte_order:
        return dtype.newbyteorder(">")
    if "little" in byte_order:
        return dtype.newbyteorder("<")
    return dtype.newbyteorder("=")


def _projection_count(values: dict[str, str]) -> Optional[int]:
    for key in (
        "number of projections",
        "total number of images",
        "number of images/energy window",
    ):
        raw = values.get(key)
        if raw is None:
            continue
        try:
            count = int(float(raw))
        except ValueError:
            return None
        return count if count > 0 else None
    return None


def _leading_axis_count(
    values: dict[str, str], plane_elements: int, payload_elements: int
) -> Optional[int]:
    if plane_elements <= 0:
        return None
    count = _projection_count(values)
    if count is not None:
        return count
    if payload_elements % plane_elements == 0:
        inferred = payload_elements // plane_elements
        if inferred > 0:
            return inferred
    return 1


def load_interfile_array(header_path: PathLike) -> InterfileArray:
    """Load the data referenced by an Interfile header into NumPy."""
    header_path = Path(header_path).expanduser().resolve()
    header = InterfileHeader.from_file(header_path)
    values = header.as_dict()

    data_filename = values.get("name of data file")
    if not data_filename:
        raise ValueError(
            f"Interfile header {header_path} does not define 'name of data file'"
        )
    data_path = (header_path.parent / data_filename.strip().strip("'\"")).resolve()
    if not data_path.exists():
        raise FileNotFoundError(
            f"Interfile data file referenced by header does not exist: {data_path}"
        )

    dtype = _number_dtype(values)
    shape = _matrix_shape(values)
    expected_elements = int(np.prod(shape))

    offset_raw = values.get("data offset in bytes", values.get("data_offset_in_bytes"))
    try:
        offset_value = float(offset_raw) if offset_raw else 0.0
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"Invalid Interfile data offset: {offset_raw!r}") from exc
    if not np.isfinite(offset_value) or not offset_value.is_integer():
        raise ValueError(
            f"Interfile data offset must be a finite integer, got {offset_raw!r}"
        )
    offset = int(offset_value)
    if offset < 0:
        raise ValueError(f"Negative data offset in Interfile header: {offset}")
    if offset % dtype.itemsize != 0:
        raise ValueError(
            f"Data offset {offset} is not aligned to a {dtype.itemsize}-byte "
            "pixel boundary"
        )
    payload_bytes = data_path.stat().st_size - offset
    if payload_bytes % dtype.itemsize:
        raise ValueError(
            f"Interfile data file {data_path} has a trailing partial pixel "
            f"({payload_bytes % dtype.itemsize} byte(s))"
        )

    flat = np.fromfile(data_path, dtype=dtype, offset=offset)

    # Projection headers often declare only [1] and [2]; recover the
    # projection axis from the count keys or from the payload length.
    if len(shape) == 2:
        leading = _leading_axis_count(values, expected_elements, flat.size)
        if leading is not None:
            shape = (leading, *shape)
            expected_elements = int(np.prod(shape))

    if flat.size != expected_elements:
        raise ValueError(
            f"Data size mismatch for {data_path}: expected {expected_elements} "
            f"elements for shape {shape}, found {flat.size}"
        )

    return InterfileArray(
        array=flat.reshape(shape),
        header_path=header_path,
        data_path=data_path,
        metadata=dict(header.items()),
    )


@dataclass(frozen=True)
class ProjectionGeometry:
    """SPECT acquisition geometry read from a projection header."""

    num_projections: int
    extent_deg: float
    direction: str
    start_angle_deg: float
    radius_mm: Optional[float]
    radii_mm: Optional[tuple[float, ...]]
    num_bins: int
    num_axial: int
    bin_size_mm: float
    axial_size_mm: float
    image_duration_s: Optional[float]

    @property
    def time_per_projection_s(self) -> Optional[float]:
        if self.image_duration_s is None or self.num_projections <= 0:
            return None
        return self.image_duration_s / self.num_projections


_REQUIRED_GEOMETRY_KEYS = (
    "number of projections",
    "extent of rotation",
    "direction of rotation",
    "start angle",
    "matrix size [1]",
    "matrix size [2]",
    "scaling factor (mm/pixel) [1]",
    "scaling factor (mm/pixel) [2]",
)


def read_projection_geometry(header: InterfileHeader) -> ProjectionGeometry:
    """Extract the acquisition geometry from a STIR/SIRF projection header."""
    values = header.as_dict()
    missing = [key for key in _REQUIRED_GEOMETRY_KEYS if key not in values]
    if "radii" not in values and "radius" not in values:
        missing.append("radius or radii")
    if missing:
        raise ValueError(
            "Interfile header is missing projection geometry keys: "
            + ", ".join(missing)
        )

    direction = values["direction of rotation"].strip().upper()
    if direction not in ("CW", "CCW"):
        raise ValueError(
            f"Unsupported direction of rotation {values['direction of rotation']!r}"
        )

    radius_mm: Optional[float] = None
    radii_mm: Optional[tuple[float, ...]] = None
    has_radii = "radii" in values
    has_radius = "radius" in values
    # STIR picks by `orbit` (default circular); fall back if that key is absent.
    orbit = values.get("orbit", "").strip().lower()
    prefer_radii = orbit != "" and orbit != "circular"
    if has_radii and (prefer_radii or not has_radius):
        radii = tuple(float(v) for v in values["radii"].strip("{} ").split(","))
        mean = float(np.mean(radii))
        std = float(np.std(radii))
        is_non_circular = (std > 1e-6) if mean == 0 else (std / abs(mean) > 1e-6)
        if is_non_circular:
            radii_mm = radii
        else:
            radius_mm = mean
    else:
        radius_mm = float(values["radius"])

    duration = values.get(
        "image duration (sec) [1]", values.get("image duration (sec)")
    )
    return ProjectionGeometry(
        num_projections=int(values["number of projections"]),
        extent_deg=float(values["extent of rotation"]),
        direction=direction,
        start_angle_deg=float(values["start angle"]),
        radius_mm=radius_mm,
        radii_mm=radii_mm,
        num_bins=int(values["matrix size [1]"]),
        num_axial=int(values["matrix size [2]"]),
        bin_size_mm=float(values["scaling factor (mm/pixel) [1]"]),
        axial_size_mm=float(values["scaling factor (mm/pixel) [2]"]),
        image_duration_s=float(duration) if duration is not None else None,
    )


def _radii(geometry: ProjectionGeometry) -> tuple[float, ...]:
    if geometry.radii_mm is not None:
        return geometry.radii_mm
    return (geometry.radius_mm,) * geometry.num_projections


def check_geometry_match(
    produced: ProjectionGeometry, template: ProjectionGeometry
) -> list[str]:
    """Return readable differences between two geometries; empty means they match."""
    differences = []
    for name in ("num_projections", "num_bins", "num_axial", "direction"):
        if getattr(produced, name) != getattr(template, name):
            differences.append(
                f"{name}: {getattr(produced, name)} != {getattr(template, name)}"
            )
    if abs(produced.extent_deg - template.extent_deg) > 0.5:
        differences.append(
            f"extent of rotation: {produced.extent_deg} != {template.extent_deg}"
        )
    start_gap = abs(
        (produced.start_angle_deg - template.start_angle_deg + 180.0) % 360.0 - 180.0
    )
    if start_gap > 0.5:
        differences.append(
            f"start angle: {produced.start_angle_deg} != {template.start_angle_deg}"
        )
    for name in ("bin_size_mm", "axial_size_mm"):
        if abs(getattr(produced, name) - getattr(template, name)) > 1e-3:
            differences.append(
                f"{name}: {getattr(produced, name)} != {getattr(template, name)}"
            )
    produced_radii, template_radii = _radii(produced), _radii(template)
    if len(produced_radii) != len(template_radii):
        differences.append(
            f"number of radii: {len(produced_radii)} != {len(template_radii)}"
        )
    elif any(abs(a - b) > 0.5 for a, b in zip(produced_radii, template_radii)):
        differences.append("radii differ by more than 0.5 mm")
    return differences


def write_in_template_geometry(
    array: np.ndarray, template: InterfileHeader, header_path: PathLike
) -> Path:
    """Write array as float32 data described by a copy of the template header.

    The data-file keys change: file name, number format, bytes per pixel,
    byte order and data offset. Every present `image scaling factor [n]`
    key (STIR requires them equal) and `quantification units` is reset to
    1, so the little-endian float payload loads unscaled. The geometry
    keys are copied as-is. Any template data-offset entry (any spelling
    or index) is removed and a single un-indexed `data_offset_in_bytes :=
    0` is inserted; STIR rejects the indexed spellings and only reads
    that one.
    """
    header_path = Path(header_path)
    data_path = header_path.with_suffix(".s")
    if header_path == data_path or header_path.resolve() == data_path.resolve():
        raise ValueError(
            f"header_path ({header_path}) must differ from data_path ({data_path})"
        )
    values = template.as_dict()
    sizes = [int(raw) for key, raw in values.items() if _MATRIX_SIZE_KEY.fullmatch(key)]
    expected = int(np.prod(sizes))
    if len(sizes) == 2:
        expected *= int(values.get("number of projections", 1))
    array = np.asarray(array)
    if array.size != expected:
        raise ValueError(
            f"array holds {array.size} values, expected {expected} for the template"
        )

    array.astype("<f4").tofile(data_path)

    header = template.copy()
    header.set_all("!name of data file", data_path.name)
    header.set_all("!number format", "float")
    header.set_all("!number of bytes per pixel", 4)
    header.set_all("imagedata byte order", "LITTLEENDIAN")
    for key, _ in template.items():
        normalised = normalise_key(key)
        if normalised.startswith("image scaling factor [") or (
            normalised == "quantification units"
        ):
            header.set_all(key, 1)
    for key, _ in template.items():
        if normalise_key(key).startswith("data offset in bytes"):
            header.remove(key)
    header.set("data_offset_in_bytes", 0)
    header.write(header_path)
    return header_path


def read_simind_density_image(
    header_path: PathLike,
) -> tuple[np.ndarray, tuple[float, float, float]]:
    """Read SIMIND's aligned density image (Flag 15: .hct header, .ict data).

    The data file holds density * 1000 as 16-bit unsigned integers.
    Returns (density in g/cm^3 with shape (z, y, x), voxel sizes (z, y, x) mm).
    """
    header_path = Path(header_path)
    values = InterfileHeader.from_file(header_path).as_dict()
    try:
        shape = tuple(int(values[f"matrix size [{axis}]"]) for axis in (3, 2, 1))
        voxel_sizes = tuple(
            float(values[f"scaling factor (mm/pixel) [{axis}]"]) for axis in (3, 2, 1)
        )
    except KeyError as exc:
        raise ValueError(f"{header_path} is missing {exc.args[0]!r}") from exc

    data_path = header_path.with_suffix(".ict")
    raw = np.fromfile(data_path, dtype="<u2")
    expected = int(np.prod(shape))
    if raw.size != expected:
        raise ValueError(
            f"{data_path} holds {raw.size} values, expected {expected} "
            f"for shape {shape}"
        )
    density = raw.reshape(shape).astype(np.float32) / 1000.0
    return density, voxel_sizes


__all__ = [
    "InterfileArray",
    "InterfileEntry",
    "InterfileHeader",
    "ProjectionGeometry",
    "check_geometry_match",
    "load_interfile_array",
    "normalise_key",
    "parse_interfile_line",
    "read_header",
    "read_projection_geometry",
    "read_simind_density_image",
    "write_in_template_geometry",
]
