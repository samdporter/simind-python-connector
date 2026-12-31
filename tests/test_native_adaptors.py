from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import simind_python_connector.connectors.pytomography_adaptor as pytomography_mod
import simind_python_connector.connectors.sirf_adaptor as sirf_mod
import simind_python_connector.connectors.stir_adaptor as stir_mod
from simind_python_connector.configs import get
from simind_python_connector.connectors.python_connector import (
    ProjectionResult,
    RuntimeOperator,
)
from simind_python_connector.connectors.pytomography_adaptor import (
    PyTomographySimindAdaptor,
)
from simind_python_connector.connectors.sirf_adaptor import SirfSimindAdaptor
from simind_python_connector.connectors.stir_adaptor import StirSimindAdaptor
from simind_python_connector.converters.attenuation import get_attenuation_coefficient
from simind_python_connector.core.config import SimulationConfig
from simind_python_connector.core.types import ScoringRoutine, SimulationError
from simind_python_connector.phantoms import (
    AnalyticPhantom,
    Box,
    HorizontalCylinder,
    Insert,
    LibraryPhantom,
    MultipleInserts,
    PointSource,
    VoxelPhantom,
)
from simind_python_connector.utils.interfile import (
    InterfileHeader,
    check_geometry_match,
    read_projection_geometry,
)


pytestmark = pytest.mark.unit


class _SirfLikeImage:
    """Stand-in for sirf.STIR.ImageData; sizes and offset are in (z, y, x)."""

    def __init__(
        self,
        array,
        voxel_sizes=(4.0, 4.0, 4.0),
        origin=(0.0, 0.0, 0.0),
        direction=None,
    ):
        self.array = np.asarray(array)
        self._voxel_sizes = voxel_sizes
        self._origin = origin
        self._direction = np.eye(3) if direction is None else np.asarray(direction)

    def as_array(self):
        return self.array

    def voxel_sizes(self):
        return self._voxel_sizes

    def get_geometrical_info(self):
        return SimpleNamespace(
            get_offset=lambda: self._origin,
            get_direction_matrix=lambda: self._direction,
        )

    def clone(self):
        return _SirfLikeImage(
            self.array.copy(), self._voxel_sizes, self._origin, self._direction
        )

    def fill(self, values):
        self.array = np.asarray(values, dtype=np.float32).reshape(self.array.shape)


class _OneBasedCoordinate:
    """STIR coordinates are 1-based: [1] is z, [2] is y, [3] is x."""

    def __init__(self, z, y, x):
        self._values = {1: z, 2: y, 3: x}

    def __getitem__(self, index):
        return self._values[index]


class _StirLikeImage:
    """Stand-in for stir.FloatVoxelsOnCartesianGrid."""

    def __init__(self, array, spacing=(4.0, 4.0, 4.0), origin=(0.0, 0.0, 0.0)):
        self.array = np.asarray(array)
        self._spacing = _OneBasedCoordinate(*spacing)
        self._origin = _OneBasedCoordinate(*origin)

    def as_array(self):
        return self.array

    def get_grid_spacing(self):
        return self._spacing

    def get_origin(self):
        return self._origin

    def clone(self):
        copy = _StirLikeImage(self.array.copy())
        copy._spacing, copy._origin = self._spacing, self._origin
        return copy

    def fill(self, values):
        self.array = np.fromiter(values, dtype=np.float32).reshape(self.array.shape)


def _patch_stir_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    class _DummyProjData:
        @staticmethod
        def read_from_file(path: str) -> str:
            return f"stir:{path}"

    class _DummyStir:
        ProjData = _DummyProjData

    monkeypatch.setattr(stir_mod, "stir", _DummyStir)


def _patch_sirf_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    class _DummyAcquisitionData:
        def __init__(self, path: str) -> None:
            self.path = path

    class _DummySirf:
        AcquisitionData = _DummyAcquisitionData

    monkeypatch.setattr(sirf_mod, "sirf", _DummySirf)


def _patch_pytomography_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(pytomography_mod, "torch", SimpleNamespace(Tensor=object))


_CASES = [
    (StirSimindAdaptor, _patch_stir_backend, _StirLikeImage),
    (SirfSimindAdaptor, _patch_sirf_backend, _SirfLikeImage),
]


def _use_packaged_material_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep offline ground-truth tests independent of Docker SIMIND placeholders."""
    for variable in ("SMC_DIR", "SIMIND_SMC_DIR", "SIMIND_DATA_DIR", "SIMIND_ROOT"):
        monkeypatch.delenv(variable, raising=False)


def _make_adaptor(cls, tmp_path: Path, **kwargs):
    return cls(
        config_source=get("AnyScan.yaml"),
        output_dir=str(tmp_path),
        output_prefix="case01",
        **kwargs,
    )


@pytest.mark.parametrize("cls, patch, image_cls", _CASES)
def test_adaptor_requires_backend(cls, patch, image_cls, tmp_path, monkeypatch):
    module = stir_mod if cls is StirSimindAdaptor else sirf_mod
    monkeypatch.setattr(module, "stir" if cls is StirSimindAdaptor else "sirf", None)
    with pytest.raises(ImportError, match="requires the"):
        _make_adaptor(cls, tmp_path)


@pytest.mark.parametrize("cls, patch, image_cls", _CASES)
def test_adaptor_run_validates_required_inputs(
    cls, patch, image_cls, tmp_path, monkeypatch
):
    patch(monkeypatch)
    adaptor = _make_adaptor(cls, tmp_path)

    with pytest.raises(ValueError, match="Both source and mu_map"):
        adaptor.run()

    adaptor.set_source(image_cls(np.zeros((2, 3, 4), dtype=np.float32)))
    with pytest.raises(ValueError, match="Both source and mu_map"):
        adaptor.run()


@pytest.mark.parametrize("cls, patch, image_cls", _CASES)
def test_adaptor_run_validates_shape_match(
    cls, patch, image_cls, tmp_path, monkeypatch
):
    patch(monkeypatch)
    adaptor = _make_adaptor(cls, tmp_path)
    adaptor.set_source(image_cls(np.zeros((2, 3, 4), dtype=np.float32)))
    adaptor.set_mu_map(image_cls(np.zeros((2, 3, 5), dtype=np.float32)))

    with pytest.raises(ValueError, match="matching shapes"):
        adaptor.run()


@pytest.mark.parametrize("cls, patch, image_cls", _CASES)
def test_adaptor_run_forwards_expected_connector_inputs(
    cls, patch, image_cls, tmp_path, monkeypatch
):
    patch(monkeypatch)
    adaptor = _make_adaptor(cls, tmp_path, scoring_routine=ScoringRoutine.PENETRATE)
    source_arr = np.arange(2 * 3 * 4, dtype=np.float64).reshape(2, 3, 4)
    adaptor.set_source(image_cls(source_arr, (4.0, 4.0, 4.0)))
    adaptor.set_mu_map(image_cls(np.ones_like(source_arr) * 0.15, (4.0, 4.0, 4.0)))

    captured: dict[str, object] = {}

    def fake_configure_voxel_phantom(
        source, mu_map, voxel_size_mm, scoring_routine, mu_map_type, mu_map_energy_kev
    ):
        captured.update(
            source=source,
            mu_map=mu_map,
            voxel_size_mm=voxel_size_mm,
            scoring_routine=scoring_routine,
            mu_map_type=mu_map_type,
            mu_map_energy_kev=mu_map_energy_kev,
        )

    def fake_run(runtime_operator=None, timeout=None):
        captured["runtime_operator"] = runtime_operator
        return {"tot_w1": SimpleNamespace(header_path=tmp_path / "case01_tot_w1.hs")}

    monkeypatch.setattr(
        adaptor.python_connector,
        "configure_voxel_phantom",
        fake_configure_voxel_phantom,
    )
    monkeypatch.setattr(adaptor.python_connector, "run", fake_run)

    runtime_operator = RuntimeOperator(switches={"RR": 12345})
    outputs = adaptor.run(runtime_operator=runtime_operator)

    header = str(tmp_path / "case01_tot_w1.hs")
    if cls is StirSimindAdaptor:
        assert outputs["tot_w1"] == f"stir:{header}"
    else:
        assert outputs["tot_w1"].path == header
    assert np.asarray(captured["source"]).dtype == np.float32
    assert np.asarray(captured["mu_map"]).dtype == np.float32
    assert np.asarray(captured["source"]).shape == (2, 3, 4)
    assert captured["voxel_size_mm"] == pytest.approx((4.0, 4.0, 4.0))
    assert captured["scoring_routine"] == ScoringRoutine.PENETRATE
    assert captured["mu_map_type"] == "attenuation"
    assert captured["mu_map_energy_kev"] is None
    assert captured["runtime_operator"] is runtime_operator


def test_stir_voxel_sizes_use_one_based_grid_spacing(tmp_path, monkeypatch):
    _patch_stir_backend(monkeypatch)
    adaptor = _make_adaptor(StirSimindAdaptor, tmp_path)
    image = _StirLikeImage(np.zeros((1, 1, 1)), spacing=(2.0, 3.0, 4.0))
    assert adaptor._voxel_sizes_mm(image) == (2.0, 3.0, 4.0)


def test_sirf_voxel_sizes_use_voxel_sizes(tmp_path, monkeypatch):
    _patch_sirf_backend(monkeypatch)
    adaptor = _make_adaptor(SirfSimindAdaptor, tmp_path)
    image = _SirfLikeImage(np.zeros((1, 1, 1)), voxel_sizes=(2.0, 3.0, 4.0))
    assert adaptor._voxel_sizes_mm(image) == (2.0, 3.0, 4.0)


@pytest.mark.parametrize("cls, patch, image_cls", _CASES)
def test_adaptor_missing_component_errors_list_available_keys(
    cls, patch, image_cls, tmp_path, monkeypatch
):
    patch(monkeypatch)
    adaptor = _make_adaptor(cls, tmp_path)
    adaptor._outputs = {"tot_w1": "projection"}  # type: ignore[assignment]

    with pytest.raises(KeyError, match="Available: tot_w1"):
        adaptor.get_scatter_output()
    with pytest.raises(KeyError, match="Available: tot_w1"):
        adaptor.get_penetrate_output("all_interactions")


@pytest.mark.parametrize("cls, patch, image_cls", _CASES)
def test_adaptor_clears_cached_outputs_on_failed_rerun(
    cls, patch, image_cls, tmp_path, monkeypatch
):
    patch(monkeypatch)
    adaptor = _make_adaptor(cls, tmp_path)
    source = image_cls(np.zeros((2, 3, 4), dtype=np.float32))
    adaptor.set_source(source)
    adaptor.set_mu_map(image_cls(np.zeros((2, 3, 4), dtype=np.float32)))
    adaptor._outputs = {"stale": object()}  # type: ignore[assignment]

    def failing_run(runtime_operator=None, timeout=None):
        raise RuntimeError("simulated failure")

    adaptor.python_connector.run = failing_run  # type: ignore[method-assign]

    with pytest.raises(RuntimeError, match="simulated failure"):
        adaptor.run()

    assert adaptor._outputs is None
    with pytest.raises(RuntimeError, match="Run the adaptor first"):
        adaptor.get_outputs()


@pytest.mark.parametrize("cls, patch, image_cls", _CASES)
def test_adaptor_passes_rotate_views_on(cls, patch, image_cls, tmp_path, monkeypatch):
    patch(monkeypatch)
    adaptor = _make_adaptor(
        cls, tmp_path, mu_map_type="density", mu_map_energy_kev=None
    )
    adaptor.set_source(image_cls(np.ones((2, 4, 4)), (4.0, 4.0, 4.0)))
    adaptor.set_mu_map(image_cls(np.ones((2, 4, 4)), (4.0, 4.0, 4.0)))
    seen = []
    adaptor.python_connector.run = lambda **kwargs: seen.append(kwargs) or {}

    adaptor.run()
    adaptor.run(rotate_views=True)

    assert "rotate_views" not in seen[0]
    assert seen[1]["rotate_views"] is True


@pytest.mark.parametrize("cls, patch, image_cls", _CASES)
def test_adaptor_rejects_invalid_photon_multiplier(
    cls, patch, image_cls, tmp_path, monkeypatch
):
    patch(monkeypatch)
    with pytest.raises(ValueError, match="integer >= 1"):
        _make_adaptor(cls, tmp_path, photon_multiplier=0)


@pytest.mark.parametrize("cls, patch, image_cls", _CASES)
def test_adaptor_passes_anisotropic_voxel_sizes(
    cls, patch, image_cls, tmp_path, monkeypatch
):
    patch(monkeypatch)
    adaptor = _make_adaptor(
        cls, tmp_path, mu_map_type="density", mu_map_energy_kev=None
    )
    adaptor.set_source(image_cls(np.ones((2, 3, 4)), (8.0, 4.0, 4.0)))
    adaptor.set_mu_map(image_cls(np.ones((2, 3, 4)), (8.0, 4.0, 4.0)))
    captured = {}
    monkeypatch.setattr(
        adaptor.python_connector,
        "configure_voxel_phantom",
        lambda **kwargs: captured.update(kwargs),
    )
    monkeypatch.setattr(
        adaptor.python_connector, "run", lambda runtime_operator=None, timeout=None: {}
    )
    adaptor.run()
    assert captured["voxel_size_mm"] == (8.0, 4.0, 4.0)
    assert captured["mu_map_type"] == "density"


@pytest.mark.parametrize("cls, patch, image_cls", _CASES)
def test_adaptor_rejects_mu_map_with_different_origin(
    cls, patch, image_cls, tmp_path, monkeypatch
):
    patch(monkeypatch)
    adaptor = _make_adaptor(cls, tmp_path)
    adaptor.set_source(image_cls(np.zeros((2, 3, 4))))
    adaptor.set_mu_map(image_cls(np.zeros((2, 3, 4)), origin=(0.0, 0.0, 2.0)))
    with pytest.raises(ValueError, match="origins differ"):
        adaptor.run()


@pytest.mark.parametrize("cls, patch, image_cls", _CASES)
@pytest.mark.parametrize("gap, matches", [(0.0009, True), (0.0011, False)])
def test_adaptor_origin_tolerance_is_one_micron(
    cls, patch, image_cls, tmp_path, monkeypatch, gap, matches
):
    patch(monkeypatch)
    adaptor = _make_adaptor(cls, tmp_path)
    adaptor.set_source(image_cls(np.zeros((2, 3, 4))))
    adaptor.set_mu_map(image_cls(np.zeros((2, 3, 4)), origin=(0.0, 0.0, gap)))
    monkeypatch.setattr(
        adaptor.python_connector, "configure_voxel_phantom", lambda **kwargs: None
    )
    monkeypatch.setattr(
        adaptor.python_connector, "run", lambda runtime_operator=None, timeout=None: {}
    )
    if matches:
        adaptor.run()
    else:
        with pytest.raises(ValueError, match="origins differ"):
            adaptor.run()


@pytest.mark.parametrize("cls, patch, image_cls", _CASES)
def test_adaptor_rejects_mu_map_with_different_spacing(
    cls, patch, image_cls, tmp_path, monkeypatch
):
    patch(monkeypatch)
    adaptor = _make_adaptor(cls, tmp_path)
    adaptor.set_source(image_cls(np.zeros((2, 3, 4)), (4.0, 4.0, 4.0)))
    adaptor.set_mu_map(image_cls(np.zeros((2, 3, 4)), (3.0, 3.0, 3.0)))
    with pytest.raises(ValueError, match="voxel sizes differ"):
        adaptor.run()


@pytest.mark.parametrize("bad_size", [0.0, float("nan"), float("inf")])
@pytest.mark.parametrize("cls, patch, image_cls", _CASES)
def test_adaptor_rejects_nonpositive_or_nonfinite_voxel_sizes(
    cls, patch, image_cls, tmp_path, monkeypatch, bad_size
):
    patch(monkeypatch)
    adaptor = _make_adaptor(cls, tmp_path)
    adaptor.set_source(image_cls(np.zeros((2, 3, 4)), (bad_size, 4.0, 4.0)))
    adaptor.set_mu_map(image_cls(np.zeros((2, 3, 4)), (4.0, 4.0, 4.0)))
    with pytest.raises(ValueError, match="finite positive"):
        adaptor.run()


def test_sirf_adaptor_rejects_different_direction_matrices(tmp_path, monkeypatch):
    _patch_sirf_backend(monkeypatch)
    adaptor = _make_adaptor(SirfSimindAdaptor, tmp_path)
    adaptor.set_source(_SirfLikeImage(np.zeros((2, 3, 4))))
    adaptor.set_mu_map(
        _SirfLikeImage(np.zeros((2, 3, 4)), direction=np.diag([1.0, -1.0, -1.0]))
    )
    with pytest.raises(ValueError, match="direction matrices differ"):
        adaptor.run()


@pytest.mark.parametrize("cls, patch, image_cls", _CASES)
def test_adaptor_set_activity_delegates(cls, patch, image_cls, tmp_path, monkeypatch):
    patch(monkeypatch)
    adaptor = _make_adaptor(cls, tmp_path)
    adaptor.set_activity(100.0, 15.0)
    assert adaptor.get_config().get_value(25) == pytest.approx(1500.0)


_GEOMETRY_HEADER = """!INTERFILE :=
  !name of data file := {data}
  !number format := float
  !number of bytes per pixel := 4
  imagedata byte order := LITTLEENDIAN
  !number of projections := 3
  !extent of rotation := 360
  !direction of rotation := {direction}
  start angle := 180
  Radius := 250
  !matrix size [1] := 4
  scaling factor (mm/pixel) [1] := 4.42
  !matrix size [2] := 2
  scaling factor (mm/pixel) [2] := 4.42
  !END OF INTERFILE :=
"""


def _write_header(path, direction="CW"):
    data = path.with_suffix(".s")
    np.zeros((3, 2, 4), dtype=np.float32).tofile(data)
    path.write_text(_GEOMETRY_HEADER.format(data=data.name, direction=direction))
    return path


_NON_CIRCULAR_GEOMETRY_HEADER = """!INTERFILE :=
  !name of data file := {data}
  !number format := float
  !number of bytes per pixel := 4
  imagedata byte order := LITTLEENDIAN
  !number of projections := 3
  !extent of rotation := 360
  !direction of rotation := CW
  start angle := 180
  orbit := non-circular
  Radii := {{250, 260, 270}}
  !matrix size [1] := 4
  scaling factor (mm/pixel) [1] := 4.42
  !matrix size [2] := 2
  scaling factor (mm/pixel) [2] := 4.42
  !END OF INTERFILE :=
"""


def _write_non_circular_header(path):
    data = path.with_suffix(".s")
    np.zeros((3, 2, 4), dtype=np.float32).tofile(data)
    path.write_text(_NON_CIRCULAR_GEOMETRY_HEADER.format(data=data.name))
    return path


def _fake_simind_run(adaptor, tmp_path, monkeypatch, direction="CW"):
    simind_header = _write_header(tmp_path / "case01_tot_w1.hs", direction)
    projection = np.arange(24, dtype=np.float32).reshape(3, 2, 4)

    def fake_run(runtime_operator=None, timeout=None):
        return {
            "tot_w1": ProjectionResult(
                projection=projection,
                header_path=simind_header,
                data_path=simind_header.with_suffix(".s"),
                metadata={},
            )
        }

    monkeypatch.setattr(adaptor.python_connector, "run", fake_run)
    monkeypatch.setattr(
        adaptor.python_connector, "configure_voxel_phantom", lambda **kwargs: None
    )
    return projection


def _record_projection_settings(adaptor, image_cls, tmp_path, monkeypatch):
    """Fake the SIMIND run and record the Index 28/76/77 it would be given."""
    simind_header = _write_header(tmp_path / "case01_tot_w1.hs")
    recorded = []

    def fake_run(runtime_operator=None, timeout=None):
        config = adaptor.python_connector.get_config()
        recorded.append(tuple(config.get_value(index) for index in (28, 76, 77)))
        return {
            "tot_w1": ProjectionResult(
                projection=np.zeros((3, 2, 4), dtype=np.float32),
                header_path=simind_header,
                data_path=simind_header.with_suffix(".s"),
                metadata={},
            )
        }

    monkeypatch.setattr(adaptor.python_connector, "run", fake_run)
    adaptor.set_source(image_cls(np.ones((6, 10, 10), dtype=np.float32)))
    adaptor.set_mu_map(image_cls(np.zeros((6, 10, 10), dtype=np.float32)))
    return recorded


def _output_path(cls, output):
    return output.removeprefix("stir:") if cls is StirSimindAdaptor else output.path


@pytest.mark.parametrize("cls, patch, image_cls", _CASES)
def test_adaptor_without_template_uses_the_config_projection_size(
    cls, patch, image_cls, tmp_path, monkeypatch
):
    patch(monkeypatch)
    adaptor = _make_adaptor(cls, tmp_path)
    recorded = _record_projection_settings(adaptor, image_cls, tmp_path, monkeypatch)
    preset = SimulationConfig(get("AnyScan.yaml"))

    outputs = adaptor.run()

    assert recorded == [tuple(preset.get_value(index) for index in (28, 76, 77))]
    assert recorded[0] != (1.0, 10, 6)  # never the phantom's size
    assert _output_path(cls, outputs["tot_w1"]) == str(tmp_path / "case01_tot_w1.hs")


@pytest.mark.parametrize("cls, patch, image_cls", _CASES)
def test_adaptor_with_template_uses_the_template_projection_size(
    cls, patch, image_cls, tmp_path, monkeypatch
):
    patch(monkeypatch)
    adaptor = _make_adaptor(cls, tmp_path)
    adaptor.set_template(_write_header(tmp_path / "template.hs"))
    recorded = _record_projection_settings(adaptor, image_cls, tmp_path, monkeypatch)

    outputs = adaptor.run()

    assert recorded == [(pytest.approx(0.442), 4, 2)]
    assert _output_path(cls, outputs["tot_w1"]) == str(
        tmp_path / "case01_tot_w1_tmpl.hs"
    )


@pytest.mark.parametrize("cls, patch, image_cls", _CASES)
def test_adaptor_projection_size_set_after_the_template_wins(
    cls, patch, image_cls, tmp_path, monkeypatch, caplog
):
    patch(monkeypatch)
    adaptor = _make_adaptor(cls, tmp_path)
    adaptor.set_template(_write_header(tmp_path / "template.hs"))
    adaptor.add_config_value(28, 0.3)
    adaptor.add_config_value(76, 8)
    adaptor.add_config_value(77, 6)
    recorded = _record_projection_settings(adaptor, image_cls, tmp_path, monkeypatch)

    with caplog.at_level("WARNING"):
        outputs = adaptor.run()
        adaptor.run()

    assert recorded == [(pytest.approx(0.3), 8, 6)] * 2
    assert _output_path(cls, outputs["tot_w1"]) == str(tmp_path / "case01_tot_w1.hs")
    assert "changed after set_template" in caplog.text


@pytest.mark.parametrize("cls, patch, image_cls", _CASES)
def test_adaptor_index_12_edit_keeps_a_non_circular_orbit(
    cls, patch, image_cls, tmp_path, monkeypatch, caplog
):
    patch(monkeypatch)
    adaptor = _make_adaptor(cls, tmp_path)
    adaptor.set_template(_write_non_circular_header(tmp_path / "template.hs"))
    adaptor.set_source(image_cls(np.ones((2, 3, 4), dtype=np.float32)))
    adaptor.set_mu_map(image_cls(np.zeros((2, 3, 4), dtype=np.float32)))
    adaptor.add_config_value(12, 15.0)
    monkeypatch.setattr(
        adaptor.python_connector, "configure_voxel_phantom", lambda **kwargs: None
    )

    orbit = tmp_path / "case01_acquisition.cor"
    captured = []

    def fake_run_simulation(
        output_prefix, orbit_file=None, runtime_switches=None, cwd=None, **kwargs
    ):
        captured.append(orbit_file)
        raw_header = _write_header(Path(cwd) / f"{output_prefix}_tot_w1.hs")
        np.full((3, 2, 4), 1.0, dtype=np.float32).tofile(raw_header.with_suffix(".s"))

    monkeypatch.setattr(
        adaptor.python_connector.executor, "run_simulation", fake_run_simulation
    )

    with caplog.at_level("WARNING"):
        outputs = adaptor.run()

    assert adaptor.get_config().get_value(12) == pytest.approx(15.0)
    assert captured == [orbit]
    lines = orbit.read_text().splitlines()
    assert lines[0] == "      25.000     2" and lines[-1] == "      27.000     2"
    assert len(lines) == 3
    assert "changed after set_template" in caplog.text
    assert _output_path(cls, outputs["tot_w1"]) == str(tmp_path / "case01_tot_w1.hs")
    assert not (tmp_path / "case01_tot_w1_tmpl.hs").exists()


@pytest.mark.parametrize("cls, patch, image_cls", _CASES)
def test_adaptor_circular_template_after_a_non_circular_one_resumes_validation(
    cls, patch, image_cls, tmp_path, monkeypatch
):
    patch(monkeypatch)
    adaptor = _make_adaptor(cls, tmp_path)
    adaptor.set_template(_write_non_circular_header(tmp_path / "noncircular.hs"))
    adaptor.add_config_value(12, 15.0)

    adaptor.set_template(_write_header(tmp_path / "circular.hs"))

    assert adaptor.python_connector._acquisition_radii_cm is None
    assert adaptor.get_config().get_value(12) == pytest.approx(25.0)
    adaptor.set_source(image_cls(np.ones((2, 3, 4), dtype=np.float32)))
    adaptor.set_mu_map(image_cls(np.zeros((2, 3, 4), dtype=np.float32)))
    _fake_simind_run(adaptor, tmp_path, monkeypatch)

    outputs = adaptor.run()

    assert _output_path(cls, outputs["tot_w1"]) == str(
        tmp_path / "case01_tot_w1_tmpl.hs"
    )


@pytest.mark.parametrize("cls, patch, image_cls", _CASES)
def test_adaptor_with_template_returns_outputs_in_template_geometry(
    cls, patch, image_cls, tmp_path, monkeypatch
):
    patch(monkeypatch)
    adaptor = _make_adaptor(cls, tmp_path)
    template = _write_header(tmp_path / "template.hs")
    adaptor.set_template(template)
    adaptor.set_source(image_cls(np.ones((2, 3, 4), dtype=np.float32)))
    adaptor.set_mu_map(image_cls(np.zeros((2, 3, 4), dtype=np.float32)))
    projection = _fake_simind_run(adaptor, tmp_path, monkeypatch)

    outputs = adaptor.run()

    assert adaptor.python_connector.get_config().get_value(29) == 3
    tmpl = tmp_path / "case01_tot_w1_tmpl.hs"
    if cls is StirSimindAdaptor:
        assert outputs["tot_w1"] == f"stir:{tmpl}"
    else:
        assert outputs["tot_w1"].path == str(tmpl)
    expected_storage = projection.astype("<f4")
    written = np.fromfile(tmpl.with_suffix(".s"), dtype="<f4")
    assert np.array_equal(written, expected_storage.ravel())


@pytest.mark.parametrize("cls, patch, image_cls", _CASES)
def test_adaptor_with_template_extent_within_tolerance_above_360(
    cls, patch, image_cls, tmp_path, monkeypatch
):
    patch(monkeypatch)
    adaptor = _make_adaptor(cls, tmp_path)
    template = _write_header(tmp_path / "template.hs")
    header = InterfileHeader.from_file(template)
    header.set("!extent of rotation", 360.001)
    header.write(template)
    adaptor.set_template(template)
    adaptor.set_source(image_cls(np.ones((2, 3, 4), dtype=np.float32)))
    adaptor.set_mu_map(image_cls(np.zeros((2, 3, 4), dtype=np.float32)))
    projection = _fake_simind_run(adaptor, tmp_path, monkeypatch)

    outputs = adaptor.run()

    # configure_acquisition must not rewrite the template geometry
    assert adaptor._template_geometry.extent_deg == pytest.approx(360.001)
    assert (
        check_geometry_match(
            read_projection_geometry(
                InterfileHeader.from_file(tmp_path / "case01_tot_w1.hs")
            ),
            adaptor._template_geometry,
        )
        == []
    )
    sign = 1.0 if adaptor._template_geometry.direction == "CW" else -1.0
    assert adaptor.python_connector.get_config().get_value(30) == pytest.approx(
        sign * 360.0
    )
    tmpl = tmp_path / "case01_tot_w1_tmpl.hs"
    if cls is StirSimindAdaptor:
        assert outputs["tot_w1"] == f"stir:{tmpl}"
    else:
        assert outputs["tot_w1"].path == str(tmpl)
    expected_storage = projection.astype("<f4")
    written = np.fromfile(tmpl.with_suffix(".s"), dtype="<f4")
    assert np.array_equal(written, expected_storage.ravel())


@pytest.mark.parametrize("cls, patch, image_cls", _CASES)
def test_adaptor_set_template_failure_keeps_the_previous_template(
    cls, patch, image_cls, tmp_path, monkeypatch
):
    patch(monkeypatch)
    adaptor = _make_adaptor(cls, tmp_path)
    adaptor.set_template(_write_header(tmp_path / "good.hs"))
    previous_header = adaptor._template_header
    previous_geometry = adaptor._template_geometry

    broken = tmp_path / "broken.hs"
    broken.write_text("!INTERFILE :=\n!END OF INTERFILE :=\n")

    with pytest.raises(ValueError, match="missing projection geometry keys"):
        adaptor.set_template(broken)

    assert adaptor._template_header is previous_header
    assert adaptor._template_geometry is previous_geometry
    assert adaptor._template_geometry == read_projection_geometry(previous_header)


@pytest.mark.parametrize("cls, patch, image_cls", _CASES)
def test_adaptor_with_template_rejects_mismatched_geometry(
    cls, patch, image_cls, tmp_path, monkeypatch
):
    patch(monkeypatch)
    adaptor = _make_adaptor(cls, tmp_path)
    adaptor.set_template(_write_header(tmp_path / "template.hs", direction="CW"))
    adaptor.set_source(image_cls(np.ones((2, 3, 4), dtype=np.float32)))
    adaptor.set_mu_map(image_cls(np.zeros((2, 3, 4), dtype=np.float32)))
    _fake_simind_run(adaptor, tmp_path, monkeypatch, direction="CCW")

    with pytest.raises(SimulationError, match="direction"):
        adaptor.run()


@pytest.mark.parametrize("cls, patch, image_cls", _CASES)
def test_adaptor_with_template_survives_a_second_run(
    cls, patch, image_cls, tmp_path, monkeypatch
):
    patch(monkeypatch)
    adaptor = _make_adaptor(cls, tmp_path)
    adaptor.set_template(_write_header(tmp_path / "template.hs"))
    adaptor.set_source(image_cls(np.ones((2, 3, 4), dtype=np.float32)))
    adaptor.set_mu_map(image_cls(np.zeros((2, 3, 4), dtype=np.float32)))
    tmpl = tmp_path / "case01_tot_w1_tmpl.hs"
    values = iter([1.0, 7.0])

    # Only the executor is mocked; the connector runs for real, so
    # _clear_previous_outputs deletes the first run's files. Every call must
    # therefore write the raw header and its data again.
    def fake_run_simulation(
        output_prefix, orbit_file=None, runtime_switches=None, cwd=None, **kwargs
    ):
        assert not list(Path(cwd).glob(f"{output_prefix}_*_tmpl.hs"))
        raw_header = _write_header(Path(cwd) / f"{output_prefix}_tot_w1.hs")
        level = next(values)
        np.full((3, 2, 4), level, dtype=np.float32).tofile(raw_header.with_suffix(".s"))

    monkeypatch.setattr(
        adaptor.python_connector.executor, "run_simulation", fake_run_simulation
    )

    adaptor.run()

    assert np.all(np.fromfile(tmpl.with_suffix(".s"), dtype="<f4") == 1.0)

    adaptor.run()

    raw = adaptor.python_connector.get_outputs()
    assert all(not key.endswith("_tmpl") for key in raw)
    assert np.all(np.fromfile(tmpl.with_suffix(".s"), dtype="<f4") == 7.0)


@pytest.mark.parametrize("cls, patch, image_cls", _CASES)
def test_adaptor_with_template_reports_every_mismatch(
    cls, patch, image_cls, tmp_path, monkeypatch
):
    patch(monkeypatch)
    adaptor = _make_adaptor(cls, tmp_path)
    adaptor.set_template(_write_header(tmp_path / "template.hs", direction="CW"))
    adaptor.set_source(image_cls(np.ones((2, 3, 4), dtype=np.float32)))
    adaptor.set_mu_map(image_cls(np.zeros((2, 3, 4), dtype=np.float32)))
    monkeypatch.setattr(
        adaptor.python_connector, "configure_voxel_phantom", lambda **kwargs: None
    )
    projection = np.arange(24, dtype=np.float32).reshape(3, 2, 4)
    raw_header = _write_header(tmp_path / "case01_tot_w1.hs", direction="CCW")
    header = InterfileHeader.from_file(raw_header)
    header.set("!number of projections", 5)
    header.set("!matrix size [1]", 8)
    header.set("Radius", 260)
    header.write(raw_header)
    monkeypatch.setattr(
        adaptor.python_connector,
        "run",
        lambda runtime_operator=None, timeout=None: {
            "tot_w1": ProjectionResult(
                projection=projection,
                header_path=raw_header,
                data_path=raw_header.with_suffix(".s"),
                metadata={},
            )
        },
    )

    with pytest.raises(SimulationError) as excinfo:
        adaptor.run()

    for word in ("direction", "num_projections", "num_bins", "radii"):
        assert word in str(excinfo.value)
    with pytest.raises(RuntimeError, match="Run the adaptor first"):
        adaptor.get_outputs()


_MU_WATER = float(get_attenuation_coefficient("water", 150.0))  # AnyScan.yaml: Index 1


@pytest.mark.parametrize("cls, patch, image_cls", _CASES)
def test_set_phantom_runs_configure_phantom(
    cls, patch, image_cls, tmp_path, monkeypatch
):
    patch(monkeypatch)
    adaptor = _make_adaptor(cls, tmp_path)
    phantom = AnalyticPhantom(PointSource(), Box((5.0, 5.0, 5.0)))
    adaptor.set_phantom(phantom, time_per_projection_s=5.0)
    captured = []
    monkeypatch.setattr(
        adaptor.python_connector,
        "configure_phantom",
        lambda p, time_per_projection_s, scoring_routine: captured.append(
            (p, time_per_projection_s, scoring_routine)
        ),
    )
    monkeypatch.setattr(
        adaptor.python_connector,
        "configure_voxel_phantom",
        lambda **kwargs: pytest.fail("configure_voxel_phantom must not be called"),
    )
    monkeypatch.setattr(
        adaptor.python_connector, "run", lambda runtime_operator=None, timeout=None: {}
    )

    adaptor.run()

    assert captured == [(phantom, 5.0, None)]


@pytest.mark.parametrize("cls, patch, image_cls", _CASES)
def test_adaptor_propagates_the_voxel_scoring_routine(
    cls, patch, image_cls, tmp_path, monkeypatch
):
    patch(monkeypatch)
    adaptor = _make_adaptor(cls, tmp_path, scoring_routine=ScoringRoutine.PENETRATE)
    activity = np.ones((2, 3, 4), dtype=np.float32)
    density = np.full((2, 3, 4), 1.5, dtype=np.float32)
    adaptor.set_phantom(VoxelPhantom(activity, density, (4.0, 4.0, 4.0)))

    header = _write_header(tmp_path / "case01_tot_w1.hs")
    projection = np.arange(24, dtype=np.float32).reshape(3, 2, 4)
    observed: dict[str, object] = {}

    # Only the run is stubbed; configure_phantom/configure_voxel_phantom run
    # for real, so Index 84 and the maps are written by the connector itself.
    def fake_run(runtime_operator=None, timeout=None):
        observed["index_84"] = adaptor.get_config().get_value(84)
        return {
            "tot_w1": ProjectionResult(
                projection=projection,
                header_path=header,
                data_path=header.with_suffix(".s"),
                metadata={},
            )
        }

    monkeypatch.setattr(adaptor.python_connector, "run", fake_run)

    outputs = adaptor.run()

    raw_header = str(header)
    if cls is StirSimindAdaptor:
        assert outputs["tot_w1"] == f"stir:{raw_header}"
    else:
        assert outputs["tot_w1"].path == raw_header
    assert observed["index_84"] == ScoringRoutine.PENETRATE.value
    assert adaptor.get_scoring_routine() == ScoringRoutine.PENETRATE
    assert adaptor.get_config().get_value(25) == pytest.approx(activity.sum())

    source_u16 = np.fromfile(tmp_path / "case01_src.smi", dtype=np.uint16)
    density_u16 = np.fromfile(tmp_path / "case01_dns.dmi", dtype=np.uint16)
    assert source_u16.size == activity.size and source_u16.max() > 0
    assert density_u16.size == density.size and np.all(density_u16 == 1500)


@pytest.mark.parametrize("cls, patch, image_cls", _CASES)
def test_phantom_and_source_together_are_rejected(
    cls, patch, image_cls, tmp_path, monkeypatch
):
    patch(monkeypatch)
    adaptor = _make_adaptor(cls, tmp_path)
    adaptor.set_phantom(LibraryPhantom.ZUBAL_TORSO)
    adaptor.set_source(image_cls(np.zeros((2, 3, 4))))
    with pytest.raises(ValueError, match="either a phantom"):
        adaptor.run()


@pytest.mark.parametrize("cls, patch, image_cls", _CASES)
def test_ground_truth_of_a_voxel_phantom(cls, patch, image_cls, tmp_path, monkeypatch):
    _use_packaged_material_fallback(monkeypatch)
    patch(monkeypatch)
    adaptor = _make_adaptor(cls, tmp_path)
    activity = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
    density = np.full((2, 3, 4), 1.5, dtype=np.float32)
    adaptor.set_phantom(VoxelPhantom(activity, density, (4.0, 4.0, 4.0)))

    truth_activity, truth_mu = adaptor.get_ground_truth(image_cls(np.zeros((2, 3, 4))))

    np.testing.assert_array_equal(truth_activity.as_array(), activity)
    mu_per_density = float(get_attenuation_coefficient("bone", 150.0)) / 1.85
    np.testing.assert_allclose(truth_mu.as_array(), 1.5 * mu_per_density, rtol=1e-6)
    with pytest.raises(ValueError, match="grid"):
        adaptor.get_ground_truth(image_cls(np.zeros((2, 3, 5))))
    with pytest.raises(ValueError, match="grid"):
        adaptor.get_ground_truth(image_cls(np.zeros((2, 3, 4)), (2.0, 4.0, 4.0)))


@pytest.mark.parametrize("cls, patch, image_cls", _CASES)
def test_ground_truth_energy_kev_override(cls, patch, image_cls, tmp_path, monkeypatch):
    _use_packaged_material_fallback(monkeypatch)
    patch(monkeypatch)
    adaptor = _make_adaptor(cls, tmp_path)
    adaptor.add_config_value(1, -1.0)
    activity = np.ones((2, 3, 4), dtype=np.float32)
    density = np.full((2, 3, 4), 1.5, dtype=np.float32)
    adaptor.set_phantom(VoxelPhantom(activity, density, (4.0, 4.0, 4.0)))
    template = image_cls(np.zeros((2, 3, 4)))

    _, truth_mu = adaptor.get_ground_truth(template, energy_kev=208.0)
    expected = 1.5 * float(get_attenuation_coefficient("bone", 208.0)) / 1.85
    np.testing.assert_allclose(truth_mu.as_array(), expected, rtol=1e-6)
    with pytest.raises(ValueError, match="energy_kev"):
        adaptor.get_ground_truth(template, energy_kev=0.0)


@pytest.mark.parametrize("cls, patch, image_cls", _CASES)
def test_ground_truth_warns_when_index_one_is_an_isotope_placeholder(
    cls, patch, image_cls, tmp_path, monkeypatch, caplog
):
    _use_packaged_material_fallback(monkeypatch)
    patch(monkeypatch)
    adaptor = _make_adaptor(cls, tmp_path)
    adaptor.add_config_value(1, -1.0)
    activity = np.ones((2, 3, 4), dtype=np.float32)
    density = np.full((2, 3, 4), 1.5, dtype=np.float32)
    adaptor.set_phantom(VoxelPhantom(activity, density, (4.0, 4.0, 4.0)))
    template = image_cls(np.zeros((2, 3, 4)))

    with caplog.at_level("WARNING"):
        adaptor.get_ground_truth(template)

    assert "abs(Index 1) = 1 keV" in caplog.text
    assert "Pass energy_kev" in caplog.text

    caplog.clear()
    with caplog.at_level("WARNING"):
        adaptor.get_ground_truth(template, energy_kev=140.0)
    assert "get_ground_truth is using" not in caplog.text


@pytest.mark.parametrize("cls, patch, image_cls", _CASES)
def test_ground_truth_of_an_analytic_phantom(
    cls, patch, image_cls, tmp_path, monkeypatch
):
    _use_packaged_material_fallback(monkeypatch)
    patch(monkeypatch)
    adaptor = _make_adaptor(cls, tmp_path)
    adaptor.set_phantom(AnalyticPhantom(Box((0.4, 0.4, 0.4)), Box((0.8, 0.8, 0.8))))

    activity, mu = adaptor.get_ground_truth(image_cls(np.zeros((4, 4, 4))))

    assert activity.as_array().sum() == pytest.approx(
        8.0
    )  # the central 2 x 2 x 2 voxels
    np.testing.assert_allclose(mu.as_array(), _MU_WATER, rtol=1e-6)


@pytest.mark.parametrize("cls, patch, image_cls", _CASES)
def test_ground_truth_of_a_library_phantom_needs_its_own_run(
    cls, patch, image_cls, tmp_path, monkeypatch
):
    _use_packaged_material_fallback(monkeypatch)
    patch(monkeypatch)
    adaptor = _make_adaptor(cls, tmp_path)
    adaptor.set_phantom(LibraryPhantom.ZUBAL_TORSO)
    with pytest.raises(RuntimeError, match="Run the adaptor"):
        adaptor.get_ground_truth(image_cls(np.zeros((2, 3, 4))))

    (tmp_path / "case01.hct").write_text(
        "!matrix size [1] := 4\n!matrix size [2] := 3\n!matrix size [3] := 2\n"
        "scaling factor (mm/pixel) [1] := 2\nscaling factor (mm/pixel) [2] := 2\n"
        "scaling factor (mm/pixel) [3] := 3\n"
    )
    np.full(24, 1000, dtype="<u2").tofile(tmp_path / "case01.ict")
    monkeypatch.setattr(
        adaptor.python_connector, "configure_phantom", lambda p, **k: None
    )
    monkeypatch.setattr(
        adaptor.python_connector, "run", lambda runtime_operator=None, timeout=None: {}
    )
    built = {}
    monkeypatch.setattr(
        adaptor,
        "_build_image",
        lambda array, sizes: built.update(array=array, sizes=sizes) or "image",
    )
    adaptor.run()

    activity, mu = adaptor.get_ground_truth(image_cls(np.zeros((2, 3, 4))))

    assert activity is None and mu == "image"
    np.testing.assert_allclose(built["array"], _MU_WATER, rtol=1e-6)
    assert built["sizes"] == (3.0, 2.0, 2.0)

    adaptor.set_phantom(LibraryPhantom.ZUBAL_BRAIN)  # clears the outputs
    with pytest.raises(RuntimeError, match="Run the adaptor"):
        adaptor.get_ground_truth(image_cls(np.zeros((2, 3, 4))))


@pytest.mark.parametrize("cls, patch, image_cls", _CASES)
def test_adaptor_keeps_the_config_scoring_routine_by_default(
    cls, patch, image_cls, tmp_path, monkeypatch
):
    patch(monkeypatch)
    adaptor = _make_adaptor(cls, tmp_path)
    adaptor.add_config_value(84, ScoringRoutine.PENETRATE.value)
    adaptor.set_source(image_cls(np.ones((2, 3, 4), dtype=np.float32)))
    adaptor.set_mu_map(image_cls(np.zeros((2, 3, 4), dtype=np.float32)))
    observed = {}

    def fake_run(runtime_operator=None, timeout=None):
        observed["index_84"] = adaptor.get_config().get_value(84)
        return {}

    monkeypatch.setattr(adaptor.python_connector, "run", fake_run)

    adaptor.run()

    assert observed["index_84"] == ScoringRoutine.PENETRATE.value
    assert adaptor.get_scoring_routine() == ScoringRoutine.PENETRATE


_ADAPTOR_BACKENDS = [
    (StirSimindAdaptor, _patch_stir_backend),
    (SirfSimindAdaptor, _patch_sirf_backend),
    (PyTomographySimindAdaptor, _patch_pytomography_backend),
]


@pytest.mark.parametrize("cls, patch", _ADAPTOR_BACKENDS)
@pytest.mark.parametrize("bool_value", [True, False])
def test_adaptor_constructor_rejects_boolean_scoring_routine(
    cls, patch, bool_value, tmp_path, monkeypatch
):
    patch(monkeypatch)

    with pytest.raises(ValueError, match="scoring_routine"):
        cls(
            config_source=get("AnyScan.yaml"),
            output_dir=str(tmp_path),
            output_prefix="case01",
            scoring_routine=bool_value,
        )


@pytest.mark.parametrize("cls, patch", _ADAPTOR_BACKENDS)
@pytest.mark.parametrize(
    "scoring, expected",
    [
        pytest.param(None, None, id="none"),
        pytest.param(0, ScoringRoutine.DUMMY, id="dummy-code"),
        pytest.param(1, ScoringRoutine.SCATTWIN, id="scattwin-code"),
        pytest.param(4, ScoringRoutine.PENETRATE, id="penetrate-code"),
        pytest.param(ScoringRoutine.PENETRATE, ScoringRoutine.PENETRATE, id="enum"),
    ],
)
def test_adaptor_constructor_accepts_valid_scoring_routine(
    cls, patch, scoring, expected, tmp_path, monkeypatch
):
    patch(monkeypatch)

    adaptor = cls(
        config_source=get("AnyScan.yaml"),
        output_dir=str(tmp_path),
        output_prefix="case01",
        scoring_routine=scoring,
    )

    assert adaptor._scoring_routine == expected


def _stub_zub_table(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Stand in for the phantom.zub code table shipped with SIMIND."""
    import simind_python_connector.connectors.python_connector as python_connector

    table = tmp_path / "simind" / "phantom.zub"
    table.parent.mkdir()
    table.write_text("== V8.0 Code Section 1\n")
    monkeypatch.setattr(python_connector, "_find_zub_table", lambda: table)


def _record_scoring_routine_at_execution(adaptor, monkeypatch) -> list[ScoringRoutine]:
    """Stub the external execution and record Index 84 as SIMIND would read it."""
    executed: list[ScoringRoutine] = []

    def fake_run(runtime_operator=None, timeout=None):
        config = adaptor.get_config()
        executed.append(ScoringRoutine(int(float(config.get_value(84)))))
        return {}

    monkeypatch.setattr(adaptor.python_connector, "run", fake_run)
    return executed


_SCORING_PHANTOMS = [
    pytest.param(AnalyticPhantom(PointSource(), Box((5.0, 5.0, 5.0))), id="analytic"),
    pytest.param(LibraryPhantom.ZUBAL_TORSO, id="library"),
]


@pytest.mark.parametrize("cls, patch, image_cls", _CASES)
@pytest.mark.parametrize("phantom", _SCORING_PHANTOMS)
@pytest.mark.parametrize("override", [None, ScoringRoutine.PENETRATE])
def test_scoring_report_of_a_configured_phantom_is_the_config_value(
    cls, patch, image_cls, phantom, override, tmp_path, monkeypatch
):
    patch(monkeypatch)
    _stub_zub_table(tmp_path, monkeypatch)
    adaptor = _make_adaptor(cls, tmp_path, scoring_routine=override)
    adaptor.add_config_value(84, ScoringRoutine.SCATTWIN.value)
    adaptor.set_phantom(phantom)
    reported_before = adaptor.get_scoring_routine()
    executed = _record_scoring_routine_at_execution(adaptor, monkeypatch)

    adaptor.run()

    assert reported_before is ScoringRoutine.SCATTWIN
    assert executed == [ScoringRoutine.SCATTWIN]
    assert adaptor.get_scoring_routine() is ScoringRoutine.SCATTWIN


@pytest.mark.parametrize("cls, patch, image_cls", _CASES)
def test_scoring_report_of_source_inputs_keeps_the_override(
    cls, patch, image_cls, tmp_path, monkeypatch
):
    patch(monkeypatch)
    adaptor = _make_adaptor(cls, tmp_path, scoring_routine=ScoringRoutine.PENETRATE)
    adaptor.add_config_value(84, ScoringRoutine.SCATTWIN.value)
    adaptor.set_source(image_cls(np.ones((2, 3, 4), dtype=np.float32)))
    adaptor.set_mu_map(image_cls(np.zeros((2, 3, 4), dtype=np.float32)))
    reported_before = adaptor.get_scoring_routine()
    executed = _record_scoring_routine_at_execution(adaptor, monkeypatch)

    adaptor.run()

    assert reported_before is ScoringRoutine.PENETRATE
    assert executed == [ScoringRoutine.PENETRATE]
    assert adaptor.get_scoring_routine() is ScoringRoutine.PENETRATE


@pytest.mark.parametrize("cls, patch, image_cls", _CASES)
def test_scoring_report_follows_phantom_mode_switches(
    cls, patch, image_cls, tmp_path, monkeypatch
):
    patch(monkeypatch)
    _stub_zub_table(tmp_path, monkeypatch)
    adaptor = _make_adaptor(cls, tmp_path, scoring_routine=ScoringRoutine.PENETRATE)
    adaptor.add_config_value(84, ScoringRoutine.SCATTWIN.value)
    executed = _record_scoring_routine_at_execution(adaptor, monkeypatch)

    adaptor.set_phantom(AnalyticPhantom(PointSource(), Box((5.0, 5.0, 5.0))))
    assert adaptor.get_scoring_routine() is ScoringRoutine.SCATTWIN
    adaptor.run()

    activity = np.ones((2, 3, 4), dtype=np.float32)
    adaptor.set_phantom(VoxelPhantom(activity, np.ones_like(activity), (4.0, 4.0, 4.0)))
    assert adaptor.get_scoring_routine() is ScoringRoutine.PENETRATE
    adaptor.run()

    # The voxel run left Index 84 at the override; put the config back in
    # conflict so the library run must not report the previous run's routine.
    adaptor.add_config_value(84, ScoringRoutine.SCATTWIN.value)
    adaptor.set_phantom(LibraryPhantom.ZUBAL_TORSO)
    assert adaptor.get_scoring_routine() is ScoringRoutine.SCATTWIN
    adaptor.run()

    assert adaptor.get_scoring_routine() is ScoringRoutine.SCATTWIN
    assert executed == [
        ScoringRoutine.SCATTWIN,
        ScoringRoutine.PENETRATE,
        ScoringRoutine.SCATTWIN,
    ]


def _seed_adaptor_inputs(tmp_path: Path, prefix: str = "case01") -> dict[Path, bytes]:
    paths = [
        tmp_path / f"{prefix}_src.smi",
        tmp_path / f"{prefix}_dns.dmi",
        tmp_path / f"{prefix}.win",
    ]
    for path in paths:
        path.write_bytes(f"existing:{path.name}".encode())
    return {path: path.read_bytes() for path in paths}


def _invalid_runtime_operator(
    kind: str, tmp_path: Path
) -> tuple[RuntimeOperator, type[Exception]]:
    if kind == "switch":
        return RuntimeOperator(switches={"NN": 0}), ValueError
    if kind == "orbit":
        orbit_dir = tmp_path / "orbit-dir"
        orbit_dir.mkdir(exist_ok=True)
        return RuntimeOperator(orbit_file=orbit_dir), ValueError
    raise AssertionError(f"unknown runtime-operator kind {kind!r}")


@pytest.mark.parametrize("cls, patch, image_cls", _CASES)
@pytest.mark.parametrize("kind", ["switch", "orbit"])
def test_adaptor_rejects_invalid_runtime_operator_before_writes(
    cls, patch, image_cls, kind: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    patch(monkeypatch)
    adaptor = _make_adaptor(cls, tmp_path)
    adaptor.set_source(image_cls(np.ones((2, 3, 4), dtype=np.float32)))
    adaptor.set_mu_map(image_cls(np.zeros((2, 3, 4), dtype=np.float32)))
    seeded = _seed_adaptor_inputs(tmp_path)
    launched: list[object] = []
    monkeypatch.setattr(
        adaptor.python_connector.executor,
        "run_simulation",
        lambda *args, **kwargs: launched.append((args, kwargs)),
    )
    operator, expected = _invalid_runtime_operator(kind, tmp_path)

    with pytest.raises(expected):
        adaptor.run(runtime_operator=operator)

    assert launched == []
    for path, original in seeded.items():
        assert path.read_bytes() == original


@pytest.mark.parametrize("cls, patch, image_cls", _CASES)
def test_adaptor_voxel_phantom_rejects_invalid_runtime_operator_before_writes(
    cls, patch, image_cls, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    patch(monkeypatch)
    adaptor = _make_adaptor(cls, tmp_path)
    activity = np.ones((2, 3, 4), dtype=np.float32)
    adaptor.set_phantom(VoxelPhantom(activity, np.ones_like(activity), (4.0, 4.0, 4.0)))
    seeded = _seed_adaptor_inputs(tmp_path)
    monkeypatch.setattr(
        adaptor.python_connector.executor,
        "run_simulation",
        lambda *args, **kwargs: None,
    )

    with pytest.raises(ValueError):
        adaptor.run(runtime_operator=RuntimeOperator(switches={"NN": 0}))

    for path, original in seeded.items():
        assert path.read_bytes() == original


def _seed_full_preflight_state(
    tmp_path: Path, prefix: str = "case01"
) -> dict[Path, bytes]:
    """Seed every file the connector could overwrite or clear before launch."""
    paths = [
        tmp_path / f"{prefix}_src.smi",
        tmp_path / f"{prefix}_dns.dmi",
        tmp_path / f"{prefix}.win",
        tmp_path / f"{prefix}.smc",
        tmp_path / f"{prefix}_tot_w1.hs",
        tmp_path / f"{prefix}_orbit.cor",
        tmp_path / f"{prefix}_acquisition.cor",
    ]
    for path in paths:
        path.write_bytes(f"prior:{path.name}".encode())
    return {path: path.read_bytes() for path in paths}


@pytest.mark.parametrize("cls, patch, image_cls", _CASES)
@pytest.mark.parametrize("value", ["bad name", "bad\tname", "bad\nname", "bad\x00name"])
def test_adaptor_voxel_phantom_rejects_illegal_switch_before_any_write(
    cls, patch, image_cls, value: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    patch(monkeypatch)
    adaptor = _make_adaptor(cls, tmp_path)
    activity = np.ones((2, 3, 4), dtype=np.float32)
    adaptor.set_phantom(VoxelPhantom(activity, np.ones_like(activity), (4.0, 4.0, 4.0)))
    seeded = _seed_full_preflight_state(tmp_path)
    launched: list[object] = []

    def run_then_fail(*args, **kwargs):
        launched.append(True)
        raise SimulationError("executor must not be reached")

    monkeypatch.setattr(
        adaptor.python_connector.executor, "run_simulation", run_then_fail
    )

    with pytest.raises(SimulationError):
        adaptor.run(runtime_operator=RuntimeOperator(switches={"FI": value}))

    assert launched == []
    for path, original in seeded.items():
        assert path.read_bytes() == original, path


@pytest.mark.parametrize("cls, patch, image_cls", _CASES)
def test_adaptor_rejects_invalid_persistent_switch_before_any_write(
    cls, patch, image_cls, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    patch(monkeypatch)
    adaptor = _make_adaptor(cls, tmp_path)
    activity = np.ones((2, 3, 4), dtype=np.float32)
    adaptor.set_phantom(VoxelPhantom(activity, np.ones_like(activity), (4.0, 4.0, 4.0)))
    adaptor.add_runtime_switch("FI", "bad name")
    seeded = _seed_full_preflight_state(tmp_path)
    launched: list[object] = []

    def run_then_fail(*args, **kwargs):
        launched.append(True)
        raise SimulationError("executor must not be reached")

    monkeypatch.setattr(
        adaptor.python_connector.executor, "run_simulation", run_then_fail
    )

    with pytest.raises(SimulationError):
        adaptor.run()

    assert launched == []
    for path, original in seeded.items():
        assert path.read_bytes() == original, path


@pytest.mark.parametrize("cls, patch, image_cls", _CASES)
def test_adaptor_accepts_valid_runtime_operator(
    cls, patch, image_cls, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    patch(monkeypatch)
    adaptor = _make_adaptor(cls, tmp_path)
    adaptor.set_source(image_cls(np.ones((2, 3, 4), dtype=np.float32)))
    adaptor.set_mu_map(image_cls(np.zeros((2, 3, 4), dtype=np.float32)))
    monkeypatch.setattr(
        adaptor.python_connector, "run", lambda runtime_operator=None, timeout=None: {}
    )

    outputs = adaptor.run(runtime_operator=RuntimeOperator(switches={"RR": 12345}))

    assert outputs == {}


def _alias_destination(destination: Path, external: Path, alias: str) -> Path:
    """Put an orbit at destination, directly or through a link; return its path."""
    if alias == "direct":
        destination.write_bytes(b"orbit-bytes")
        return destination
    if alias == "symlink":
        destination.symlink_to(external)
        return external
    os.link(external, destination)
    return external


@pytest.mark.parametrize("cls, patch, image_cls", _CASES)
@pytest.mark.parametrize("destination", ["src", "density"])
@pytest.mark.parametrize("alias", ["direct", "symlink", "hardlink"])
def test_adaptor_rejects_orbit_conflicting_with_voxel_inputs(
    cls, patch, image_cls, destination, alias, tmp_path, monkeypatch
):
    patch(monkeypatch)
    adaptor = _make_adaptor(cls, tmp_path)
    adaptor.set_source(image_cls(np.ones((2, 3, 4), dtype=np.float32)))
    adaptor.set_mu_map(image_cls(np.zeros((2, 3, 4), dtype=np.float32)))
    suffix = "_src.smi" if destination == "src" else "_dns.dmi"
    destination_path = tmp_path / f"case01{suffix}"
    external = tmp_path / "external-orbit.cor"
    external.write_bytes(b"orbit-bytes")
    orbit = _alias_destination(destination_path, external, alias)
    launched: list[object] = []
    monkeypatch.setattr(
        adaptor.python_connector.executor,
        "run_simulation",
        lambda *args, **kwargs: launched.append(True),
    )

    with pytest.raises(ValueError, match="orbit_file"):
        adaptor.run(RuntimeOperator(orbit_file=orbit))

    assert launched == []
    assert external.read_bytes() == b"orbit-bytes"
    if alias == "direct":
        assert destination_path.read_bytes() == b"orbit-bytes"
    elif alias == "symlink":
        assert destination_path.is_symlink()
    else:
        assert os.stat(destination_path).st_ino == os.stat(external).st_ino


@pytest.mark.parametrize("cls, patch, image_cls", _CASES)
@pytest.mark.parametrize("destination", ["src", "density"])
def test_adaptor_rejects_voxel_phantom_orbit_conflict(
    cls, patch, image_cls, destination, tmp_path, monkeypatch
):
    patch(monkeypatch)
    adaptor = _make_adaptor(cls, tmp_path)
    activity = np.ones((2, 3, 4), dtype=np.float32)
    adaptor.set_phantom(VoxelPhantom(activity, np.ones_like(activity), (4.0, 4.0, 4.0)))
    suffix = "_src.smi" if destination == "src" else "_dns.dmi"
    destination_path = tmp_path / f"case01{suffix}"
    destination_path.write_bytes(b"orbit-bytes")
    launched: list[object] = []
    monkeypatch.setattr(
        adaptor.python_connector.executor,
        "run_simulation",
        lambda *args, **kwargs: launched.append(True),
    )

    with pytest.raises(ValueError, match="orbit_file"):
        adaptor.run(RuntimeOperator(orbit_file=destination_path))

    assert launched == []
    assert destination_path.read_bytes() == b"orbit-bytes"


@pytest.mark.parametrize("cls, patch, image_cls", _CASES)
def test_adaptor_rejects_orbit_at_the_analytic_insert_file(
    cls, patch, image_cls, tmp_path, monkeypatch
):
    patch(monkeypatch)
    adaptor = _make_adaptor(cls, tmp_path)
    adaptor.set_phantom(
        AnalyticPhantom(
            MultipleInserts(
                HorizontalCylinder(10.0, (10.0, 10.0)),
                (Insert((2.0, 2.0, 2.0), (3.0, 0.0, 0.0), 4.0),),
            )
        )
    )
    insert_file = tmp_path / "case01.inp"
    insert_file.write_bytes(b"orbit-bytes")
    launched: list[object] = []
    monkeypatch.setattr(
        adaptor.python_connector.executor,
        "run_simulation",
        lambda *args, **kwargs: launched.append(True),
    )

    with pytest.raises(ValueError, match="orbit_file"):
        adaptor.run(RuntimeOperator(orbit_file=insert_file))

    assert launched == []
    assert insert_file.read_bytes() == b"orbit-bytes"


@pytest.mark.parametrize("cls, patch, image_cls", _CASES)
def test_adaptor_rejects_orbit_at_the_library_phantom_table(
    cls, patch, image_cls, tmp_path, monkeypatch
):
    patch(monkeypatch)
    adaptor = _make_adaptor(cls, tmp_path)
    adaptor.set_phantom(LibraryPhantom.ZUBAL_TORSO)
    zub_table = tmp_path / "phantom.zub"
    zub_table.write_bytes(b"orbit-bytes")
    launched: list[object] = []
    monkeypatch.setattr(
        adaptor.python_connector.executor,
        "run_simulation",
        lambda *args, **kwargs: launched.append(True),
    )

    with pytest.raises(ValueError, match="orbit_file"):
        adaptor.run(RuntimeOperator(orbit_file=zub_table))

    assert launched == []
    assert zub_table.read_bytes() == b"orbit-bytes"


@pytest.mark.parametrize("cls, patch, image_cls", _CASES)
def test_adaptor_accepts_external_orbit_with_an_input_like_basename(
    cls, patch, image_cls, tmp_path, monkeypatch
):
    patch(monkeypatch)
    adaptor = _make_adaptor(cls, tmp_path)
    outside = tmp_path / "elsewhere"
    outside.mkdir()
    external = outside / "case01_src.smi"
    external.write_bytes(b"external-orbit")
    adaptor.set_source(image_cls(np.ones((2, 3, 4), dtype=np.float32)))
    adaptor.set_mu_map(image_cls(np.zeros((2, 3, 4), dtype=np.float32)))
    monkeypatch.setattr(
        adaptor.python_connector, "run", lambda runtime_operator=None, timeout=None: {}
    )

    outputs = adaptor.run(runtime_operator=RuntimeOperator(orbit_file=external))

    assert outputs == {}
    assert external.read_bytes() == b"external-orbit"


def test_native_adaptor_accepts_numpy_integer_and_rejects_numpy_bool_scoring_routine(
    tmp_path, monkeypatch
):
    _patch_stir_backend(monkeypatch)
    adaptor = _make_adaptor(StirSimindAdaptor, tmp_path, scoring_routine=np.int64(4))
    assert adaptor.get_scoring_routine() is ScoringRoutine.PENETRATE

    with pytest.raises(ValueError, match="scoring_routine"):
        _make_adaptor(StirSimindAdaptor, tmp_path, scoring_routine=np.bool_(True))


def test_native_adaptor_get_scoring_routine_delegates_to_connector(
    tmp_path, monkeypatch
):
    _patch_stir_backend(monkeypatch)
    adaptor = _make_adaptor(StirSimindAdaptor, tmp_path)
    cfg = adaptor.get_config()
    cfg.data = cfg.data[:83]
    assert adaptor.get_scoring_routine() is ScoringRoutine.DUMMY

    adaptor = _make_adaptor(StirSimindAdaptor, tmp_path)
    adaptor.add_config_value(84, 1.5)
    with pytest.raises(ValueError, match="ScoringRoutine"):
        adaptor.get_scoring_routine()


def test_stir_adaptor_load_output_wraps_proj_data_in_memory(tmp_path, monkeypatch):
    class _InMemory:
        def __init__(self, inner):
            self.inner = inner

    class _DummyProjData:
        @staticmethod
        def read_from_file(path: str) -> str:
            return f"disk:{path}"

    monkeypatch.setattr(
        stir_mod,
        "stir",
        SimpleNamespace(ProjData=_DummyProjData, ProjDataInMemory=_InMemory),
    )
    adaptor = _make_adaptor(StirSimindAdaptor, tmp_path)
    loaded = adaptor._load_output(tmp_path / "case01_tot_w1.hs")
    assert isinstance(loaded, _InMemory)
    assert loaded.inner == f"disk:{tmp_path / 'case01_tot_w1.hs'}"


def _patch_fake_torch(monkeypatch: pytest.MonkeyPatch) -> None:
    class _FakeTensor:
        def __init__(self, array):
            self._array = np.asarray(array, dtype=np.float32)

        @property
        def ndim(self):
            return self._array.ndim

        @property
        def shape(self):
            return self._array.shape

        def detach(self):
            return self

        def cpu(self):
            return self

        def to(self, dtype=None):
            return self

        def contiguous(self):
            return self

        def flip(self, dim):
            return _FakeTensor(np.flip(self._array, axis=dim))

        def permute(self, *dims):
            return _FakeTensor(np.transpose(self._array, dims))

        def numpy(self):
            return self._array

    fake_torch = SimpleNamespace(
        Tensor=_FakeTensor,
        float32=np.float32,
        from_numpy=lambda arr: _FakeTensor(arr),
    )
    monkeypatch.setattr(pytomography_mod, "torch", fake_torch)


@pytest.mark.parametrize(
    "bad_voxel_size",
    [float("nan"), float("inf"), 0.0, -1.0, True, np.bool_(True)],
)
def test_pytomography_adaptor_rejects_invalid_voxel_size_mm(
    tmp_path, monkeypatch, bad_voxel_size
):
    _patch_fake_torch(monkeypatch)
    with pytest.raises(ValueError, match="voxel_size_mm must be > 0"):
        PyTomographySimindAdaptor(
            config_source=get("AnyScan.yaml"),
            output_dir=tmp_path,
            voxel_size_mm=bad_voxel_size,
        )


@pytest.mark.parametrize(
    ("scoring_routine", "switches"),
    [
        (ScoringRoutine.DUMMY, {}),
        (ScoringRoutine.PENETRATE, {}),
        (ScoringRoutine.SCATTWIN, {"FW": "customwin"}),
    ],
)
def test_pytomography_adaptor_allows_missing_energy_windows_when_not_needed(
    tmp_path, monkeypatch, scoring_routine, switches
):
    _patch_fake_torch(monkeypatch)
    adaptor = PyTomographySimindAdaptor(
        config_source=get("AnyScan.yaml"),
        output_dir=tmp_path,
        output_prefix="case01",
        scoring_routine=scoring_routine,
    )
    tensor = pytomography_mod.torch.from_numpy(np.ones((2, 3, 4), dtype=np.float32))
    adaptor.set_source(tensor)
    adaptor.set_mu_map(tensor)
    monkeypatch.setattr(
        adaptor.python_connector, "run", lambda runtime_operator=None, timeout=None: {}
    )

    outputs = adaptor.run(
        runtime_operator=RuntimeOperator(switches=switches) if switches else None
    )
    assert outputs == {}


def test_pytomography_adaptor_dummy_looks_up_prefix_h00(tmp_path, monkeypatch):
    _patch_fake_torch(monkeypatch)
    seen = []
    monkeypatch.setattr(
        pytomography_mod,
        "pytomo_simind",
        SimpleNamespace(
            get_projections=lambda path: (
                seen.append(path)
                or pytomography_mod.torch.from_numpy(
                    np.ones((2, 4, 3), dtype=np.float32)
                )
            )
        ),
    )
    adaptor = PyTomographySimindAdaptor(
        config_source=get("AnyScan.yaml"),
        output_dir=tmp_path,
        output_prefix="case01",
        scoring_routine=ScoringRoutine.DUMMY,
    )
    tensor = pytomography_mod.torch.from_numpy(np.ones((2, 3, 4), dtype=np.float32))
    adaptor.set_source(tensor)
    adaptor.set_mu_map(tensor)
    adaptor.set_energy_windows([190.0, 390.0], [240.0, 480.0], [0, 2])
    h00 = tmp_path / "case01.h00"
    h00.write_text("header")
    result = ProjectionResult(
        projection=np.ones((2, 3, 4), dtype=np.float32),
        header_path=tmp_path / "case01.hs",
        data_path=tmp_path / "case01.a00",
        metadata={},
    )
    monkeypatch.setattr(
        adaptor.python_connector,
        "run",
        lambda runtime_operator=None, timeout=None: {"case01": result},
    )

    outputs = adaptor.run()
    assert seen == [str(h00)]
    assert adaptor.get_output_header_path("case01") == h00.resolve()
    assert "case01" in outputs
    assert adaptor.get_config().get_value(20) == 480.0
    assert adaptor.get_config().get_value(21) == 190.0
