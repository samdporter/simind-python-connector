"""Tests for spectra, emission distances and multi-isotope simulation."""

import numpy as np
import pytest

from simind_python_connector import (
    ProjectionResult,
    SimindPythonConnector,
    configs,
    isd_calculator,
    physics,
    y90,
)
from simind_python_connector.core.types import ScoringRoutine


pytestmark = pytest.mark.unit

WINDOWS = dict(window_low_kev=[196.0], window_high_kev=[240.0])


@pytest.fixture(scope="module")
def y90_brems():
    return isd_calculator.calculate(
        "y90", [(2278.5, 1.0)], daughter_z=40, unique_first_forbidden=True
    )


@pytest.fixture
def connector(tmp_path):
    return SimindPythonConnector(
        configs.get("Example.yaml"), tmp_path, "test", quantization_scale=1.0
    )


def _point(size=41):
    activity = np.zeros((size,) * 3)
    activity[(size // 2,) * 3] = 1.0
    return activity


def _mean_distance_mm(emission, voxel_mm):
    centre = np.array(emission.shape) // 2
    distance = np.linalg.norm(np.argwhere(emission > 0) - centre, axis=1)
    return voxel_mm * np.average(distance, weights=emission[emission > 0])


def test_y90_photons_match_gate_fasty90(y90_brems):
    # GateSourceFastY90Tables.cc, water: external photons per 10 keV per decay.
    gate = {50: 0.00228, 100: 0.000916, 200: 0.000308, 500: 4.75e-05}
    photons = dict(zip(y90_brems.eb.energies_kev, y90_brems.eb.yields_per_decay))
    for energy, expected in gate.items():
        assert photons[energy] == pytest.approx(expected, rel=0.08)


def test_y90_distances_match_geant4(y90_brems):
    # Geant4 run of the whole Y-90 beta spectrum: within 2, 4 and 6 mm.
    cdf = y90_brems.range_cdf
    within = np.interp([0.2, 0.4, 0.6], cdf.r_water_cm, cdf.cdf)
    np.testing.assert_allclose(within, [0.475, 0.798, 0.952], atol=0.006)


def test_calculator_writes_isd_and_rejects_high_energy(tmp_path):
    brems = isd_calculator.calculate("p32", [(1710.7, 1.0)], daughter_z=16)
    header, first, *_ = brems.write_isd(tmp_path / "p32.isd").read_text().split("\n")
    total = brems.eb.yields_per_decay[0] + brems.ib.yields_per_decay[0]
    assert header == "CONTINUOUS=10.0"
    assert float(first.split()[1]) == pytest.approx(total, rel=1e-3)
    with pytest.raises(ValueError, match="2400 keV"):
        isd_calculator.calculate("x", [(3000.0, 1.0)], daughter_z=40)


def test_move_emission_scales_with_density(y90_brems):
    voxels = (2.0, 2.0, 2.0)
    water, lung, bone = (
        physics.move_emission(
            _point(), np.full((41,) * 3, density), voxels, y90_brems.range_cdf
        )
        for density in (1.0, 0.26, 1.85)
    )
    assert water.sum() == pytest.approx(1.0, abs=0.01)
    np.testing.assert_allclose(water, water[::-1, ::-1, ::-1])
    distance = _mean_distance_mm(water, 2.0)
    assert distance == pytest.approx(y90_brems.range_cdf.mean_radius_mm, rel=0.2)
    assert _mean_distance_mm(lung, 2.0) > 3 * distance
    assert _mean_distance_mm(bone, 2.0) < 0.7 * distance
    assert bone.sum() == pytest.approx(1.62, rel=0.02)


def test_move_emission_leaves_air_empty(y90_brems):
    density = np.zeros((21,) * 3)
    density[:, :, :11] = 1.0
    emission = physics.move_emission(
        _point(21), density, (2.0, 2.0, 2.0), y90_brems.range_cdf
    )
    assert emission[:, :, 11:].sum() == 0
    assert 0 < emission.sum() < 1


def test_simind_file_is_used_by_name(connector, tmp_path):
    physics.configure_simind_spectrum(connector, "fr221", **WINDOWS)
    assert connector.runtime_switches.switches["FI"] == "fr221"
    assert connector.config.get_value(1) == -218.0
    assert not list(tmp_path.glob("*.isd"))


def test_own_spectrum_is_written(connector, tmp_path):
    lines = physics.EmissionSpectrum("mine", [218.12], [0.114])
    physics.configure_simind_spectrum(connector, lines, collimator="ma-hegp", **WINDOWS)
    assert (tmp_path / "mine.isd").read_text() == "218.1200\t1.1400E-01\n"
    assert connector.runtime_switches.switches["CC"] == "ma-hegp"


def test_isd_suffix_is_stripped_for_builtin_name(connector, tmp_path):
    physics.configure_simind_spectrum(connector, "fr221.isd", **WINDOWS)
    assert connector.runtime_switches.switches["FI"] == "fr221"
    assert not list(tmp_path.glob("*.isd"))


def test_external_isd_path_is_staged_and_missing_raises(connector, tmp_path):
    src_dir = tmp_path / "external"
    src_dir.mkdir()
    src = src_dir / "chain.isd"
    src.write_text("218.1200\t1.1400E-01\n", encoding="utf-8")

    physics.configure_simind_spectrum(connector, src, **WINDOWS)
    assert connector.runtime_switches.switches["FI"] == "chain"
    assert (tmp_path / "chain.isd").read_text(encoding="utf-8") == src.read_text(
        encoding="utf-8"
    )

    with pytest.raises(FileNotFoundError, match="missing.isd"):
        physics.configure_simind_spectrum(connector, src_dir / "missing.isd", **WINDOWS)


def test_scatter_orders_and_empty_windows(connector, tmp_path):
    physics.configure_simind_spectrum(connector, "fr221", scatter_orders=[2], **WINDOWS)
    win_text = (tmp_path / "test.win").read_text(encoding="utf-8").strip()
    assert win_text.split(",")[-1] == "2"

    other = SimindPythonConnector(
        configs.get("Example.yaml"), tmp_path / "empty", "test"
    )
    other.add_config_value(1, 140.0)
    with pytest.raises(ValueError, match="At least one energy window"):
        physics.configure_simind_spectrum(
            other, "fr221", window_low_kev=[], window_high_kev=[]
        )
    assert "FI" not in other.runtime_switches.switches
    assert other.config.get_value(1) == 140.0


def test_penetrate_spectrum_sets_index_20_21_without_win(tmp_path):
    connector = SimindPythonConnector(
        configs.get("Example.yaml"), tmp_path, "test", quantization_scale=1.0
    )
    connector.add_config_value(84, ScoringRoutine.PENETRATE.value)

    with pytest.raises(ValueError, match="single energy window"):
        physics.configure_simind_spectrum(
            connector,
            "fr221",
            window_low_kev=[196.0, 396.0],
            window_high_kev=[240.0, 484.0],
        )

    physics.configure_simind_spectrum(connector, "fr221", **WINDOWS)
    assert connector.config.get_value(1) == -218.0
    assert connector.config.get_value(20) == 240.0
    assert connector.config.get_value(21) == 196.0
    assert not (tmp_path / "test.win").exists()


def test_run_multi_component():
    activity = np.ones((2, 2, 2))
    calls = {}

    def simulate(name, source, spectrum, activity_mbq):
        calls[name] = (spectrum, activity_mbq)
        return {"tot_w1": ProjectionResult(np.full(2, activity_mbq), "h", "d", {})}

    result = physics.run_multi_component(
        simulate,
        [
            physics.EmissionComponent("fr", "fr221"),
            physics.EmissionComponent("bi", "bi213", activity / 2),
            physics.EmissionComponent("tl", "tl209", activity_weight=0.02),
        ],
        activity,
        activity,
        (4.0, 4.0, 4.0),
        total_activity_mbq=10.0,
    )
    assert calls == {"fr": ("fr221", 10.0), "bi": ("bi213", 5.0), "tl": ("tl209", 0.2)}
    total = result.total_outputs["tot_w1"]
    np.testing.assert_allclose(total.projection, 15.2)
    assert total.header_path is None


def test_configure_y90_moves_and_scales_the_source(connector, tmp_path):
    y90.configure_y90_simind(
        connector,
        source=_point(15),
        density=np.full((15,) * 3, 1.85),
        voxel_size_mm=2.0,
        activity_mbq=100.0,
        time_per_projection_s=20.0,
    )
    source = np.fromfile(tmp_path / "test_src.smi", dtype=np.uint16)
    assert np.count_nonzero(source) > 1
    assert connector.runtime_switches.switches["FI"] == "y90"
    # 75% of the photons are external, and bone emits 1.62 times as many.
    assert connector.config.get_value(25) == pytest.approx(
        2000 * (0.25 + 0.75 * 1.62), rel=0.02
    )
