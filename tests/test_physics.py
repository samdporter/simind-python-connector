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
from simind_python_connector.connectors.stir_adaptor import StirSimindAdaptor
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


def _native_adaptor_with_routine_override(connector, routine):
    adaptor = object.__new__(StirSimindAdaptor)
    adaptor.python_connector = connector
    adaptor._scoring_routine = routine
    adaptor._phantom = None
    adaptor._source = None
    adaptor._mu_map = None
    adaptor._time_per_projection_s = 1.0
    adaptor._outputs = None
    adaptor._pending_spectrum_windows = None
    return adaptor


def test_spectrum_windows_before_native_phantom_use_phantom_routine(connector):
    from simind_python_connector.phantoms import AnalyticPhantom, Box

    connector.add_config_value(84, ScoringRoutine.SCATTWIN.value)
    adaptor = _native_adaptor_with_routine_override(connector, ScoringRoutine.PENETRATE)

    physics.configure_simind_spectrum(
        adaptor,
        "fr221",
        window_low_kev=[190.0, 390.0],
        window_high_kev=[240.0, 480.0],
        scatter_orders=[0, 2],
    )

    assert not (connector.output_dir / "test.win").exists()
    adaptor.set_phantom(AnalyticPhantom(Box((1.0, 1.0, 1.0))))

    assert (connector.output_dir / "test.win").is_file()
    assert connector._window_file_path == connector.output_dir / "test.win"
    assert adaptor._pending_spectrum_windows is None


def test_deferred_spectrum_validation_is_atomic_for_eventual_penetrate(connector):
    from simind_python_connector.phantoms import AnalyticPhantom, Box

    connector.add_config_value(84, ScoringRoutine.PENETRATE.value)
    adaptor = _native_adaptor_with_routine_override(connector, ScoringRoutine.SCATTWIN)
    original_20 = connector.config.get_value(20)
    original_21 = connector.config.get_value(21)

    physics.configure_simind_spectrum(
        adaptor,
        "fr221",
        window_low_kev=[190.0],
        window_high_kev=[240.0],
        scatter_orders=[2],
    )

    with pytest.raises(ValueError, match="scatter_orders.*PENETRATE"):
        adaptor.set_phantom(AnalyticPhantom(Box((1.0, 1.0, 1.0))))

    assert adaptor._phantom is None
    assert adaptor._pending_spectrum_windows is not None
    assert connector._window_file_path is None
    assert not (connector.output_dir / "test.win").exists()
    assert connector.config.get_value(20) == original_20
    assert connector.config.get_value(21) == original_21


def test_direct_energy_windows_cancel_deferred_spectrum_request(connector):
    connector.add_config_value(84, ScoringRoutine.SCATTWIN.value)
    adaptor = _native_adaptor_with_routine_override(connector, ScoringRoutine.PENETRATE)
    physics.configure_simind_spectrum(
        adaptor, "fr221", window_low_kev=[190.0], window_high_kev=[240.0]
    )

    adaptor.set_energy_windows([200.0], [230.0], [1])

    assert adaptor._pending_spectrum_windows is None
    assert connector._window_file_path == connector.output_dir / "test.win"


def test_spectrum_windows_after_native_phantom_use_configured_penetrate(connector):
    from simind_python_connector.phantoms import AnalyticPhantom, Box

    connector.add_config_value(84, ScoringRoutine.PENETRATE.value)
    adaptor = _native_adaptor_with_routine_override(connector, ScoringRoutine.SCATTWIN)
    adaptor.set_phantom(AnalyticPhantom(Box((1.0, 1.0, 1.0))))

    physics.configure_simind_spectrum(
        adaptor,
        "fr221",
        window_low_kev=[190.0],
        window_high_kev=[240.0],
    )

    assert connector.config.get_value(20) == 240.0
    assert connector.config.get_value(21) == 190.0
    assert connector._window_file_path is None
    assert not (connector.output_dir / "test.win").exists()


def test_reconfiguring_pending_spectrum_replaces_old_windows(connector):
    from simind_python_connector.phantoms import AnalyticPhantom, Box

    connector.add_config_value(84, ScoringRoutine.SCATTWIN.value)
    adaptor = _native_adaptor_with_routine_override(connector, ScoringRoutine.PENETRATE)
    physics.configure_simind_spectrum(
        adaptor,
        "fr221",
        window_low_kev=[190.0],
        window_high_kev=[240.0],
    )
    original_pending = adaptor._pending_spectrum_windows
    with pytest.raises(ValueError):
        physics.configure_simind_spectrum(
            adaptor,
            "fr221",
            window_low_kev=[190.0],
            window_high_kev=[220.0, 240.0],
        )
    assert adaptor._pending_spectrum_windows == original_pending
    physics.configure_simind_spectrum(
        adaptor,
        "fr221",
        window_low_kev=[200.0, 400.0],
        window_high_kev=[230.0, 480.0],
        scatter_orders=[1, 2],
    )

    adaptor.set_phantom(AnalyticPhantom(Box((1.0, 1.0, 1.0))))

    assert connector._window_file_path == connector.output_dir / "test.win"
    assert connector._window_file_path.is_file()
    assert adaptor._pending_spectrum_windows is None


def test_pending_spectrum_for_source_mu_uses_constructor_override(connector):
    connector.add_config_value(84, ScoringRoutine.SCATTWIN.value)
    adaptor = _native_adaptor_with_routine_override(connector, ScoringRoutine.PENETRATE)
    physics.configure_simind_spectrum(
        adaptor,
        "fr221",
        window_low_kev=[190.0],
        window_high_kev=[240.0],
    )

    adaptor._apply_pending_spectrum_windows(None)

    assert connector.config.get_value(20) == 240.0
    assert connector.config.get_value(21) == 190.0
    assert connector._window_file_path is None
    assert adaptor._pending_spectrum_windows is None


def test_source_mu_before_spectrum_keeps_override_validation_immediate(connector):
    connector.add_config_value(84, ScoringRoutine.SCATTWIN.value)
    adaptor = _native_adaptor_with_routine_override(connector, ScoringRoutine.PENETRATE)
    adaptor.set_source(object())
    adaptor.set_mu_map(object())

    with pytest.raises(ValueError, match="single energy window"):
        physics.configure_simind_spectrum(
            adaptor,
            "fr221",
            window_low_kev=[190.0, 390.0],
            window_high_kev=[240.0, 480.0],
        )

    assert adaptor._pending_spectrum_windows is None
    assert connector.runtime_switches.switches.get("FI") is None


def test_dummy_override_defers_scattwin_windows_until_input_is_known(connector):
    connector.add_config_value(84, ScoringRoutine.SCATTWIN.value)
    adaptor = _native_adaptor_with_routine_override(connector, ScoringRoutine.DUMMY)

    physics.configure_simind_spectrum(
        adaptor,
        "fr221",
        window_low_kev=[190.0, 390.0],
        window_high_kev=[240.0, 480.0],
        scatter_orders=[0, 2],
    )

    assert adaptor._pending_spectrum_windows is not None
    assert connector._window_file_path is None
    assert not (connector.output_dir / "test.win").exists()

    adaptor._apply_pending_spectrum_windows(None)

    assert adaptor._pending_spectrum_windows is None
    assert connector.config.get_value(20) == 480.0
    assert connector.config.get_value(21) == 190.0
    assert connector._window_file_path is None
    assert not (connector.output_dir / "test.win").exists()


def test_dummy_spectrum_uses_union_of_windows_and_clears_stale_selection(connector):
    connector.add_config_value(84, ScoringRoutine.SCATTWIN.value)
    connector.set_energy_windows([100.0], [120.0], [0])
    connector.add_config_value(84, ScoringRoutine.DUMMY.value)

    physics.configure_simind_spectrum(
        connector,
        "fr221",
        window_low_kev=[190.0, 390.0],
        window_high_kev=[240.0, 480.0],
        scatter_orders=[0, 2],
    )

    assert connector.config.get_value(20) == 480.0
    assert connector.config.get_value(21) == 190.0
    assert connector._window_file_path is None
    assert (connector.output_dir / "test.win").is_file()


def test_dummy_spectrum_does_not_apply_window_file_prefix_limit(connector):
    connector.output_prefix = "long_prefix_123456"
    connector.add_config_value(84, ScoringRoutine.DUMMY.value)

    physics.configure_simind_spectrum(
        connector,
        "fr221",
        window_low_kev=[190.0],
        window_high_kev=[240.0],
    )

    assert connector.config.get_value(20) == 240.0
    assert connector.config.get_value(21) == 190.0
    assert connector._window_file_path is None
    assert not (connector.output_dir / f"{connector.output_prefix}.win").exists()


def test_core_set_energy_windows_sets_dummy_union_bounds(connector):
    connector.add_config_value(84, ScoringRoutine.DUMMY.value)

    connector.set_energy_windows([190.0, 390.0], [240.0, 480.0], [0, 2])

    assert connector.config.get_value(20) == 480.0
    assert connector.config.get_value(21) == 190.0
    assert connector._window_file_path == connector.output_dir / "test.win"


def _point(size=41):
    activity = np.zeros((size,) * 3)
    activity[(size // 2,) * 3] = 1.0
    return activity


def _mean_distance_mm(emission, voxel_mm):
    centre = np.array(emission.shape) // 2
    distance = np.linalg.norm(np.argwhere(emission > 0) - centre, axis=1)
    return voxel_mm * np.average(distance, weights=emission[emission > 0])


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


@pytest.mark.parametrize("voxel_mm", [2.0, 3.0, 5.0])
@pytest.mark.parametrize("air_voxels", [0, 3])
@pytest.mark.parametrize("depth", [0, 1])
def test_move_emission_loses_the_right_share_at_a_surface(
    y90_brems, voxel_mm, air_voxels, depth
):
    # Water half-space with activity spread evenly through one layer of voxels.
    cdf = y90_brems.range_cdf
    distance = (depth + (np.arange(200) + 0.5) / 200) * voxel_mm / 10
    cosine = (np.arange(200) + 0.5) / 200
    path = distance[:, None] / cosine
    kept = (1 + np.interp(path, cdf.r_water_cm, cdf.cdf).mean()) / 2

    density = np.ones((31, 31, 16))
    surface = 16 - air_voxels
    density[:, :, surface:] = 0
    activity = np.zeros_like(density)
    activity[15, 15, surface - 1 - depth] = 1
    emission = physics.move_emission(activity, density, (voxel_mm,) * 3, cdf)
    assert emission.sum() == pytest.approx(kept, abs=0.01)


@pytest.mark.parametrize("directions", [2, 4, 32])
def test_move_emission_conserves_in_water_for_any_direction_count(directions):
    # All emission occurs within 1 mm, far from the boundary of this map.
    cdf = physics.RadialRangeCDF(np.array([0.0, 0.1]), np.array([0.0, 1.0]))
    emission = physics.move_emission(
        _point(11),
        np.ones((11,) * 3),
        (2, 2, 2),
        cdf,
        num_directions=directions,
    )
    assert emission.sum() == pytest.approx(1.0)


@pytest.mark.unit
def test_move_emission_accepts_cdf_plateaus_and_truncated_mass():
    cdf = physics.RadialRangeCDF(np.array([0.0, 0.1, 0.2]), np.array([0.0, 0.0, 0.5]))
    emission = physics.move_emission(
        _point(11), np.ones((11,) * 3), (2.0, 2.0, 2.0), cdf
    )
    assert emission.sum() == pytest.approx(0.5)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("activity", "density", "voxel_size", "cdf", "message"),
    [
        (np.ones((3, 3)), np.ones((3, 3)), (1, 1, 1), None, "3D maps"),
        (-np.ones((3, 3, 3)), np.ones((3, 3, 3)), (1, 1, 1), None, "3D maps"),
        (np.ones((3, 3, 3)), np.full((3, 3, 3), np.nan), (1, 1, 1), None, "3D maps"),
        (np.ones((3, 3, 3)), np.ones((3, 3, 3)), (1, 0, 1), None, "voxel_size_mm"),
        (np.ones((3, 3, 3)), np.ones((3, 3, 3)), (1, np.inf, 1), None, "voxel_size_mm"),
        (
            np.ones((3, 3, 3)),
            np.ones((3, 3, 3)),
            (1, 1, 1),
            physics.RadialRangeCDF([0.0, 0.1], [0.0, 1.1]),
            "range CDF",
        ),
        (
            np.ones((3, 3, 3)),
            np.ones((3, 3, 3)),
            (1, 1, 1),
            physics.RadialRangeCDF([0.0, 0.1], [0.5, 1.0]),
            "range CDF",
        ),
        (
            np.ones((3, 3, 3)),
            np.ones((3, 3, 3)),
            (1, 1, 1),
            physics.RadialRangeCDF([0.1, 0.0], [0.0, 1.0]),
            "range CDF",
        ),
        (
            np.ones((3, 3, 3)),
            np.ones((3, 3, 3)),
            (1, 1, 1),
            physics.RadialRangeCDF([0.0, 0.1], [0.8, 0.2]),
            "range CDF",
        ),
    ],
)
def test_move_emission_rejects_invalid_numerical_inputs(
    activity, density, voxel_size, cdf, message
):
    if cdf is None:
        cdf = physics.RadialRangeCDF([0.0, 0.1], [0.0, 1.0])
    with pytest.raises(ValueError, match=message):
        physics.move_emission(activity, density, voxel_size, cdf)


def test_direction_samples_are_exact_opposite_pairs():
    directions = physics._directions(10)
    np.testing.assert_allclose(directions[5:], -directions[:5])


@pytest.mark.parametrize("directions", [0, -1, 1, 3, 1.5, True])
def test_move_emission_rejects_invalid_direction_counts(directions):
    cdf = physics.RadialRangeCDF(np.array([0.0, 0.1]), np.array([0.0, 1.0]))
    with pytest.raises(ValueError, match="even integer >= 2"):
        physics.move_emission(
            _point(3), np.ones((3,) * 3), (2, 2, 2), cdf, num_directions=directions
        )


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


@pytest.mark.parametrize(
    "energies, yields, width, message",
    [
        ([np.nan], [1.0], None, "energies must be finite"),
        ([0.0], [1.0], None, "energies must be finite"),
        ([100.0, 200.0], [1.0], None, "same shape"),
        ([[100.0]], [[1.0]], None, "1D arrays"),
        ([100.0], [-0.1], None, "yields must be finite"),
        ([100.0], [0.0], None, "non-zero total flux"),
        ([100.0, 200.0], [1e308, 1e308], None, "finite total flux"),
        ([100.0], [1.0], 0.0, "bin_width_kev"),
        ([100.0], [1.0], np.inf, "bin_width_kev"),
    ],
)
def test_invalid_emission_spectrum_leaves_connector_and_files_untouched(
    connector, tmp_path, energies, yields, width, message
):
    spectrum = physics.EmissionSpectrum("invalid", energies, yields, width)

    with pytest.raises(ValueError, match=message):
        physics.configure_simind_spectrum(connector, spectrum, **WINDOWS)

    assert "FI" not in connector.runtime_switches.switches
    assert connector.config.get_value(1) == 140.0
    assert not list(tmp_path.iterdir())


def test_continuous_spectrum_allows_zero_yield_endpoints(connector, tmp_path):
    spectrum = physics.EmissionSpectrum(
        "continuum", [30.0, 40.0, 50.0], [0.0, 0.5, 0.0], bin_width_kev=10.0
    )

    physics.configure_simind_spectrum(connector, spectrum, **WINDOWS)

    assert (
        (tmp_path / "continuum.isd")
        .read_text(encoding="utf-8")
        .startswith("CONTINUOUS=10.0\n")
    )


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


@pytest.mark.parametrize("spectrum", ["bad name", ".isd", object()])
def test_invalid_spectrum_inputs_do_not_mutate_or_stage(connector, tmp_path, spectrum):
    with pytest.raises((TypeError, ValueError)):
        physics.configure_simind_spectrum(connector, spectrum, **WINDOWS)

    assert "FI" not in connector.runtime_switches.switches
    assert connector.config.get_value(1) == 140.0
    assert not list(tmp_path.glob("*.isd"))


def test_emission_spectrum_path_traversal_is_rejected_before_write(connector, tmp_path):
    spectrum = physics.EmissionSpectrum("../escape", [218.12], [0.114])

    with pytest.raises(ValueError, match="path separators"):
        physics.configure_simind_spectrum(connector, spectrum, **WINDOWS)

    assert "FI" not in connector.runtime_switches.switches
    assert connector.config.get_value(1) == 140.0
    assert not (tmp_path.parent / "escape.isd").exists()


def test_non_isd_file_path_is_rejected_without_staging(connector, tmp_path):
    source = tmp_path / "source.txt"
    source.write_text("spectrum", encoding="utf-8")

    with pytest.raises(ValueError, match=".isd suffix"):
        physics.configure_simind_spectrum(connector, source, **WINDOWS)

    assert "FI" not in connector.runtime_switches.switches
    assert not (tmp_path / "source.isd").exists()


def test_failed_preflight_does_not_overwrite_staged_spectrum(connector, tmp_path):
    source = tmp_path / "external" / "source.isd"
    source.parent.mkdir()
    source.write_text("source", encoding="utf-8")
    destination = tmp_path / "source.isd"
    destination.write_text("existing", encoding="utf-8")

    with pytest.raises(ValueError, match="must not contain"):
        physics.configure_simind_spectrum(
            connector, source, collimator="bad/collimator", **WINDOWS
        )

    assert destination.read_text(encoding="utf-8") == "existing"
    assert "FI" not in connector.runtime_switches.switches
    assert connector.config.get_value(1) == 140.0


def test_large_finite_window_bounds_keep_index_one_finite(connector):
    physics.configure_simind_spectrum(
        connector,
        "fr221",
        window_low_kev=1.4e308,
        window_high_kev=1.7e308,
    )
    assert connector.config.get_value(1) == pytest.approx(-1.55e308)
    assert np.isfinite(connector.config.get_value(1))


def test_destination_symlink_is_replaced_without_touching_its_target(
    connector, tmp_path
):
    source = tmp_path / "external" / "spectrum.isd"
    source.parent.mkdir()
    source.write_text("new spectrum", encoding="utf-8")
    target = tmp_path / "target.isd"
    target.write_text("preserve", encoding="utf-8")
    destination = tmp_path / "spectrum.isd"
    destination.symlink_to(target)

    physics.configure_simind_spectrum(connector, source, **WINDOWS)

    assert not destination.is_symlink()
    assert destination.read_text(encoding="utf-8") == "new spectrum"
    assert target.read_text(encoding="utf-8") == "preserve"


def test_spectrum_configuration_accepts_scalar_window_and_preserves_case(
    connector, tmp_path
):
    source = tmp_path / "external" / "UpperCase.ISD"
    source.parent.mkdir()
    source.write_text("spectrum", encoding="utf-8")

    physics.configure_simind_spectrum(
        connector, source, window_low_kev=196.0, window_high_kev=np.array(240.0)
    )

    assert connector.runtime_switches.switches["FI"] == "UpperCase"
    assert (tmp_path / "UpperCase.isd").read_text(encoding="utf-8") == "spectrum"
    assert connector.config.get_value(1) == -218.0


@pytest.mark.parametrize(
    "low, high, message",
    [
        (0.0, 240.0, "greater than zero"),
        (196.0, float("inf"), "finite"),
    ],
)
def test_invalid_spectrum_window_bounds_do_not_mutate(connector, low, high, message):
    with pytest.raises(ValueError, match=message):
        physics.configure_simind_spectrum(
            connector, "fr221", window_low_kev=low, window_high_kev=high
        )

    assert "FI" not in connector.runtime_switches.switches
    assert connector.config.get_value(1) == 140.0


def test_penetrate_rejects_scatter_orders_and_clears_old_windows(tmp_path):
    connector = SimindPythonConnector(
        configs.get("Example.yaml"), tmp_path, "test", quantization_scale=1.0
    )
    connector.add_config_value(84, ScoringRoutine.SCATTWIN.value)
    connector.set_energy_windows([100.0], [150.0], [0])
    connector.add_config_value(84, ScoringRoutine.PENETRATE.value)

    with pytest.raises(ValueError, match="scatter_orders cannot be set"):
        physics.configure_simind_spectrum(
            connector, "fr221", scatter_orders=[0], **WINDOWS
        )
    assert connector._window_file_path is not None

    physics.configure_simind_spectrum(connector, "fr221", **WINDOWS)
    assert connector._window_file_path is None
    assert connector.config.get_value(20) == 240.0
    assert connector.config.get_value(21) == 196.0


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


@pytest.mark.parametrize(
    "components, activity, total_activity, message",
    [
        ([], np.ones((2, 2, 2)), 10.0, "at least one component"),
        (
            [physics.EmissionComponent("fr", "fr221")],
            np.zeros((2, 2, 2)),
            10.0,
            "positive total activity",
        ),
        (
            [physics.EmissionComponent("fr", "fr221")],
            np.ones((2, 2, 2)),
            -1.0,
            "total_activity_mbq must be finite and > 0",
        ),
        (
            [physics.EmissionComponent("fr", "fr221", activity_weight=-0.5)],
            np.ones((2, 2, 2)),
            10.0,
            "activity_weight.*non-negative",
        ),
    ],
)
def test_run_multi_component_rejects_empty_components_and_invalid_activity(
    components, activity, total_activity, message
):
    with pytest.raises(ValueError, match=message):
        physics.run_multi_component(
            lambda *args: {},
            components,
            activity,
            activity,
            (4, 4, 4),
            total_activity_mbq=total_activity,
        )


def test_run_multi_component_rejects_simulation_without_projection_outputs():
    activity = np.ones((2, 2, 2))
    with pytest.raises(ValueError, match="returned no projections"):
        physics.run_multi_component(
            lambda *args: {},
            [physics.EmissionComponent("fr", "fr221")],
            activity,
            activity,
            (4, 4, 4),
            total_activity_mbq=10,
        )


def test_run_multi_component_rejects_zero_mbq():
    activity = np.ones((2, 2, 2))
    with pytest.raises(ValueError, match="total_activity_mbq.*> 0"):
        physics.run_multi_component(
            lambda *args: {},
            [physics.EmissionComponent("fr", "fr221")],
            activity,
            activity,
            (4, 4, 4),
            total_activity_mbq=0,
        )


def test_configure_y90_moves_and_scales_the_source(connector, tmp_path, y90_brems):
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
    eb = y90_brems.eb.yields_per_decay.sum()
    ib = y90_brems.ib.yields_per_decay.sum()
    external_fraction = eb / (eb + ib)
    assert external_fraction == pytest.approx(0.7513385280, abs=1e-8)
    # Bone emits 1.62 times as many external photons as water.
    assert connector.config.get_value(25) == pytest.approx(
        2000 * (1 + external_fraction * 0.62), rel=0.02
    )


def test_configure_y90_source_map_and_activity_do_not_depend_on_windows(
    connector, tmp_path
):
    source = _point(15)
    density = np.ones((15,) * 3)
    windows = [
        ([75.0], [225.0]),
        ([50.0, 200.0], [100.0, 300.0]),
        ([300.0], [500.0]),
    ]
    source_maps = []
    index25_values = []
    window_files = []

    for lower, upper in windows:
        y90.configure_y90_simind(
            connector,
            source=source,
            density=density,
            voxel_size_mm=2.0,
            activity_mbq=100.0,
            time_per_projection_s=20.0,
            window_low_kev=lower,
            window_high_kev=upper,
        )
        source_maps.append((tmp_path / "test_src.smi").read_bytes())
        index25_values.append(connector.config.get_value(25))
        window_files.append((tmp_path / "test.win").read_text())

    assert source_maps[0] == source_maps[1] == source_maps[2]
    assert index25_values == pytest.approx([index25_values[0]] * len(windows))
    assert len(set(window_files)) == len(windows)
    assert window_files[1].splitlines() == ["50.0,100.0,0", "200.0,300.0,0"]
    assert window_files[2].splitlines() == ["300.0,500.0,0"]


@pytest.mark.parametrize(
    "lower, upper, message",
    [
        ([], [], "At least one energy window"),
        ([100.0], [50.0], "must be below"),
        ([0.0], [50.0], "greater than zero"),
        ([100.0, 200.0], [150.0], "same length"),
    ],
)
def test_configure_y90_rejects_invalid_windows_before_writing(
    connector, tmp_path, lower, upper, message
):
    original_index_25 = connector.config.get_value(25)
    original_index_1 = connector.config.get_value(1)

    with pytest.raises(ValueError, match=message):
        y90.configure_y90_simind(
            connector,
            source=_point(15),
            density=np.ones((15,) * 3),
            voxel_size_mm=2.0,
            activity_mbq=100.0,
            window_low_kev=lower,
            window_high_kev=upper,
        )

    assert connector.config.get_value(25) == original_index_25
    assert connector.config.get_value(1) == original_index_1
    assert connector.runtime_switches.switches == {}
    assert connector._phantom_mode is None
    assert not list(tmp_path.glob("test_*.smi"))
    assert not list(tmp_path.glob("test_*.dmi"))
    assert not list(tmp_path.glob("*.isd"))
    assert not (tmp_path / "test.win").exists()
