"""Evaluation helpers and dependency-gated end-to-end spectral example."""

import numpy as np
import pytest

from examples._spectral_evaluation import (
    activity_metrics,
    cached_simulation,
    scatter_refresh_seed,
    simind_to_sirf_projection,
    sirf_to_simind_projection,
    validate_reconstruction,
)


@pytest.mark.unit
def test_activity_metrics_reports_bias_fraction_and_pure_region_leakage():
    truth_tc = np.array([[[1.0, 0.0, 0.5]]])
    truth_i = np.array([[[0.0, 1.0, 0.5]]])
    estimate_tc = np.array([[[0.9, 0.1, 0.6]]])
    estimate_i = np.array([[[0.1, 0.9, 0.4]]])
    metrics = activity_metrics(
        estimate_tc,
        estimate_i,
        truth_tc,
        truth_i,
        masks={"tc_pure": np.array([[[True, False, False]]])},
    )
    assert metrics["tc_activity_bias_fraction"] == pytest.approx(1 / 15)
    assert metrics["iodine_activity_bias_fraction"] == pytest.approx(-1 / 15)
    assert metrics["tc_pure_tc_fraction_error"] == pytest.approx(-0.1)
    assert metrics["tc_pure_iodine_leakage_fraction"] == pytest.approx(0.1)


@pytest.mark.unit
def test_validate_reconstruction_checks_two_finite_nonnegative_original_grid_images():
    validate_reconstruction([np.ones((2, 3, 4)), np.zeros((2, 3, 4))], (2, 3, 4))
    with pytest.raises(ValueError, match="one reconstructed"):
        validate_reconstruction([np.ones((2, 3, 4))], (2, 3, 4))
    with pytest.raises(ValueError, match="original image grid"):
        validate_reconstruction([np.ones((2, 3, 4)), np.ones((2, 3, 3))], (2, 3, 4))
    with pytest.raises(ValueError, match="finite and nonnegative"):
        validate_reconstruction([np.ones((2, 3, 4)), -np.ones((2, 3, 4))], (2, 3, 4))


@pytest.mark.unit
def test_sirf_simind_projection_axis_roundtrip_uses_unequal_dimensions():
    projections = np.arange(5 * 3 * 7).reshape(5, 3, 7)
    sirf = simind_to_sirf_projection(projections)
    assert sirf.shape == (1, 3, 5, 7)
    np.testing.assert_array_equal(sirf_to_simind_projection(sirf), projections)


@pytest.mark.unit
def test_cached_simulation_reuses_static_expectation_once():
    cache = {}
    calls = []

    def simulate():
        calls.append("SIMIND")
        return {"tot_w1": np.array([2.0, 3.0])}

    first = cached_simulation(cache, "rods:60:parent:tc", simulate)
    second = cached_simulation(cache, "rods:60:parent:tc", simulate)
    assert calls == ["SIMIND"]
    np.testing.assert_array_equal(first["tot_w1"], second["tot_w1"])


@pytest.mark.unit
def test_mixed_four_window_tew_uses_the_matching_asymmetric_windows():
    from examples._spectral import tew_comparator, tew_window_widths

    # Unequal window shapes/levels catch swapped or isolated-parent inputs.
    mixed = {
        "tot_w1": np.array([[10.0, 30.0]]),
        "tot_w2": np.array([[40.0, 10.0]]),
        "tot_w3": np.array([[15.0, 50.0]]),
        "tot_w4": np.array([[20.0, 25.0]]),
    }
    bounds = ((100.0, 126.0), (126.0, 154.0), (154.0, 180.0), (180.0, 206.0))
    tc_widths = tew_window_widths(
        bounds, lower_window=1, photopeak_window=2, upper_window=3
    )
    iodine_widths = tew_window_widths(
        bounds, lower_window=2, photopeak_window=3, upper_window=4
    )
    assert tc_widths == (26.0, 28.0, 26.0)
    assert iodine_widths == (28.0, 26.0, 26.0)
    tc = tew_comparator(
        mixed,
        lower_window=1,
        photopeak_window=2,
        upper_window=3,
        lower_width_kev=tc_widths[0],
        photopeak_width_kev=tc_widths[1],
        upper_width_kev=tc_widths[2],
    )
    iodine = tew_comparator(
        mixed,
        lower_window=2,
        photopeak_window=3,
        upper_window=4,
        lower_width_kev=iodine_widths[0],
        photopeak_width_kev=iodine_widths[1],
        upper_width_kev=iodine_widths[2],
    )
    np.testing.assert_array_equal(tc["photopeak_parent_total"], mixed["tot_w2"])
    np.testing.assert_array_equal(iodine["photopeak_parent_total"], mixed["tot_w3"])
    np.testing.assert_allclose(
        tc["tew_scatter_estimate"],
        28.0 * mixed["tot_w1"] / 52.0 + 28.0 * mixed["tot_w3"] / 52.0,
    )
    np.testing.assert_allclose(
        iodine["tew_scatter_estimate"],
        26.0 * mixed["tot_w2"] / 56.0 + 26.0 * mixed["tot_w4"] / 52.0,
    )


@pytest.mark.unit
def test_mixed_parent_components_sum_actual_water_parent_outputs():
    from examples._spectral import parent_component_sums

    tc = {
        "tot_w1": np.array([[11.0, 7.0]]),
        "pri_w1": np.array([[8.0, 5.0]]),
        "sca_w1": np.array([[3.0, 2.0]]),
    }
    iodine = {
        "tot_w1": np.array([[4.0, 9.0]]),
        "pri_w1": np.array([[3.0, 6.0]]),
        "sca_w1": np.array([[1.0, 3.0]]),
    }
    mixed = parent_component_sums({"tc99m": tc, "i123": iodine}, 1)
    np.testing.assert_array_equal(mixed["parent_total"], [[15.0, 16.0]])
    np.testing.assert_array_equal(mixed["primary"], [[11.0, 11.0]])
    np.testing.assert_array_equal(mixed["scatter"], [[4.0, 5.0]])
    np.testing.assert_array_equal(
        mixed["primary"] + mixed["scatter"], mixed["parent_total"]
    )


@pytest.mark.unit
def test_spectral_window_scatter_orders_are_applied(tmp_path):
    from examples._spectral import configure_spectral_windows, discrete_line

    class Connector:
        def __init__(self):
            self.windows = None
            self.config_values = []
            self.output_dir = tmp_path

        def add_runtime_switch(self, *_args):
            pass

        def add_config_value(self, *args):
            self.config_values.append(args)

        def set_energy_windows(self, lower, upper, orders):
            self.windows = (lower, upper, orders)

    connector = Connector()
    configure_spectral_windows(
        connector,
        discrete_line("i123_test", 159.0),
        ((100.0, 126.0), (126.0, 154.0)),
        scatter_orders=(1, 2),
    )
    assert connector.windows == ([100.0, 126.0], [126.0, 154.0], [1, 2])
    assert connector.config_values[-1] == (1, -159.0)


@pytest.mark.unit
def test_scatter_refresh_seeds_are_unique_across_ten_repeats_and_bounded():
    refresh_seeds = {
        scatter_refresh_seed(42, repeat, refresh, isotope)
        for repeat in range(10)
        for refresh in range(3)
        for isotope in range(2)
    }
    assert len(refresh_seeds) == 60
    assert min(refresh_seeds) == 142
    assert max(refresh_seeds) == 201
    static_seeds = {
        42 + repeat + offset + isotope
        for repeat in range(10)
        for offset in (0, 20, 40, 60, 80)
        for isotope in range(2)
    }
    assert refresh_seeds.isdisjoint(static_seeds)


@pytest.mark.requires_sirf
def test_sirf_uncached_projector_adjoint_is_numerically_correct(tmp_path):
    import sirf.STIR as sirf

    from examples.cil.plot_16_spectral_unmixing import _sirf_operators
    from simind_python_connector.builders import STIRSPECTAcquisitionDataBuilder

    sirf.AcquisitionData.set_storage_scheme("memory")
    template = STIRSPECTAcquisitionDataBuilder(
        header_overrides={
            "!matrix size [1]": "8",
            "!matrix size [2]": "8",
            "!number of projections": "6",
            "scaling factor (mm/pixel) [1]": "4",
            "scaling factor (mm/pixel) [2]": "4",
            "!direction of rotation": "CW",
            "start angle": "180",
            "Radius": "200",
        },
        backend="sirf",
    ).build(output_path=tmp_path / "template")
    shape = (8, 8, 8)
    attenuation = np.zeros(shape)
    rng = np.random.default_rng(314159)
    image = rng.normal(size=shape)
    projection = rng.normal(size=(6, 8, 8))
    _, forward, adjoint, _ = _sirf_operators(
        tmp_path / "uncached", template, [attenuation, attenuation], shape
    )
    for direct, back in zip(forward, adjoint):
        lhs = float(np.vdot(direct(image), projection))
        rhs = float(np.vdot(image, back(projection)))
        assert lhs == pytest.approx(rhs, rel=1e-5, abs=1e-5)


@pytest.mark.requires_simind
@pytest.mark.requires_sirf
@pytest.mark.requires_cil
@pytest.mark.integration
def test_spectral_gallery_smoke(tmp_path, monkeypatch):
    """Exercise the actual CLI when SIMIND, SIRF and CIL are installed."""
    from examples.cil.plot_16_spectral_unmixing import main

    monkeypatch.setenv("SIMIND_EXAMPLES_OUTPUT", str(tmp_path))
    run_dir = main(["--smoke", "--phantom", "rods", "--scatter", "all", "--seed", "42"])
    assert (run_dir / "configuration.json").is_file()
    assert (run_dir / "metrics.csv").is_file()
    assert any(run_dir.glob("*.png"))
    assert not (run_dir / "matched_reconstruction_sphere_slices.png").exists()
