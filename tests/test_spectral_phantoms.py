import numpy as np
import pytest

from examples._spectral import (
    ROD_TC_FRACTIONS,
    assert_calibration_compatible,
    fit_spectral_response,
    parent_component_sums,
    reference_energy_kev,
    rods_phantom,
    spheres_phantom,
    tew_comparator,
    validate_response_holdout,
    window_component,
)


@pytest.mark.unit
def test_rods_have_exact_isotope_totals_and_disjoint_pure_regions():
    phantom = rods_phantom()
    masks = phantom.metadata["rod_masks"]
    assert len(masks) == 5
    for mask, tc_fraction in zip(masks, ROD_TC_FRACTIONS):
        assert np.isclose(phantom.tc_mbq_zyx[mask].sum(), 4.0 * tc_fraction)
        assert np.isclose(phantom.i_mbq_zyx[mask].sum(), 4.0 * (1.0 - tc_fraction))
    assert not np.any(phantom.tc_mbq_zyx[masks[0]])
    assert not np.any(phantom.i_mbq_zyx[masks[-1]])
    assert np.all(phantom.tc_mbq_zyx >= 0)
    assert np.all(phantom.i_mbq_zyx >= 0)
    assert np.isclose(phantom.total_activity_mbq, 20.0)
    for left, right in zip(masks, masks[1:]):
        assert not np.any(left & right)


@pytest.mark.unit
def test_spheres_are_asymmetric_and_have_expected_mixture_fractions():
    phantom = spheres_phantom(water=False)
    assert phantom.tc_mbq_zyx.shape == (48, 48, 48)
    assert np.all(phantom.density_g_cm3_zyx == 0)
    for mask, (tc_mbq, iodine_mbq) in zip(
        phantom.metadata["sphere_masks"], phantom.metadata["sphere_activity_mbq"]
    ):
        assert np.isclose(phantom.tc_mbq_zyx[mask].sum(), tc_mbq)
        assert np.isclose(phantom.i_mbq_zyx[mask].sum(), iodine_mbq)
    assert np.isclose(phantom.tc_mbq_zyx.sum(), 6.0)
    assert np.isclose(phantom.i_mbq_zyx.sum(), 6.0)


@pytest.mark.unit
def test_water_support_and_phantom_validation():
    water = rods_phantom(water=True)
    air = rods_phantom(water=False)
    assert np.count_nonzero(water.density_g_cm3_zyx) > 0
    assert not np.any(air.density_g_cm3_zyx)
    with pytest.raises(ValueError, match="nonnegative"):
        type(water)(-water.tc_mbq_zyx, water.i_mbq_zyx, water.density_g_cm3_zyx)


@pytest.mark.unit
def test_spectral_calibration_and_held_out_response():
    response = np.array([[0.8, 0.1], [0.2, 0.6], [0.0, 0.3]])
    model_sums = np.array([10.0, 20.0])
    primary_counts = response * model_sums[None, :]
    metadata = {
        "window_bounds_kev": [[119.4, 151.1], [151.1, 182.9], [182.9, 220.0]],
        "exposure_s": 10.0,
        "activity_units": "MBq/voxel",
        "count_units": "counts",
        "calibration_ids": ["tc-air-1", "i-air-1"],
    }
    calibration = fit_spectral_response(
        primary_counts,
        model_sums,
        window_labels=("low", "high", "upper"),
        isotope_labels=("tc99m", "i123"),
        calibration_metadata=metadata,
    )
    np.testing.assert_allclose(calibration.response, response)
    assert calibration.condition_number > 1
    model = np.arange(8.0).reshape(2, 2, 2)
    expected = np.tensordot(response, model, axes=(1, 0))
    heldout = validate_response_holdout(response, model, expected)
    np.testing.assert_allclose(heldout["predicted"], expected)
    np.testing.assert_allclose(heldout["relative_l2_residuals"], 0.0, atol=1e-14)
    candidate = {
        "window_bounds_kev": metadata["window_bounds_kev"],
        "exposure_s": 10.0,
        "activity_units": "MBq/voxel",
        "count_units": "counts",
        "camera": "Discovery670",
        "collimator": "ma-lehr",
        "geometry": "48x48x48@4mm,6 views",
    }
    assert_calibration_compatible(candidate, dict(candidate))
    with pytest.raises(ValueError, match="incompatible"):
        assert_calibration_compatible(candidate, {**candidate, "exposure_s": 20.0})


@pytest.mark.unit
def test_response_holdout_uses_relative_l2_instead_of_total_or_rms_scaling():
    response = np.array([1.0])
    model = np.array([[[3.0, 4.0]]])
    observed = np.array([[[3.0, 2.0]]])
    heldout = validate_response_holdout(response, model, observed)
    # ||[0, 2]||_2 / ||[3, 2]||_2, independent of detector pixel count.
    assert heldout["relative_l2_residuals"][0] == pytest.approx(2 / np.sqrt(13))


@pytest.mark.unit
def test_reference_energy_uses_line_and_weighted_continuum():
    from simind_python_connector.physics import EmissionSpectrum

    isotope = EmissionSpectrum(
        "i123",
        np.array([28.0, 159.0, 505.0]),
        np.array([0.25, 0.83, 0.002]),
        bin_width_kev=None,
    )
    assert reference_energy_kev(isotope) == 159.0
    continuum = EmissionSpectrum(
        "continuum",
        np.array([10.0, 20.0]),
        np.array([1.0, 3.0]),
        bin_width_kev=10.0,
    )
    assert reference_energy_kev(continuum) == 17.5


@pytest.mark.unit
def test_calibration_rejects_rank_loss_and_component_labels():
    with pytest.raises(ValueError, match="rank deficient"):
        fit_spectral_response(
            np.array([[2.0, 4.0], [1.0, 2.0]]),
            np.ones(2),
            window_labels=("low", "high"),
            isotope_labels=("tc99m", "i123"),
            calibration_metadata={
                "window_bounds_kev": [[120.0, 150.0], [151.0, 180.0]],
                "exposure_s": 10.0,
                "activity_units": "MBq/voxel",
                "count_units": "counts",
            },
        )
    outputs = {"tot_w1": np.ones((3, 4, 5)), "pri_w1": np.full((3, 4, 5), 0.8)}
    np.testing.assert_array_equal(window_component(outputs, 1), outputs["tot_w1"])
    np.testing.assert_array_equal(
        window_component(outputs, 1, kind="primary"), outputs["pri_w1"]
    )
    with pytest.raises(KeyError, match="sca_w1"):
        window_component(outputs, 1, kind="scatter")


@pytest.mark.unit
def test_parent_totals_keep_scatter_and_tew_is_a_separate_comparator():
    parent_a = {
        "tot_w1": np.full((2, 3, 4), 10.0),
        "pri_w1": np.full((2, 3, 4), 8.0),
        "sca_w1": np.full((2, 3, 4), 2.0),
        "tot_w2": np.full((2, 3, 4), 6.0),
        "pri_w2": np.full((2, 3, 4), 5.0),
        "sca_w2": np.full((2, 3, 4), 1.0),
        "tot_w3": np.full((2, 3, 4), 5.0),
        "pri_w3": np.full((2, 3, 4), 4.0),
        "sca_w3": np.full((2, 3, 4), 1.0),
    }
    parent_b = {key: value * 2 for key, value in parent_a.items()}
    sums = parent_component_sums({"tc99m": parent_a, "i123": parent_b}, 1)
    assert np.all(sums["parent_total"] == 30.0)
    assert np.all(sums["primary"] == 24.0)
    assert np.all(sums["scatter"] == 6.0)
    tew = tew_comparator(
        parent_a,
        lower_window=1,
        photopeak_window=2,
        upper_window=3,
        lower_width_kev=10,
        photopeak_width_kev=20,
        upper_width_kev=10,
    )
    assert np.all(tew["photopeak_parent_total"] == 6)
    assert np.all(tew["tew_scatter_estimate"] == 15)
    assert np.all(tew["tew_corrected"] == 0)
    assert tew["clipped_count_fraction"] == 1.5
