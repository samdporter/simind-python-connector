import numpy as np
import pytest

from simind_python_connector.recon.spectral import (
    backmix,
    em_reconstruct,
    mix,
    poisson_nll,
    response_diagnostics,
)


@pytest.mark.unit
def test_poisson_nll_zero_rate_boundary():
    assert poisson_nll([0.0, 2.0], [0.0, 1.0]) == pytest.approx(1.0)
    assert np.isinf(poisson_nll([1.0], [0.0]))


@pytest.mark.unit
def test_em_preserves_zero_voxel_boundary_and_rejects_zero_locked_isotope():
    response = np.eye(2)
    models = [lambda image: image, lambda image: image]
    adjoints = [lambda data: data, lambda data: data]
    estimates, _ = em_reconstruct(
        response,
        models,
        [[0.0, 2.0], [3.0, 1.0]],
        initial=[[0.0, 1.0], [1.0, 1.0]],
        adjoint_models=adjoints,
        iterations=2,
    )
    assert estimates[0][0] == 0.0
    with pytest.raises(ValueError, match="positive initial support"):
        em_reconstruct(
            response,
            models,
            [[1.0, 2.0], [3.0, 1.0]],
            initial=[[0.0, 0.0], [1.0, 1.0]],
            adjoint_models=adjoints,
            iterations=1,
        )


@pytest.mark.unit
def test_em_rejects_positive_measured_bin_without_predicted_support():
    with pytest.raises(ValueError, match="positive measured bins"):
        em_reconstruct(
            [[1.0]],
            [lambda image: np.zeros_like(image)],
            [[1.0, 0.0]],
            initial=[[1.0, 1.0]],
            adjoint_models=[lambda data: data],
            iterations=1,
        )


@pytest.mark.unit
def test_scatter_refresh_continues_with_an_exactly_zeroed_isotope():
    from simind_python_connector.recon.spectral import iterative_scatter_em

    refreshed_images = []

    def simulate_scatter(images):
        refreshed_images.extend(image.copy() for image in images)
        return np.zeros((2, 2))

    _, _, updates = iterative_scatter_em(
        np.eye(2),
        [lambda image: image, lambda image: image],
        [[0.0, 0.0], [1.0, 1.0]],
        [np.ones(2), np.ones(2)],
        simulate_scatter,
        [lambda data: data, lambda data: data],
        iterations=2,
        refresh_iterations=(1,),
    )
    np.testing.assert_array_equal(refreshed_images[0], np.zeros(2))
    assert "restarted_isotopes" not in updates[0]


@pytest.mark.unit
def test_rectangular_response_and_adjoint():
    m = np.array([[0.8, 0.1], [0.2, 0.6], [0.0, 0.3]])
    x = np.array([[3.0, 0.0], [0.0, 2.0]])
    y = np.arange(6.0).reshape(3, 2)
    np.testing.assert_allclose(mix(m, x), [[2.4, 0.2], [0.6, 1.2], [0.0, 0.6]])
    np.testing.assert_allclose(np.vdot(mix(m, x), y), np.vdot(x, backmix(m, y)))


@pytest.mark.unit
def test_arbitrary_detector_dimensions_and_zero_counts():
    m = np.array([[1.0, 0.1], [0.2, 1.0]])
    p = np.ones((2, 2, 3, 4))
    assert mix(m, p).shape == (2, 2, 3, 4)
    assert backmix(m, np.zeros((2, 2, 3, 4))).shape == p.shape


@pytest.mark.unit
def test_response_diagnostics_and_rejects_rank_loss_or_bad_weights():
    result = response_diagnostics([[1, 0], [0, 1], [0.2, 0.3]])
    assert result["condition_number"] >= 1
    with pytest.raises(ValueError, match="full column rank"):
        response_diagnostics([[1, 1], [2, 2]])
    with pytest.raises(ValueError, match="nonnegative"):
        mix([[1, -1]], np.ones((2, 3)))
    with pytest.raises(ValueError, match="isotope axis"):
        mix(np.eye(2), np.ones((3, 4)))


@pytest.mark.unit
def test_identity_em_recovers_images_with_fixed_background():
    response = np.eye(2)
    truth = [np.array([2.0, 5.0, 1.0]), np.array([4.0, 1.0, 3.0])]
    scatter = np.array([[0.5, 1.0, 0.2], [0.2, 0.3, 0.8]])
    measured = np.stack(truth) + scatter
    images, history = em_reconstruct(
        response,
        [lambda x: x, lambda x: x],
        measured,
        scatter,
        [np.ones(3), np.ones(3)],
        [lambda y: y, lambda y: y],
        iterations=100,
    )
    for estimate, expected in zip(images, truth):
        assert np.linalg.norm(estimate - expected) / np.linalg.norm(expected) < 1e-5
    assert np.all(np.diff(history) <= 1e-10)


@pytest.mark.unit
def test_ppgd_has_descent_on_identity_problem():
    from simind_python_connector.recon.spectral import ppgd_reconstruct

    response = np.eye(2)
    measured = np.array([[3.0, 1.0], [2.0, 4.0]])
    images, history = ppgd_reconstruct(
        response,
        [lambda x: x, lambda x: x],
        measured,
        initial=[np.full(2, 0.5), np.full(2, 0.5)],
        adjoint_models=[lambda y: y, lambda y: y],
        iterations=30,
    )
    assert all(np.all(image >= 0) for image in images)
    for estimate, expected in zip(images, measured):
        np.testing.assert_allclose(estimate, expected, rtol=1e-12)
    assert all(
        next_value <= value + 1e-10 for value, next_value in zip(history, history[1:])
    )


@pytest.mark.unit
def test_iterative_scatter_updates_at_schedule_and_blends_later_estimates():
    from simind_python_connector.recon.spectral import iterative_scatter_em

    calls = []

    def fake_simulator(images):
        calls.append([image.copy() for image in images])
        value = float(len(calls))
        return np.array([[value, value + 0.1], [value + 0.2, value + 0.3]])

    images, history, updates = iterative_scatter_em(
        np.eye(2),
        [lambda x: x, lambda x: x],
        np.full((2, 2), 10.0),
        [np.ones(2), np.ones(2)],
        fake_simulator,
        [lambda y: y, lambda y: y],
        iterations=16,
        refresh_iterations=(5, 10, 15),
    )
    assert [record["iteration"] for record in updates] == [5, 10, 15]
    assert len(calls) == 3
    assert calls[0][0][0] > 1.0
    np.testing.assert_allclose(updates[0]["scatter"], [[1.0, 1.1], [1.2, 1.3]])
    np.testing.assert_allclose(updates[1]["scatter"], [[1.5, 1.6], [1.7, 1.8]])
    np.testing.assert_allclose(updates[2]["scatter"], [[2.25, 2.35], [2.45, 2.55]])
    assert len(history) == 20
    assert all(
        {
            "objective_before",
            "objective_after",
            "scatter_change_fraction",
            "image_change_fraction",
        }
        <= update.keys()
        for update in updates
    )
    assert all(np.all(np.isfinite(image)) for image in images)
    assert all(update["scatter_change_fraction"] <= 1.0 for update in updates)


@pytest.mark.unit
def test_ppgd_recovers_overlapping_windows_with_fixed_spectral_mix():
    from simind_python_connector.recon.spectral import ppgd_reconstruct

    response = np.array([[0.8, 0.1], [0.2, 0.6], [0.1, 0.3]])
    truth = [np.array([3.0, 1.0]), np.array([2.0, 4.0])]
    measured = mix(response, np.stack(truth))
    estimates, history = ppgd_reconstruct(
        response,
        [lambda x: x, lambda x: x],
        measured,
        initial=[np.ones(2), np.ones(2)],
        adjoint_models=[lambda y: y, lambda y: y],
        iterations=1000,
        tolerance=1e-12,
    )
    for estimate, expected in zip(estimates, truth):
        assert np.linalg.norm(estimate - expected) / np.linalg.norm(expected) < 1e-5
    assert all(
        next_value <= value + 1e-10 for value, next_value in zip(history, history[1:])
    )
