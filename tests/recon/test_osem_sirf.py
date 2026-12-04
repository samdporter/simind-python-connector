import numpy as np
import pytest

from tests.recon.fakes import FixedCorrection


@pytest.mark.requires_sirf
def test_run_osem_with_corrections_sets_each_additive_term(sirf_scene, monkeypatch):
    import sirf.STIR as sirf

    from simind_python_connector.recon.osem import run_osem_with_corrections
    from simind_python_connector.recon.updates import AdditiveUpdater, UpdateSchedule

    measured, image, make_model = sirf_scene
    fixed = measured * 0.1 + 0.5
    correction = FixedCorrection(fixed)
    updater = AdditiveUpdater(
        correction,
        UpdateSchedule(every=1),
        measured.get_uniform_copy(0),
        floor=1e-3,
    )
    models = []
    seen = []

    def recording_model_factory():
        model = make_model()
        models.append(model)
        set_additive_term = model.set_additive_term

        def spy(term):
            seen.append((model, term.as_array().copy()))
            set_additive_term(term)

        model.set_additive_term = spy
        return model

    initial = image.get_uniform_copy(1.0)
    objectives = []
    objective_models = []
    make_objective = sirf.make_Poisson_loglikelihood

    def recording_make_objective(data):
        objective = make_objective(data)
        objectives.append(objective)
        set_acquisition_model = objective.set_acquisition_model

        def recording_set_acquisition_model(model):
            objective_models.append(model)
            set_acquisition_model(model)

        objective.set_acquisition_model = recording_set_acquisition_model
        return objective

    monkeypatch.setattr(sirf, "make_Poisson_loglikelihood", recording_make_objective)
    num_updates = 1
    result = run_osem_with_corrections(
        measured,
        recording_model_factory,
        initial,
        updater,
        num_subsets=3,
        subiterations_per_update=3,
        num_updates=num_updates,
    )

    expected_passes = num_updates + 1
    assert len(models) == expected_passes
    assert len(objectives) == expected_passes
    assert len(objective_models) == expected_passes
    assert len(seen) == expected_passes
    assert len({id(model) for model in models}) == expected_passes
    assert len({id(objective) for objective in objectives}) == expected_passes
    for model, objective_model, (additive_model, _) in zip(
        models, objective_models, seen
    ):
        assert objective_model is model
        assert additive_model is model
    np.testing.assert_allclose(seen[0][1], 1e-3)
    np.testing.assert_allclose(seen[1][1], fixed.maximum(1e-3).as_array())
    assert correction.calls == num_updates
    assert [record.iteration for record in updater.history] == [3]
    assert np.isfinite(result.as_array()).all() and result.as_array().max() > 0
    np.testing.assert_array_equal(initial.as_array(), 1.0)


@pytest.mark.requires_sirf
def test_run_osem_with_corrections_disables_intermediate_images(
    sirf_scene, monkeypatch
):
    """Every pass must stop STIR writing per-subiteration images to disk."""
    import sirf.STIR as sirf

    from simind_python_connector.recon.osem import run_osem_with_corrections
    from simind_python_connector.recon.updates import AdditiveUpdater, UpdateSchedule

    measured, image, make_model = sirf_scene
    created = []
    base = sirf.OSMAPOSLReconstructor

    class RecordingReconstructor(base):
        def __init__(self):
            super().__init__()
            self.output_disabled = False
            created.append(self)

        def disable_output(self):
            self.output_disabled = True
            return base.disable_output(self)

    monkeypatch.setattr(sirf, "OSMAPOSLReconstructor", RecordingReconstructor)
    zero = measured.get_uniform_copy(0)
    updater = AdditiveUpdater(FixedCorrection(zero), UpdateSchedule(every=1), zero)
    run_osem_with_corrections(
        measured,
        make_model,
        image.get_uniform_copy(1.0),
        updater,
        num_subsets=1,
        subiterations_per_update=1,
        num_updates=0,
    )
    assert created
    assert all(reconstructor.output_disabled for reconstructor in created)


@pytest.mark.requires_sirf
def test_run_osem_with_corrections_rejects_non_multiple_subiterations(sirf_scene):
    from simind_python_connector.recon.osem import run_osem_with_corrections
    from simind_python_connector.recon.updates import AdditiveUpdater, UpdateSchedule

    measured, image, _ = sirf_scene
    fixed = measured * 0.1 + 0.5
    updater = AdditiveUpdater(
        FixedCorrection(fixed),
        UpdateSchedule(every=1),
        measured.get_uniform_copy(0),
    )

    def make_model():
        raise AssertionError("model factory called")

    with pytest.raises(ValueError, match="multiple of"):
        run_osem_with_corrections(
            measured,
            make_model,
            image.get_uniform_copy(1.0),
            updater,
            num_subsets=5,
            subiterations_per_update=3,
            num_updates=1,
        )


@pytest.mark.unit
@pytest.mark.parametrize(
    "num_subsets, subiterations_per_update, num_updates",
    [
        (0, 2, 0),
        (-2, 4, 0),
        (2, 0, 0),
        (2, -2, 0),
        (2, 2, -1),
    ],
)
def test_run_osem_with_corrections_validates_counts(
    num_subsets, subiterations_per_update, num_updates
):
    from simind_python_connector.recon.osem import run_osem_with_corrections

    with pytest.raises(ValueError):
        run_osem_with_corrections(
            None,
            lambda: None,
            None,
            None,
            num_subsets=num_subsets,
            subiterations_per_update=subiterations_per_update,
            num_updates=num_updates,
        )
