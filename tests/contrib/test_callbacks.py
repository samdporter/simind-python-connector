"""Tests for MultiWindowScatterCallback and DualWindowCallback."""

from __future__ import annotations

import types

import numpy as np
import pytest

from simind_python_connector.contrib import (
    DualWindowCallback,
    MultiWindowScatterCallback,
)
from simind_python_connector.recon.cil import SubsetObjectives
from simind_python_connector.recon.updates import UpdateSchedule
from tests.recon.fakes import FakeData


class _FakeKL:
    def __init__(self, b, eta):
        self.b = b
        self.eta = eta


@pytest.fixture
def fake_subset_dependencies(monkeypatch):
    from simind_python_connector.recon import cil as cil_module

    schemes: list[str] = []
    acquisition_data = types.SimpleNamespace(set_storage_scheme=schemes.append)
    monkeypatch.setattr(
        cil_module, "_subset_additive_dependencies", lambda: (acquisition_data, _FakeKL)
    )
    return schemes


def _make_objectives(n_subsets: int = 2, shape: tuple[int, ...] = (2, 4, 3)):
    views_per = np.array_split(np.arange(shape[1]), n_subsets)
    return SubsetObjectives(
        functions=[
            types.SimpleNamespace(function=_FakeKL(None, None)) for _ in views_per
        ],
        data=[FakeData(np.ones((shape[0], len(v), shape[2]))) for v in views_per],
        view_indices=[v.tolist() for v in views_per],
        linear_models=[None for _ in views_per],
    )


@pytest.mark.unit
def test_single_window_callback_dict_simulate_scaling_damping_and_floor(
    fake_subset_dependencies,
) -> None:
    shape = (2, 4, 3)
    obj = _make_objectives(n_subsets=2, shape=shape)
    measured = FakeData(np.full(shape, 10.0))  # sum = 240
    initial_add = FakeData(np.full(shape, 2.0))
    seen_images: list[np.ndarray] = []
    mask = np.ones((2, 2, 2), dtype=bool)
    mask[0, :, :] = False

    def simulate(est_image: FakeData):
        seen_images.append(est_image.as_array().copy())
        # tot_w1 sum = 120 -> scale = 240 / 120 = 2.0
        tot = FakeData(np.full(shape, 5.0))
        # Negative values test eta_floor clamp in subset objectives
        sca_arr = np.full(shape, 1.0)
        sca_arr[0, 0, 0] = -10.0
        return {"tot_w1": tot, "sca_w1": FakeData(sca_arr)}

    hook_calls: list[tuple[int, float]] = []
    cb = MultiWindowScatterCallback(
        obj,
        measured,
        initial_add,
        simulate,
        schedule=(2, 5),
        damping=0.5,
        smoothing_fwhm_bins=None,
        eta_floor=1e-4,
        mask=mask,
        on_update=lambda alg, rec: hook_calls.append((alg.iteration, rec["sf_w1"])),
    )
    assert cb.verbose == 0

    block_f = types.SimpleNamespace(
        functions=tuple(fn.function for fn in obj.functions)
    )
    sol = FakeData(np.full((2, 2, 2), 3.0))
    sol.as_array()[1, 0, 0] = -5.0  # clamped to 0 before mask
    alg = types.SimpleNamespace(iteration=1, solution=sol, f=block_f)

    cb(alg)
    assert cb.calls == 0
    assert cb.updates == []

    alg.iteration = 2
    cb(alg)
    assert cb.calls == 1
    assert len(seen_images) == 1
    assert np.all(seen_images[0][0, :, :] == 0.0)
    assert seen_images[0][1, 0, 0] == 0.0
    assert seen_images[0][1, 1, 1] == 3.0

    # Check blended values: (1 - 0.5) * 2.0 + 0.5 * (sca * 2.0)
    # At [0,0,0]: 0.5 * 2.0 + 0.5 * (-20.0) = -9.0 -> clamped in subset to 1e-4
    # Elsewhere: 0.5 * 2.0 + 0.5 * 2.0 = 2.0
    eta0 = obj.functions[0].function.eta.as_array()
    assert eta0[0, 0, 0] == pytest.approx(1e-4)
    assert eta0[1, 0, 1] == pytest.approx(2.0)
    assert block_f.functions == tuple(fn.function for fn in obj.functions)
    assert len(cb.updates) == 1
    assert cb.updates[0]["iteration"] == 2
    assert cb.updates[0]["scale_w1"] == pytest.approx(2.0)
    assert len(hook_calls) == 1


@pytest.mark.unit
def test_dual_window_callback_sequence_simulate_smoothing_and_schedule(
    fake_subset_dependencies,
) -> None:
    shape = (3, 4, 5)
    sub1 = _make_objectives(n_subsets=2, shape=shape)
    sub2 = _make_objectives(n_subsets=2, shape=shape)
    meas1 = FakeData(np.full(shape, 4.0))
    meas2 = FakeData(np.full(shape, 8.0))
    init1 = FakeData(np.zeros(shape))
    init2 = FakeData(np.zeros(shape))

    def simulate(_est):
        tot1 = FakeData(np.full(shape, 2.0))
        sca1 = FakeData(np.full(shape, 0.5))
        tot2 = FakeData(np.full(shape, 4.0))
        sca2 = FakeData(np.full(shape, 1.0))
        return [(tot1, sca1), (tot2, sca2)]

    cb = DualWindowCallback(
        [sub1, sub2],
        [meas1, meas2],
        [init1, init2],
        simulate,
        schedule=UpdateSchedule(every=3, first=3, stop_at=6),
        damping=1.0,
        smoothing_fwhm_bins=3.0,
        smooth_across_views=True,
    )
    assert cb.windows == (1, 2)

    block_f = types.SimpleNamespace(
        functions=tuple(fn.function for fn in sub1.functions + sub2.functions)
    )
    alg = types.SimpleNamespace(
        iteration=0, solution=FakeData(np.ones((2, 2, 2))), f=block_f
    )
    cb(alg)
    assert cb.calls == 0

    alg.iteration = 3
    cb(alg)
    assert cb.calls == 1
    assert len(cb.updates) == 1
    rec = cb.updates[0]
    assert rec["sf_w1"] == pytest.approx(0.25)
    assert rec["sf_w2"] == pytest.approx(0.25)
    assert rec["scale_w1"] == pytest.approx(2.0)
    assert rec["scale_w2"] == pytest.approx(2.0)
    # Constant field remains constant after count-preserving Gaussian smoothing
    np.testing.assert_allclose(
        sub1.functions[0].function.eta.as_array(), 1.0, rtol=1e-5
    )
    np.testing.assert_allclose(
        sub2.functions[1].function.eta.as_array(), 2.0, rtol=1e-5
    )
    assert block_f.functions == tuple(
        fn.function for fn in sub1.functions + sub2.functions
    )

    alg.iteration = 6  # stop_at=6 excludes 6
    cb(alg)
    assert cb.calls == 1


@pytest.mark.unit
def test_callback_calls_refresh_stochastic_state_and_validates_inputs(
    fake_subset_dependencies, monkeypatch
) -> None:
    from simind_python_connector.recon import cil as cil_module

    shape = (2, 2, 2)
    obj = _make_objectives(n_subsets=1, shape=shape)
    meas = FakeData(np.ones(shape))
    init = FakeData(np.zeros(shape))

    refreshed: list[tuple[object, object]] = []
    monkeypatch.setattr(
        cil_module, "refresh_stochastic_state", lambda f, x: refreshed.append((f, x))
    )

    sum_f = types.SimpleNamespace(functions=tuple(obj.functions))
    sol = FakeData(np.ones((2, 2, 2)))
    alg = types.SimpleNamespace(iteration=1, solution=sol, f=sum_f)

    cb = MultiWindowScatterCallback(
        obj,
        meas,
        init,
        lambda _x: {
            "tot_w1": FakeData(np.ones(shape)),
            "sca_w1": FakeData(np.ones(shape)),
        },
        schedule=(1,),
        smoothing_fwhm_bins=None,
    )
    cb(alg)
    assert refreshed == [(sum_f, sol)]
    # SumFunction.functions was NOT overwritten with inner KL functions
    assert sum_f.functions[0] is obj.functions[0]

    with pytest.raises(ValueError, match="damping"):
        MultiWindowScatterCallback(obj, meas, init, lambda _x: {}, damping=0.0)
    with pytest.raises(ValueError, match="smoothing_fwhm_bins"):
        MultiWindowScatterCallback(
            obj, meas, init, lambda _x: {}, smoothing_fwhm_bins=-1.0
        )
    with pytest.raises(ValueError, match="eta_floor"):
        MultiWindowScatterCallback(obj, meas, init, lambda _x: {}, eta_floor=0.0)
    with pytest.raises(ValueError, match="DualWindowCallback requires 2 windows"):
        DualWindowCallback([obj], [meas], [init], lambda _x: {}, windows=(1,))


@pytest.mark.requires_cil
@pytest.mark.requires_sirf
def test_dual_window_callback_updates_real_cil_block_function(tmp_path) -> None:
    import sirf.STIR as sirf
    from cil.optimisation.functions import BlockFunction, KullbackLeibler

    from simind_python_connector.builders import STIRSPECTAcquisitionDataBuilder
    from simind_python_connector.recon.cil import build_subset_objectives

    sirf.AcquisitionData.set_storage_scheme("memory")
    template = STIRSPECTAcquisitionDataBuilder(
        header_overrides={
            "!matrix size [1]": "8",
            "!matrix size [2]": "8",
            "!number of projections": "4",
            "scaling factor (mm/pixel) [1]": "4",
            "scaling factor (mm/pixel) [2]": "4",
            "!direction of rotation": "CW",
            "start angle": "180",
            "Radius": "200",
        },
        backend="sirf",
    ).build(output_path=tmp_path / "template")
    meas1 = template.get_uniform_copy(10.0)
    meas2 = template.get_uniform_copy(20.0)
    init_add1 = template.get_uniform_copy(1.0)
    init_add2 = template.get_uniform_copy(2.0)
    img = sirf.ImageData()
    img.initialise(dim=(8, 8, 8), vsize=(4.0, 4.0, 4.0))
    img.fill(1.0)

    def _acq_factory():
        m = sirf.AcquisitionModelUsingMatrix()
        mat = sirf.SPECTUBMatrix()
        m.set_matrix(mat)
        return m

    sub1 = build_subset_objectives(meas1, init_add1, _acq_factory, 2, img)
    sub2 = build_subset_objectives(meas2, init_add2, _acq_factory, 2, img)
    block_f = BlockFunction(
        *(
            [fn.function for fn in sub1.functions]
            + [fn.function for fn in sub2.functions]
        )
    )
    alg = types.SimpleNamespace(iteration=2, solution=img, f=block_f)

    cb = DualWindowCallback(
        [sub1, sub2],
        [meas1, meas2],
        [init_add1, init_add2],
        lambda _x: {
            "tot_w1": template.get_uniform_copy(5.0),
            "sca_w1": template.get_uniform_copy(1.0),
            "tot_w2": template.get_uniform_copy(10.0),
            "sca_w2": template.get_uniform_copy(2.0),
        },
        schedule=(2,),
        damping=1.0,
    )
    cb(alg)
    assert len(cb.updates) == 1
    assert all(isinstance(fn, KullbackLeibler) for fn in block_f.functions)
    assert block_f.functions[0] is sub1.functions[0].function
    assert block_f.functions[-1] is sub2.functions[-1].function
