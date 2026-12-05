import re
import sys
import types

import numpy as np
import pytest

from tests.recon.fakes import FakeData


@pytest.mark.requires_cil
def test_build_subset_objectives_rejects_random_partitions():
    from simind_python_connector.recon.cil import build_subset_objectives

    with pytest.raises(ValueError, match="'staggered' or 'sequential'"):
        build_subset_objectives(None, None, None, 2, None, mode="random")


@pytest.mark.requires_cil
def test_refresh_recurses_into_sums_and_refreshes_svrg():
    from cil.optimisation.functions import SumFunction, SVRGFunction, ZeroFunction

    from simind_python_connector.recon.cil import refresh_stochastic_state

    class _RecordingSVRG(SVRGFunction):
        def __init__(self):  # skip CIL's set-up
            self.points = []

        def _update_full_gradient_and_return(self, x, out=None):
            self.points.append(x)

    svrg = _RecordingSVRG()
    refresh_stochastic_state(SumFunction(svrg, ZeroFunction()), "x")
    assert svrg.points == ["x"]


@pytest.mark.requires_cil
def test_refresh_without_the_private_svrg_method_names_the_cil_version():
    import cil
    from cil.optimisation.functions import SVRGFunction

    from simind_python_connector.recon.cil import refresh_stochastic_state

    class _NoRefresh(SVRGFunction):
        _update_full_gradient_and_return = None

        def __init__(self):
            pass

    with pytest.raises(NotImplementedError, match=re.escape(cil.__version__)):
        refresh_stochastic_state(_NoRefresh(), "x")


@pytest.mark.requires_cil
@pytest.mark.requires_sirf
def test_set_subset_additive_clamps_to_eta_floor(monkeypatch):
    from simind_python_connector.recon.cil import SubsetObjectives, set_subset_additive

    class _FakeKL:
        def __init__(self, b, eta):
            self.b = b
            self.eta = eta

    fake_sirf_stir = types.ModuleType("sirf.STIR")
    fake_sirf_stir.AcquisitionData = types.SimpleNamespace(
        set_storage_scheme=lambda scheme: None
    )
    fake_sirf = types.ModuleType("sirf")
    fake_sirf.STIR = fake_sirf_stir
    fake_cil_functions = types.ModuleType("cil.optimisation.functions")
    fake_cil_functions.KullbackLeibler = _FakeKL

    for name, mod in (
        ("sirf", fake_sirf),
        ("sirf.STIR", fake_sirf_stir),
        ("cil", types.ModuleType("cil")),
        ("cil.optimisation", types.ModuleType("cil.optimisation")),
        ("cil.optimisation.functions", fake_cil_functions),
    ):
        monkeypatch.setitem(sys.modules, name, mod)

    data = [FakeData(np.ones((1, 1, 3)))]
    objectives = SubsetObjectives(
        functions=[types.SimpleNamespace(function=None)],
        data=data,
        view_indices=[[0]],
        linear_models=[None],
    )
    additive = FakeData([[[-1.0, 0.0, 0.5]]])

    set_subset_additive(objectives, additive)
    np.testing.assert_allclose(
        objectives.functions[0].function.eta.as_array(), [[[1e-5, 1e-5, 0.5]]]
    )

    set_subset_additive(objectives, additive, eta_floor=0.25)
    np.testing.assert_allclose(
        objectives.functions[0].function.eta.as_array(), [[[0.25, 0.25, 0.5]]]
    )


@pytest.mark.unit
def test_linear_model_operator_reports_is_linear():
    from simind_python_connector.recon.cil import _LinearModelOperator

    operator = _LinearModelOperator(object())
    assert operator.is_linear() is True


@pytest.mark.unit
def test_set_subset_additive_updates_block_function_and_checks_length(monkeypatch):
    from simind_python_connector.recon.cil import SubsetObjectives, set_subset_additive

    class _FakeKL:
        def __init__(self, b, eta):
            self.b = b
            self.eta = eta

    fake_sirf_stir = types.ModuleType("sirf.STIR")
    fake_sirf_stir.AcquisitionData = types.SimpleNamespace(
        set_storage_scheme=lambda scheme: None
    )
    fake_sirf = types.ModuleType("sirf")
    fake_sirf.STIR = fake_sirf_stir
    fake_cil_functions = types.ModuleType("cil.optimisation.functions")
    fake_cil_functions.KullbackLeibler = _FakeKL

    for name, mod in (
        ("sirf", fake_sirf),
        ("sirf.STIR", fake_sirf_stir),
        ("cil", types.ModuleType("cil")),
        ("cil.optimisation", types.ModuleType("cil.optimisation")),
        ("cil.optimisation.functions", fake_cil_functions),
    ):
        monkeypatch.setitem(sys.modules, name, mod)

    objectives = SubsetObjectives(
        functions=[
            types.SimpleNamespace(function=None),
            types.SimpleNamespace(function=None),
        ],
        data=[FakeData(np.ones((1, 1, 2))), FakeData(np.ones((1, 1, 2)))],
        view_indices=[[0], [1]],
        linear_models=[None, None],
    )
    block = types.SimpleNamespace(functions=(None, None))
    additive = FakeData([[[0.2, 0.4], [0.6, 0.8]]])

    set_subset_additive(objectives, additive, block_function=block)
    assert isinstance(block.functions, tuple)
    assert len(block.functions) == 2
    assert block.functions[0] is objectives.functions[0].function
    assert block.functions[1] is objectives.functions[1].function
    np.testing.assert_allclose(block.functions[1].eta.as_array(), [[[0.6, 0.8]]])

    wrong_block = types.SimpleNamespace(functions=(None,))
    with pytest.raises(ValueError, match="1 blocks, expected 2"):
        set_subset_additive(objectives, additive, block_function=wrong_block)
