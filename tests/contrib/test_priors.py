"""Tests for RelativeDirectionalDifferencePrior."""

from __future__ import annotations

import numpy as np
import pytest

from simind_python_connector.contrib import RelativeDirectionalDifferencePrior
from tests.recon.fakes import FakeData


@pytest.mark.unit
def test_rddp_gradient_matches_central_finite_differences() -> None:
    rng = np.random.default_rng(123)
    mu_ref = rng.uniform(0.0, 0.2, size=(5, 6, 7))
    x = rng.uniform(0.2, 2.5, size=(5, 6, 7))
    prior = RelativeDirectionalDifferencePrior(
        mu_ref, beta=0.35, gamma=2.0, eps=1e-3, eta_rel=0.02
    )
    grad = prior.gradient(x)
    fd_grad = np.zeros_like(x)
    h = 1e-6
    for idx in np.ndindex(x.shape):
        xp = x.copy()
        xm = x.copy()
        xp[idx] += h
        xm[idx] -= h
        fd_grad[idx] = (prior(xp) - prior(xm)) / (2.0 * h)
    np.testing.assert_allclose(grad, fd_grad, rtol=1e-6, atol=1e-7)


@pytest.mark.unit
def test_rddp_diag_hessian_matches_finite_differences_of_gradient() -> None:
    rng = np.random.default_rng(456)
    mu_ref = rng.uniform(0.0, 0.3, size=(4, 5, 5))
    x = np.linspace(0.3, 3.0, num=100).reshape((4, 5, 5))
    prior = RelativeDirectionalDifferencePrior(
        mu_ref, beta=0.4, gamma=1.5, eps=1e-2, eta_rel=0.05
    )
    h_diag = prior.diag_hessian(x)
    fd_hess = np.zeros_like(x)
    h = 1e-6
    for idx in np.ndindex(x.shape):
        xp = x.copy()
        xm = x.copy()
        xp[idx] += h
        xm[idx] -= h
        fd_hess[idx] = (prior.gradient(xp)[idx] - prior.gradient(xm)[idx]) / (2.0 * h)
    np.testing.assert_allclose(h_diag, fd_hess, rtol=1e-5, atol=1e-6)
    assert np.all(h_diag >= 0.0)


@pytest.mark.unit
def test_rddp_directional_edge_gating_reduces_weight_along_ct_edge() -> None:
    mu_ref = np.zeros((6, 6, 6), dtype=np.float64)
    mu_ref[:, :, 3:] = 1.0  # sharp step along x-axis (axis 2)
    prior = RelativeDirectionalDifferencePrior(mu_ref, beta=1.0)

    # Difference across the x-edge vs difference along uniform y-direction
    x_across = np.ones((6, 6, 6), dtype=np.float64)
    x_across[:, :, 3:] = 2.0

    x_along = np.ones((6, 6, 6), dtype=np.float64)
    x_along[:, 3:, :] = 2.0

    assert prior(x_across) < prior(x_along)


@pytest.mark.unit
def test_rddp_preserves_fakedata_and_supports_out_argument() -> None:
    mu_ref = FakeData(np.linspace(0.0, 1.0, 27).reshape(3, 3, 3))
    x = FakeData(np.linspace(0.5, 2.0, 27).reshape(3, 3, 3))
    prior = RelativeDirectionalDifferencePrior(mu_ref, beta=0.2)

    grad = prior.gradient(x)
    assert isinstance(grad, FakeData)
    out_grad = FakeData(np.zeros((3, 3, 3)))
    returned_grad = prior.gradient(x, out=out_grad)
    assert returned_grad is out_grad
    np.testing.assert_allclose(out_grad.as_array(), grad.as_array())

    hess = prior.diag_hessian(x)
    assert isinstance(hess, FakeData)
    out_hess = FakeData(np.zeros((3, 3, 3)))
    returned_hess = prior.diag_hessian(x, out=out_hess)
    assert returned_hess is out_hess
    np.testing.assert_allclose(out_hess.as_array(), hess.as_array())


@pytest.mark.unit
def test_rddp_validation_and_nonnegativity_clamping() -> None:
    mu_3d = np.ones((3, 3, 3), dtype=np.float64)
    with pytest.raises(ValueError, match="beta"):
        RelativeDirectionalDifferencePrior(mu_3d, beta=-0.1)
    with pytest.raises(ValueError, match="gamma"):
        RelativeDirectionalDifferencePrior(mu_3d, beta=0.1, gamma=-1.0)
    with pytest.raises(ValueError, match="eps"):
        RelativeDirectionalDifferencePrior(mu_3d, beta=0.1, eps=0.0)
    with pytest.raises(ValueError, match="eta_rel"):
        RelativeDirectionalDifferencePrior(mu_3d, beta=0.1, eta_rel=0.0)
    with pytest.raises(ValueError, match="3D"):
        RelativeDirectionalDifferencePrior(np.ones((3, 3)), beta=0.1)
    with pytest.raises(ValueError, match=">= 2"):
        RelativeDirectionalDifferencePrior(np.ones((1, 3, 3)), beta=0.1)

    prior = RelativeDirectionalDifferencePrior(mu_3d, beta=0.5)
    with pytest.raises(ValueError, match="shape"):
        prior(np.ones((2, 3, 3)))
    assert prior(-np.ones((3, 3, 3))) == pytest.approx(0.0)


@pytest.mark.unit
def test_rddp_lazy_cil_function_inheritance_with_mocked_cil(monkeypatch) -> None:
    import sys
    import types

    class _FakeCILFunction:
        def __init__(self, L=None) -> None:
            self._L = L

    cil_mod = types.ModuleType("cil")
    opt_mod = types.ModuleType("cil.optimisation")
    fn_mod = types.ModuleType("cil.optimisation.functions")
    fn_mod.Function = _FakeCILFunction
    monkeypatch.setitem(sys.modules, "cil", cil_mod)
    monkeypatch.setitem(sys.modules, "cil.optimisation", opt_mod)
    monkeypatch.setitem(sys.modules, "cil.optimisation.functions", fn_mod)

    prior = RelativeDirectionalDifferencePrior(np.ones((3, 3, 3)), beta=0.1)
    assert isinstance(prior, _FakeCILFunction)
    assert isinstance(prior, RelativeDirectionalDifferencePrior)
    assert prior._L is None


@pytest.mark.requires_cil
def test_rddp_is_cil_function_and_composes_with_sum_function() -> None:
    from cil.framework import ImageGeometry
    from cil.optimisation.functions import Function, SumFunction, ZeroFunction

    ig = ImageGeometry(voxel_num_x=4, voxel_num_y=4, voxel_num_z=4)
    mu_ref = ig.allocate(1.0)
    x = ig.allocate(2.0)

    prior = RelativeDirectionalDifferencePrior(mu_ref, beta=0.5)
    assert isinstance(prior, Function)
    total = SumFunction(prior, ZeroFunction())
    assert total(x) == pytest.approx(prior(x))
    grad = total.gradient(x)
    np.testing.assert_allclose(grad.as_array(), prior.gradient(x).as_array())
