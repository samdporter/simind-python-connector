"""Tests for ESKPreconditioner."""

from __future__ import annotations

import types

import numpy as np
import pytest

from simind_python_connector.contrib import (
    ESKPreconditioner,
    RelativeDirectionalDifferencePrior,
)
from tests.recon.fakes import FakeData


class _FakeRangeGeometry:
    def __init__(self, shape: tuple[int, ...]) -> None:
        self.shape = shape

    def allocate(self, value: float = 0.0) -> FakeData:
        return FakeData(np.full(self.shape, value, dtype=np.float64))


class _FakeOperator:
    def __init__(self, sensitivity: np.ndarray) -> None:
        self._sensitivity = sensitivity

    def range_geometry(self) -> _FakeRangeGeometry:
        return _FakeRangeGeometry(self._sensitivity.shape)

    def adjoint(self, y: FakeData) -> FakeData:
        return FakeData(y.as_array() * self._sensitivity)


@pytest.mark.unit
def test_esk_exact_diagonal_formula_and_sensitivity_from_operator() -> None:
    mu_ref = np.linspace(0.0, 1.0, 27).reshape(3, 3, 3)
    prior = RelativeDirectionalDifferencePrior(mu_ref, beta=0.5, eps=1e-2)
    sens = np.linspace(1.0, 4.0, 27).reshape(3, 3, 3)
    sens[0, 0, 0] = -2.0  # clamped to 0
    op = _FakeOperator(sens)

    precond = ESKPreconditioner(op, prior, delta=1e-3, freeze_iter=5)
    x = np.linspace(0.5, 2.0, 27).reshape(3, 3, 3)
    grad = np.ones((3, 3, 3), dtype=np.float64) * 3.0
    alg = types.SimpleNamespace(iteration=0, solution=x)

    out = precond.apply(alg, grad)
    h_diag = np.maximum(prior.diag_hessian(x), 0.0)
    expected_diag = 1.0 / (np.maximum(sens, 0.0) / (x + 1e-3) + h_diag)
    np.testing.assert_allclose(out, grad * expected_diag, rtol=1e-12, atol=1e-12)


@pytest.mark.unit
def test_esk_freezes_at_freeze_iter_and_applies_mask_and_sensitivity() -> None:
    mu_ref = np.ones((3, 3, 3), dtype=np.float64)
    prior = RelativeDirectionalDifferencePrior(mu_ref, beta=0.2)
    sens = np.full((3, 3, 3), 2.0)
    mask = np.ones((3, 3, 3), dtype=bool)
    mask[0, :, :] = False
    op = _FakeOperator(np.zeros((3, 3, 3)))

    precond = ESKPreconditioner(
        op, prior, delta=1e-2, freeze_iter=2, mask=mask, sensitivity=sens
    )
    grad = np.ones((3, 3, 3), dtype=np.float64)

    alg0 = types.SimpleNamespace(iteration=0, solution=np.ones((3, 3, 3)))
    out0 = precond.apply(alg0, grad)
    assert np.all(out0[0, :, :] == 0.0)
    assert np.all(out0[1:, :, :] > 0.0)

    # At iteration 1 (< freeze_iter=2), changing x updates the preconditioner.
    alg1 = types.SimpleNamespace(iteration=1, solution=np.full((3, 3, 3), 4.0))
    out1 = precond.apply(alg1, grad)
    assert not np.allclose(out1[1:, :, :], out0[1:, :, :])

    # At iteration 2 (>= freeze_iter=2), changing x keeps the frozen diagonal.
    alg2 = types.SimpleNamespace(iteration=2, x=np.full((3, 3, 3), 100.0))
    out2 = precond.apply(alg2, grad)
    np.testing.assert_allclose(out2, out1)


@pytest.mark.unit
def test_esk_preserves_fakedata_and_out_argument() -> None:
    mu_ref = np.ones((3, 3, 3), dtype=np.float64)
    prior = RelativeDirectionalDifferencePrior(mu_ref, beta=0.1)
    sens = np.full((3, 3, 3), 2.0)
    precond = ESKPreconditioner(
        _FakeOperator(sens), prior, sensitivity=sens, freeze_iter=0
    )

    x = FakeData(np.ones((3, 3, 3)))
    grad = FakeData(np.full((3, 3, 3), 5.0))
    alg = types.SimpleNamespace(iteration=0, solution=x)

    res = precond.apply(alg, grad)
    assert isinstance(res, FakeData)

    out = FakeData(np.zeros((3, 3, 3)))
    returned = precond.apply(alg, grad, out=out)
    assert returned is out
    np.testing.assert_allclose(out.as_array(), res.as_array())


@pytest.mark.unit
def test_esk_validation_errors() -> None:
    mu_ref = np.ones((3, 3, 3), dtype=np.float64)
    prior = RelativeDirectionalDifferencePrior(mu_ref, beta=0.1)
    sens = np.ones((3, 3, 3), dtype=np.float64)
    op = _FakeOperator(sens)

    with pytest.raises(ValueError, match="delta"):
        ESKPreconditioner(op, prior, delta=0.0, sensitivity=sens)
    with pytest.raises(ValueError, match="freeze_iter"):
        ESKPreconditioner(op, prior, freeze_iter=-1, sensitivity=sens)
    with pytest.raises(ValueError, match="freeze_iter"):
        ESKPreconditioner(op, prior, freeze_iter=True, sensitivity=sens)
    with pytest.raises(ValueError, match="diag_hessian"):
        ESKPreconditioner(op, object(), sensitivity=sens)
    with pytest.raises(ValueError, match="mask shape"):
        ESKPreconditioner(
            op, prior, mask=np.ones((2, 3, 3), dtype=bool), sensitivity=sens
        )


@pytest.mark.unit
def test_esk_lazy_cil_preconditioner_inheritance_with_mocked_cil(monkeypatch) -> None:
    import sys
    import types

    class _FakeCILPreconditioner:
        def __init__(self) -> None:
            self.cil_initialized = True

    cil_mod = types.ModuleType("cil")
    opt_mod = types.ModuleType("cil.optimisation")
    util_mod = types.ModuleType("cil.optimisation.utilities")
    util_mod.Preconditioner = _FakeCILPreconditioner
    monkeypatch.setitem(sys.modules, "cil", cil_mod)
    monkeypatch.setitem(sys.modules, "cil.optimisation", opt_mod)
    monkeypatch.setitem(sys.modules, "cil.optimisation.utilities", util_mod)

    mu_ref = np.ones((3, 3, 3), dtype=np.float64)
    prior = RelativeDirectionalDifferencePrior(mu_ref, beta=0.1)
    sens = np.ones((3, 3, 3), dtype=np.float64)
    precond = ESKPreconditioner(_FakeOperator(sens), prior, sensitivity=sens)
    assert isinstance(precond, _FakeCILPreconditioner)
    assert isinstance(precond, ESKPreconditioner)
    assert precond.cil_initialized is True


@pytest.mark.requires_cil
def test_esk_is_cil_preconditioner() -> None:
    from cil.framework import ImageGeometry
    from cil.optimisation.operators import IdentityOperator
    from cil.optimisation.utilities import Preconditioner

    ig = ImageGeometry(voxel_num_x=3, voxel_num_y=3, voxel_num_z=3)
    op = IdentityOperator(ig)
    mu_ref = ig.allocate(1.0)
    prior = RelativeDirectionalDifferencePrior(mu_ref, beta=0.2)
    precond = ESKPreconditioner(op, prior)
    assert isinstance(precond, Preconditioner)

    x = ig.allocate(2.0)
    grad = ig.allocate(4.0)
    alg = types.SimpleNamespace(iteration=0, solution=x)
    scaled = precond.apply(alg, grad)
    assert scaled.shape == grad.shape
    assert np.all(scaled.as_array() > 0.0)
