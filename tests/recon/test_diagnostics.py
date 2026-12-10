import math
from types import SimpleNamespace

import numpy as np
import pytest

from simind_python_connector.recon.diagnostics import effective_objective, poisson_nll
from tests.recon.fakes import FakeData


pytestmark = pytest.mark.unit


def test_poisson_nll_matches_a_hand_computed_value():
    # (1 - 2 ln 1) + (0.5 - 0) + (2 - 3 ln 2)
    expected = 3.5 - 3 * math.log(2.0)
    assert poisson_nll([2.0, 0.0, 3.0], [1.0, 0.5, 2.0]) == pytest.approx(expected)


def test_poisson_nll_skips_empty_bins_with_zero_mean():
    assert poisson_nll([0.0, 1.0], [0.0, 1.0]) == pytest.approx(1.0)


@pytest.mark.parametrize("mean", [[0.0, 1.0], [-0.5, 1.0]])
def test_poisson_nll_is_infinite_when_counts_meet_a_non_positive_mean(mean):
    assert poisson_nll([1.0, 1.0], mean) == math.inf


def test_effective_objective_uses_the_last_accurate_projection_plus_base():
    correction = SimpleNamespace(
        last_accurate=FakeData([[[1.0, 1.5]]]), base_additive=FakeData([[[0.0, 0.5]]])
    )
    measured = FakeData([[[2.0, 3.0]]])
    expected = poisson_nll([2.0, 3.0], [1.0, 2.0])
    assert effective_objective(measured, correction) == pytest.approx(expected)


def test_effective_objective_accepts_numpy_measurements():
    correction = SimpleNamespace(
        last_accurate=FakeData([[[1.0]]]), base_additive=FakeData([[[1.0]]])
    )
    assert effective_objective(np.array([[[2.0]]]), correction) == pytest.approx(
        2.0 - 2.0 * math.log(2.0)
    )


def test_effective_objective_needs_an_estimate_first():
    correction = SimpleNamespace(last_accurate=None, base_additive=FakeData([[[0.0]]]))
    with pytest.raises(ValueError, match="after the first estimate"):
        effective_objective(FakeData([[[1.0]]]), correction)


def test_effective_objective_floors_a_zero_mean_bin_under_counts():
    correction = SimpleNamespace(
        last_accurate=FakeData([[[1.5, 0.0]]]), base_additive=FakeData([[[0.0, 0.0]]])
    )
    measured = FakeData([[[2.0, 3.0]]])

    assert poisson_nll([2.0, 3.0], [1.5, 0.0]) == math.inf
    assert np.isfinite(effective_objective(measured, correction))


def test_poisson_nll_rejects_shape_mismatch():
    with pytest.raises(ValueError, match="does not match"):
        poisson_nll([1.0, 2.0], [1.0, 2.0, 3.0])


@pytest.mark.parametrize(
    "measured, mean",
    [
        ([0.0, 1.0], [np.nan, 1.0]),
        ([1.0, 1.0], [np.nan, 1.0]),
        ([np.nan, 1.0], [0.0, 1.0]),
    ],
)
def test_poisson_nll_returns_nan_when_either_array_has_nan(measured, mean):
    assert math.isnan(poisson_nll(measured, mean))


@pytest.mark.parametrize("floor", [0.0, -1.0, math.nan, math.inf])
def test_effective_objective_rejects_non_positive_or_non_finite_floor(floor):
    correction = SimpleNamespace(
        last_accurate=FakeData([[[1.0]]]), base_additive=FakeData([[[0.0]]])
    )
    with pytest.raises(ValueError, match="floor must be > 0"):
        effective_objective(FakeData([[[1.0]]]), correction, floor=floor)


def test_poisson_nll_accepts_objects_unwrapped_by_get_array(monkeypatch):
    import simind_python_connector.recon.diagnostics as diag_mod

    class _StirLikeProjData:
        def __init__(self, arr):
            self._arr = np.asarray(arr, dtype=np.float32)

    monkeypatch.setattr(
        diag_mod,
        "get_array",
        lambda x: x._arr if isinstance(x, _StirLikeProjData) else np.asarray(x),
    )
    nll = poisson_nll(_StirLikeProjData([2.0]), _StirLikeProjData([2.0]))
    assert nll == pytest.approx(2.0 - 2.0 * math.log(2.0))


class _RealAsArrayData:
    """Minimal real class with as_array(); no mock sits in front of get_array."""

    def __init__(self, arr):
        self._arr = np.asarray(arr, dtype=np.float32)

    def as_array(self):
        return self._arr


def test_poisson_nll_converts_a_real_as_array_object_without_mocking():
    nll = poisson_nll(_RealAsArrayData([2.0]), _RealAsArrayData([2.0]))
    assert nll == pytest.approx(2.0 - 2.0 * math.log(2.0))


def test_poisson_nll_passes_plain_ndarrays_without_calling_get_array(monkeypatch):
    import simind_python_connector.recon.diagnostics as diag_mod

    def _fail(_):
        raise AssertionError("get_array must not be called for a plain ndarray")

    monkeypatch.setattr(diag_mod, "get_array", _fail)
    nll = poisson_nll(np.array([2], dtype=np.int64), np.array([2.0]))
    assert nll == pytest.approx(2.0 - 2.0 * math.log(2.0))


def test_projector_as_array_returns_plain_ndarrays_untouched(monkeypatch):
    import simind_python_connector.recon.projector as proj_mod

    def _fail(_):
        raise AssertionError("get_array must not be called for a plain ndarray")

    monkeypatch.setattr(proj_mod, "get_array", _fail)
    arr = np.arange(4.0)
    assert proj_mod._as_array(arr) is arr


def test_projector_as_array_uses_as_array_on_real_objects():
    from simind_python_connector.recon.projector import _as_array

    obj = _RealAsArrayData([1.0, 2.0])
    np.testing.assert_array_equal(_as_array(obj), np.array([1.0, 2.0], np.float32))
