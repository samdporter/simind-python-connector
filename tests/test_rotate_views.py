import numpy as np
import pytest

from simind_python_connector import SimindPythonConnector, configs
from simind_python_connector.connectors.python_connector import RuntimeOperator
from simind_python_connector.physics import EmissionSpectrum, configure_simind_spectrum
from simind_python_connector.utils.interfile import ProjectionGeometry


def _connector(path, source, density, direction, views, voxel_mm, **kwargs):
    c = SimindPythonConnector(configs.get("AnyScan.yaml"), path, "sim", **kwargs)
    c.configure_acquisition(
        ProjectionGeometry(
            views, 360, direction, 180.0, 300.0, None, 64, 64, voxel_mm, voxel_mm, None
        )
    )
    c.configure_voxel_phantom(
        source, density, voxel_mm, scoring_routine=4, mu_map_type="density"
    )
    return c


@pytest.mark.unit
@pytest.mark.parametrize(
    "direction, quarter_turns", [("CCW", [0, 3, 2, 1]), ("CW", [0, 1, 2, 3])]
)
def test_rotated_maps(tmp_path, monkeypatch, direction, quarter_turns):
    pytest.importorskip("scipy")
    source = np.zeros((2, 8, 8))
    source[0, 3, 6] = 1
    source[1, 4, 4] = 0.01
    c = _connector(tmp_path, source, source, direction, 4, 4.0)
    original = np.fromfile(tmp_path / "sim_src.smi", np.uint16).reshape(2, 8, 8)
    seen = []

    def fake_run(operator, timeout=None):
        assert (c.config.get_value(29), c.config.get_value(41)) == (1, 0)
        turned = np.fromfile(tmp_path / "sim_src.smi", np.uint16).reshape(2, 8, 8)
        seen.append((turned, operator.switches["RR"]))
        return {}

    monkeypatch.setattr(c, "run", fake_run)
    c._run_rotated_views(None, None)

    assert len(seen) == 4
    for (turned, seed), turns, view in zip(seen, quarter_turns, range(4)):
        np.testing.assert_array_equal(turned, np.rot90(original, turns, (1, 2)))
        assert seed == 1 + view
    assert (c.config.get_value(29), c.config.get_value(41)) == (4, 0)


@pytest.mark.unit
def test_histories_per_view(tmp_path, monkeypatch):
    pytest.importorskip("scipy")
    source = np.zeros((2, 16, 16))
    source[:, 4:12, 5:11] = np.random.default_rng(0).random((2, 8, 6)) ** 8
    c = _connector(
        tmp_path, source, source, "CCW", 7, 4.0, target_photons_per_projection=500
    )
    path = tmp_path / "sim_src.smi"
    expected, sums = np.fromfile(path, np.uint16).sum(), []

    def fake_run(operator, timeout=None):
        sums.append(np.fromfile(path, np.uint16).sum())
        return {}

    monkeypatch.setattr(c, "run", fake_run)
    c._run_rotated_views(None, None)
    assert sums == [expected] * 7


@pytest.mark.unit
@pytest.mark.parametrize(
    "switch", [{"OR": 0}, {"PR": 2}, {"Start simulation at projection number": 2}]
)
def test_rejects_geometry_switches(tmp_path, switch):
    c = _connector(tmp_path, np.ones((2, 4, 4)), np.ones((2, 4, 4)), "CCW", 4, 4.0)
    with pytest.raises(ValueError, match="rotate_views"):
        c.run(RuntimeOperator(switch), rotate_views=True)


@pytest.mark.requires_simind
def test_one_sided_absorber(tmp_path):
    pytest.importorskip("scipy")
    voxel_mm = 8.5156
    z, y, x = np.indices((64,) * 3) - 31.5
    source = (x**2 + y**2 + z**2 <= 2).astype(float)
    density = ((x > 4) & (x**2 + y**2 < 27.5**2) & (abs(z) < 25)).astype(float)

    def left_over_right(rotate_views):
        c = _connector(
            tmp_path / str(rotate_views),
            source,
            density,
            "CW",
            8,
            voxel_mm,
            target_photons_per_projection=300_000,
        )
        c.set_activity(100, 10)
        configure_simind_spectrum(
            c,
            EmissionSpectrum("mono", np.array([800.0]), np.array([1.0])),
            window_low_kev=(75.0,),
            window_high_kev=(225.0,),
            collimator="ma-mlegp",
        )
        out = c.run(rotate_views=rotate_views)
        p = (
            out["septal_pen_primary"].projection
            + out["coll_scatter_primary"].projection
        )[:, 22:42]
        return p[..., 5:20].sum((1, 2)) / p[..., 44:59].sum((1, 2))

    # Views 0, 1 and 4 are at SIMIND's 0, 45 and 180 degrees; the analytic
    # left/right ratios are 3.5, 2.2 and 0.29.
    rotated = left_over_right(True)
    assert rotated[0] > 2.5 and rotated[1] > 1.6 and rotated[4] < 0.5
    native = left_over_right(False)
    assert native[1] < 1.4 and native[4] > 2, (
        "This SIMIND attenuates oblique photons correctly away from 0 degrees: "
        "the rotate_views workaround and its warning can be removed"
    )
