import numpy as np
import pytest

from simind_python_connector import SimindPythonConnector, configs
from simind_python_connector.connectors.python_connector import (
    ProjectionResult,
    RuntimeOperator,
    _rotate_map_forward,
)
from simind_python_connector.physics import EmissionSpectrum, configure_simind_spectrum
from simind_python_connector.utils.interfile import (
    InterfileHeader,
    ProjectionGeometry,
    load_interfile_array,
)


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
def test_forward_rotation_preserves_centroid_and_weight_at_oblique_angle():
    # The source voxel is offset from the centre; inverse sampling used to
    # bias this case by about 15 percent at 45 degrees.
    source = np.zeros((1, 8, 8))
    source[0, 4, 2] = 100
    turned, _ = _rotate_map_forward(source, 45)
    y, x = np.indices((8, 8))
    assert turned.sum() == pytest.approx(source.sum())
    # CCW in image coordinates rotates x/y offsets by the expected matrix.
    assert (turned * x).sum() / turned.sum() == pytest.approx(2.793, abs=0.05)
    assert (turned * y).sum() / turned.sum() == pytest.approx(4.914, abs=0.05)


@pytest.mark.unit
def test_area_rotation_preserves_uniform_density_and_source_bounds():
    y, x = np.indices((64, 64))
    disk = (np.hypot(x - 31.5, y - 31.5) < 26).astype(np.uint16) * 32767
    source = np.stack([disk, disk])
    turned, _ = _rotate_map_forward(source, 45)
    assert turned.sum() == pytest.approx(source.sum(), abs=1e-6)
    assert turned.max() <= 32767
    assert np.unique(turned[turned > 0]).size > 10

    uniform = np.full((1, 64, 64), 1.0, dtype=float)
    rotated_uniform, _ = _rotate_map_forward(uniform, 45)
    assert np.allclose(rotated_uniform[0, 10:-10, 10:-10], 1.0, atol=1e-12)


@pytest.mark.unit
def test_area_rotation_rejects_significant_boundary_loss():
    source = np.zeros((1, 8, 8))
    source[0, 0, 5] = 100
    turned, _ = _rotate_map_forward(source, 8)
    assert turned.sum() < source.sum()


@pytest.mark.unit
def test_connector_rejects_rotated_density_boundary_loss(tmp_path, monkeypatch):
    source = np.zeros((2, 8, 8))
    source[:, 3:5, 3:5] = 1
    density = np.zeros_like(source)
    density[:, 0, 4] = 1000
    c = _connector(tmp_path, source, density, "CCW", 1, 4.0)
    c.config.set_value(41, 8.0)

    def should_not_run(*args, **kwargs):
        pytest.fail("simulation started despite density boundary loss")

    monkeypatch.setattr(c, "run", should_not_run)
    with pytest.raises(ValueError, match="lost significant attenuator density"):
        c._run_rotated_views(None, None)


@pytest.mark.unit
def test_connector_allows_clipped_air_with_padded_water(tmp_path, monkeypatch):
    source = np.zeros((2, 16, 16))
    source[:, 7:9, 7:9] = 1
    density = np.full_like(source, 0.001)
    density[:, 7:9, 7:9] = 1.0
    c = _connector(tmp_path, source, density, "CCW", 1, 4.0)
    c.config.set_value(41, 45.0)
    calls = []
    monkeypatch.setattr(c, "run", lambda *args, **kwargs: calls.append(1) or {})

    assert c._run_rotated_views(None, None) == {}
    assert calls == [1]


@pytest.mark.unit
@pytest.mark.parametrize("angle", [90, 180, 270, -90])
def test_forward_rotation_cardinal_angles(angle):
    source = np.zeros((1, 8, 8))
    source[0, 2, 4] = 1
    turned, _ = _rotate_map_forward(source, angle)
    assert turned.sum() == pytest.approx(1)
    y, x = np.indices((8, 8))
    assert (turned * x).sum() == pytest.approx(
        (
            (x[2, 4] - 3.5) * np.cos(np.deg2rad(angle))
            + (y[2, 4] - 3.5) * np.sin(np.deg2rad(angle))
        )
        + 3.5
    )
    assert (turned * y).sum() == pytest.approx(
        (
            -(x[2, 4] - 3.5) * np.sin(np.deg2rad(angle))
            + (y[2, 4] - 3.5) * np.cos(np.deg2rad(angle))
        )
        + 3.5
    )


@pytest.mark.unit
def test_histories_per_view(tmp_path, monkeypatch):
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
def test_nonzero_start_and_radii_follow_view_order(tmp_path, monkeypatch):
    source = np.zeros((2, 8, 8))
    source[:, 3:5, 3:5] = 1
    source[:, 3, 4] = 10
    c = _connector(tmp_path, source, np.zeros_like(source), "CCW", 2, 4.0)
    c.config.set_value(41, 45.0)
    c._acquisition_radii_cm = [10, 20]
    observed = []

    def fake_run(operator, timeout=None):
        source_map = np.fromfile(tmp_path / "sim_src.smi", np.uint16).reshape(
            source.shape
        )
        y, x = np.indices(source.shape[1:])
        observed.append(
            (
                operator.switches["RR"],
                source_map.sum(),
                source_map.copy(),
                c._acquisition_radii_cm[0],
            )
        )
        return {}

    monkeypatch.setattr(c, "run", fake_run)
    c._run_rotated_views(None, None)

    assert [row[0] for row in observed] == [1, 2]
    restored_sum = int(np.fromfile(tmp_path / "sim_src.smi", np.uint16).sum())
    assert [row[1] for row in observed] == [restored_sum] * 2
    # A 45 degree start shifts the first noncentral source pattern; the next
    # view is 225 degrees and therefore has the opposite displacement.
    assert not np.array_equal(observed[0][2], observed[1][2])
    assert [row[3] for row in observed] == [10, 20]
    assert c._acquisition_radii_cm == [10, 20]


@pytest.mark.unit
def test_rotated_views_rejects_source_lost_during_resampling(tmp_path, monkeypatch):
    source = np.zeros((2, 8, 8))
    source[:, 3:5, 3:5] = 1
    c = _connector(tmp_path, source, source, "CCW", 4, 4.0)
    monkeypatch.setattr(
        "simind_python_connector.connectors.python_connector._rotate_map_forward",
        lambda array, angle: (
            np.zeros_like(array, dtype=float),
            np.ones(array.shape[1:], dtype=float),
        ),
    )

    with pytest.raises(ValueError, match="lost source-map weight"):
        c._run_rotated_views(None, None)


@pytest.mark.unit
def test_rotated_views_stacks_projections_and_updates_header_metadata(
    tmp_path, monkeypatch
):
    source = np.zeros((2, 8, 8))
    source[:, 3:5, 3:5] = 1
    c = _connector(tmp_path, source, np.zeros_like(source), "CCW", 2, 4.0)
    headers = []

    def fake_run(operator, timeout=None):
        view = operator.switches["RR"] - 1
        data = tmp_path / "sim_tot_w1.a00"
        header_path = tmp_path / "sim_tot_w1.hs"
        projection = np.full((1, 2, 2), view + 1, dtype=np.float32)
        projection.tofile(data)
        InterfileHeader.from_text(
            "!name of data file := sim_tot_w1.a00\n"
            "!number format := float\n"
            "!number of bytes per pixel := 4\n"
            "imagedata byte order := LITTLEENDIAN\n"
            "!matrix size [1] := 2\n"
            "!matrix size [2] := 2\n"
            "image duration (sec) [1] := 1\n"
            "!END OF INTERFILE :=\n"
        ).write(header_path)
        headers.append(header_path)
        return {"tot_w1": ProjectionResult(projection, header_path, data, {})}

    monkeypatch.setattr(c, "run", fake_run)
    out = c._run_rotated_views(None, None)["tot_w1"]
    np.testing.assert_array_equal(out.projection[:, 0, 0], [1, 2])
    assert out.metadata["image duration (sec) [1]"] == "2.0"
    assert out.metadata["!number of projections"] == "2"
    assert out.metadata["orbit"] == "circular"
    assert out.metadata["Radius"]
    assert load_interfile_array(out.header_path).array.shape == (2, 2, 2)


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
