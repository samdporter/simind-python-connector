"""Unit tests for the isotope-agnostic physics module."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pytest

from simind_python_connector import (
    ProjectionResult,
    SimindPythonConnector,
    configs,
    isd_calculator,
    physics,
)
from simind_python_connector.core.types import ScoringRoutine


pytestmark = pytest.mark.unit


class TestEmissionSpectrum:
    def test_continuous_and_discrete_isd_formatting(self, tmp_path: Path):
        cont = physics.EmissionSpectrum(
            name="beta_cont",
            energies_kev=np.array([60.0, 100.0, 140.0]),
            yields_per_decay=np.array([0.01, 0.005, 0.002]),
            mode="continuous",
            bin_width_kev=10.0,
        )
        cont_txt = cont.format_isd()
        assert cont_txt.startswith("CONTINUOUS=10.0\n")
        assert "BREMSSTRAHLUNG" not in cont_txt.upper()
        assert cont.yield_in_window(80.0, 140.0) == pytest.approx(0.007)

        disc = physics.EmissionSpectrum(
            name="fr221",
            energies_kev=np.array([218.12]),
            yields_per_decay=np.array([0.114]),
            mode="discrete",
            bin_width_kev=None,
        )
        disc_txt = disc.format_isd()
        assert "CONTINUOUS" not in disc_txt
        assert "BREMSSTRAHLUNG" not in disc_txt.upper()
        assert "218.1200\t1.1400E-01" in disc_txt
        assert disc.write_isd(tmp_path / "fr221.isd").read_text() == disc_txt

    def test_truncate_scaled_and_combine(self):
        a = physics.EmissionSpectrum(
            name="a",
            energies_kev=np.array([40.0, 80.0, 120.0]),
            yields_per_decay=np.array([1.0, 2.0, 3.0]),
        )
        b = a.scaled(0.5, name="b")
        c = a.combine(b, name="ab")
        np.testing.assert_allclose(c.yields_per_decay, np.array([1.5, 3.0, 4.5]))
        trunc = c.truncate(min_energy_kev=80.0, max_energy_kev=100.0)
        assert trunc.energies_kev.tolist() == [80.0]
        assert trunc.photons_per_decay == pytest.approx(3.0)

    def test_invalid_spectrum_rejected(self):
        with pytest.raises(ValueError, match="mode"):
            physics.EmissionSpectrum("x", [100.0], [1.0], mode="invalid")
        with pytest.raises(ValueError, match="bin_width_kev"):
            physics.EmissionSpectrum(
                "x", [100.0], [1.0], mode="continuous", bin_width_kev=0.0
            )
        a = physics.EmissionSpectrum(
            "a", [100.0], [1.0], mode="discrete", bin_width_kev=None
        )
        b = physics.EmissionSpectrum(
            "b", [200.0], [1.0], mode="discrete", bin_width_kev=None
        )
        with pytest.raises(ValueError, match="energy grids"):
            a.combine(b)


class TestRangeAndYieldModels:
    def test_zero_range_and_finite_range_cdf(self):
        zr = physics.RadialRangeCDF.zero_range()
        assert zr.is_zero_range is True
        assert zr.mean_radius_mm == 0.0

        cdf = physics.RadialRangeCDF(
            r_water_cm=np.array([0.0, 0.2, 0.4]),
            cdf=np.array([0.0, 0.5, 1.0]),
            name="test_cdf",
        )
        assert cdf.is_zero_range is False
        assert cdf.mean_radius_mm == pytest.approx(2.0)

        with pytest.raises(ValueError, match="r_water_cm"):
            physics.RadialRangeCDF([0.1, 0.2], [0.0, 1.0])
        with pytest.raises(ValueError, match="cdf"):
            physics.RadialRangeCDF([0.0, 0.2], [0.0, 0.8])

    def test_uniform_and_hu_tissue_yield_model(self):
        uni = physics.TissueYieldModel.uniform(1.5)
        np.testing.assert_allclose(uni.evaluate_density([0.2, 1.0, 1.85]), 1.5)
        np.testing.assert_allclose(uni.evaluate_hu([-500.0, 0.0, 1000.0]), 1.5)

        no_hu = physics.TissueYieldModel("d_only", [0.0, 2.0], [1.0, 2.0])
        with pytest.raises(ValueError, match="no HU curve"):
            no_hu.evaluate_hu([0.0])

    def test_wepl_zero_range_fast_path_and_finite_custom_cdf(self):
        act = np.zeros((21, 21, 21), dtype=np.float32)
        act[10, 10, 10] = 2.0
        rho = np.full_like(act, 1.85)
        ym = physics.TissueYieldModel("bone_boost", [0.0, 1.0, 1.85], [1.0, 1.0, 1.5])

        # Zero-range with yield model
        m_pt, s_pt = physics.apply_isotropic_wepl_transport(
            act, rho, (2.0, 2.0, 2.0), range_cdf=None, yield_model=ym
        )
        assert m_pt[10, 10, 10] == pytest.approx(3.0)
        assert float(m_pt.sum()) == pytest.approx(3.0)
        assert s_pt == pytest.approx(1.5)

        # Custom finite range CDF in water: exact zero centroid bias
        rho_w = np.ones_like(act)
        cdf = physics.RadialRangeCDF([0.0, 0.3, 0.6], [0.0, 0.6, 1.0], name="custom")
        m_fin, s_fin = physics.apply_isotropic_wepl_transport(
            act, rho_w, (2.0, 2.0, 2.0), range_cdf=cdf
        )
        iz, iy, ix = np.indices(act.shape)
        tot = float(m_fin.sum())
        assert abs(float((m_fin * (iz - 10)).sum() / tot)) < 1e-6
        assert abs(float((m_fin * (iy - 10)).sum() / tot)) < 1e-6
        assert abs(float((m_fin * (ix - 10)).sum() / tot)) < 1e-6
        assert s_fin == pytest.approx(1.0, abs=1e-2)

    @pytest.mark.parametrize("max_physical_cm", [0.21, 2.0])
    def test_finite_range_integrates_to_voxel_boundary_or_distance_cap(
        self, max_physical_cm
    ):
        act = np.ones((1, 1, 1))
        cdf = physics.RadialRangeCDF([0.0, 0.0, 1.0], [0.0, 0.2, 1.0])
        kwargs = dict(
            range_cdf=cdf,
            num_directions=2,
            max_physical_cm=max_physical_cm,
        )
        emission, scale = physics.apply_isotropic_wepl_transport(
            act, act, (10.0, 10.0, 10.0), **kwargs
        )
        # The two antipodal directions are (0.5, 0, sqrt(3)/2) and its negation.
        travel_cm = min(max_physical_cm, 1.0 / np.sqrt(3.0))
        assert scale == pytest.approx(0.2 + 0.8 * travel_cm)
        assert emission.item() == scale

        legacy, legacy_scale = physics.apply_isotropic_wepl_transport(
            act, act, (10.0, 10.0, 10.0), legacy_transport=True, **kwargs
        )
        assert legacy.item() == legacy_scale == 0.0


class TestDataDrivenTablesAndDecayChain:
    def test_load_custom_bremsstrahlung_table(self, tmp_path: Path):
        custom_json = tmp_path / "ho166_test.json"
        custom_json.write_text(
            json.dumps(
                {
                    "name": "ho166",
                    "bin_width_kev": 20.0,
                    "eb_spectrum_kev": [40.0, 60.0, 80.0, 100.0],
                    "eb_photons_per_decay": [0.004, 0.003, 0.002, 0.001],
                    "ib_fraction_knots_kev": [40.0, 100.0],
                    "ib_fraction_values": [0.10, 0.20],
                    "eb_range_water_r_cm": [0.0, 0.2, 0.4, 0.8],
                    "eb_range_water_cdf": [0.0, 0.3, 0.7, 1.0],
                    "tissue_eb_yield": {
                        "density_g_cm3": [0.0, 1.08, 1.85],
                        "density_multiplier": [1.0, 1.0, 1.60],
                    },
                }
            ),
            encoding="utf-8",
        )
        ho_tbl = physics.load_bremsstrahlung_table(custom_json)
        spec = physics.build_bremsstrahlung_spectrum(
            ho_tbl, "ebib", min_energy_kev=60.0
        )
        assert spec.name == "ho166_ebib"
        assert spec.bin_width_kev == 20.0
        assert spec.energies_kev.tolist() == [60.0, 80.0, 100.0]
        eb_c, ib_c = physics.build_bremsstrahlung_components(ho_tbl)
        assert (eb_c.name, ib_c.name) == ("eb", "ib")
        assert not eb_c.range_cdf.is_zero_range
        assert ib_c.range_cdf.is_zero_range

    def test_ac225_multi_daughter_decay_chain_run_multi_component(self):
        shape = (21, 21, 21)
        parent_act = np.zeros(shape, dtype=np.float32)
        parent_act[10, 10, 10] = 10.0
        # Redistributed Bi-213 daughter (e.g. renal washout), half the total activity
        bi213_act = np.zeros(shape, dtype=np.float32)
        bi213_act[10, 10, 12] = 5.0
        rho = np.full(shape, 1.85, dtype=np.float32)

        fr221 = physics.EmissionComponent(
            name="fr221_218",
            spectrum=physics.EmissionSpectrum(
                "fr221", [218.0], [0.114], mode="discrete", bin_width_kev=None
            ),
            range_cdf=physics.RadialRangeCDF.zero_range(),
            activity_weight=1.0,
        )
        bi213 = physics.EmissionComponent(
            name="bi213_440",
            spectrum=physics.EmissionSpectrum(
                "bi213", [440.0], [0.259], mode="discrete", bin_width_kev=None
            ),
            range_cdf=physics.RadialRangeCDF.zero_range(),
            activity_weight=0.75,
            activity_zyx=bi213_act,
        )
        pb209_eb = physics.EmissionComponent(
            name="pb209_eb",
            spectrum=physics.EmissionSpectrum(
                "pb209",
                [100.0, 200.0],
                [0.002, 0.001],
                mode="continuous",
                bin_width_kev=100.0,
            ),
            range_cdf=physics.RadialRangeCDF([0.0, 0.2, 0.5], [0.0, 0.5, 1.0]),
            yield_model=physics.TissueYieldModel(
                "bone", [0.0, 1.0, 1.85], [1.0, 1.0, 1.6]
            ),
            activity_weight=0.98,
        )

        calls: list[tuple[str, float, str]] = []

        def fake_run(
            name: str, src: np.ndarray, spec: physics.EmissionSpectrum, act_mbq: float
        ):
            calls.append((name, act_mbq, spec.mode))
            return {
                "tot_w1": ProjectionResult(
                    projection=np.full((2, 2, 2), act_mbq, dtype=np.float32),
                    header_path=Path(f"{name}.h00"),
                    data_path=Path(f"{name}.a00"),
                    metadata={"component": name},
                )
            }

        res = physics.run_multi_component(
            fake_run,
            (fr221, bi213, pb209_eb),
            parent_act,
            rho,
            (2.0, 2.0, 2.0),
            total_activity_mbq=100.0,
        )
        assert [c[0] for c in calls] == ["fr221_218", "bi213_440", "pb209_eb"]
        assert [c[2] for c in calls] == ["discrete", "discrete", "continuous"]
        # fr221: 100 * 1.0 * 1.0 = 100.0
        assert res.component_scales["fr221_218"] == pytest.approx(1.0)
        # bi213: 0.75 * (5/10) * 1.0 = 0.375
        assert res.component_scales["bi213_440"] == pytest.approx(0.375)
        # pb209_eb: 0.98 * ~1.6 = ~1.568 (cortical bone boost)
        assert res.component_scales["pb209_eb"] == pytest.approx(0.98 * 1.6, rel=0.02)
        expected = sum(
            res.component_outputs[name]["tot_w1"].projection
            for name in ("fr221_218", "bi213_440", "pb209_eb")
        )
        np.testing.assert_allclose(res.total_outputs["tot_w1"].projection, expected)
        combined = res.total_outputs["tot_w1"]
        assert combined.header_path is None
        assert combined.data_path is None
        assert json.loads(combined.metadata["combined_from"]) == [
            "fr221_218",
            "bi213_440",
            "pb209_eb",
        ]
        assert "component" not in combined.metadata

    @pytest.mark.parametrize(
        ("second", "error"),
        [
            ({}, "output keys"),
            ({"tot": np.ones((1, 2))}, "output shape"),
            ({"tot": np.ones(2)}, "output type"),
            (
                {
                    "tot": ProjectionResult(
                        np.ones(2), None, None, {"!start angle": "15.0"}
                    )
                },
                "grid mismatch",
            ),
        ],
    )
    def test_component_projection_checks(self, second, error):
        value = (
            np.ones(2)
            if error in {"output keys", "output shape"}
            else ProjectionResult(np.ones(2), None, None, {"start angle": "0"})
        )
        spectrum = physics.EmissionSpectrum("spec", [100.0], [1.0])
        components = (
            physics.EmissionComponent("first", spectrum),
            physics.EmissionComponent("second", spectrum),
        )
        src = np.ones((1, 1, 1))
        with pytest.raises(ValueError, match=error):
            physics.run_multi_component(
                lambda name, *_: {"tot": value} if name == "first" else second,
                components,
                src,
                src,
                (2.0, 2.0, 2.0),
                total_activity_mbq=1.0,
            )

    def test_configure_simind_spectrum_discrete_and_continuous(self, tmp_path: Path):
        conn = SimindPythonConnector(
            configs.get("AnyScan.yaml"), str(tmp_path), "ac225"
        )
        conn.add_config_value(84, ScoringRoutine.SCATTWIN.value)
        disc = physics.EmissionSpectrum(
            "fr221", [218.0], [0.114], mode="discrete", bin_width_kev=None
        )
        out = physics.configure_simind_spectrum(
            conn,
            disc,
            window_low_kev=(196.0,),
            window_high_kev=(240.0,),
            energy_kev=218.0,
            backscatter_cm=8.0,
            collimator="ma-hegp",
        )
        assert out.is_file()
        assert "CONTINUOUS" not in out.read_text(encoding="utf-8")
        assert conn.runtime_switches.switches["FI"] == "fr221"
        assert conn.runtime_switches.switches["CC"] == "ma-hegp"
        assert conn.config.get_value(1) == pytest.approx(-218.0)
        assert conn.config.get_value(83) == pytest.approx(0.0)
        assert conn.config.get_value(11) == pytest.approx(8.0)
        assert conn.config.get_flag(7) is True


def test_simind_isotope_files_are_used_by_name(tmp_path: Path):
    conn = SimindPythonConnector(configs.get("Example.yaml"), tmp_path, "chain")
    windows = dict(window_low_kev=[196.0], window_high_kev=[240.0])
    assert physics.configure_simind_spectrum(conn, "fr221", **windows) is None
    assert conn.runtime_switches.switches["FI"] == "fr221"
    assert not list(tmp_path.glob("*.isd"))

    calls = []

    def run(name, source, spectrum, activity_mbq):
        calls.append((name, spectrum, activity_mbq))
        return {"tot_w1": np.full(2, activity_mbq)}

    act = np.ones((3, 3, 3))
    result = physics.run_multi_component(
        run,
        [
            physics.EmissionComponent("fr221", "fr221"),
            physics.EmissionComponent("tl209", "tl209", activity_weight=0.0209),
        ],
        act,
        act,
        (4.0,) * 3,
        total_activity_mbq=10.0,
    )
    assert calls == [("fr221", "fr221", 10.0), ("tl209", "tl209", pytest.approx(0.209))]
    np.testing.assert_allclose(result.total_outputs["tot_w1"], 10.209)


@pytest.mark.parametrize("component", ["eb", "ib", "ebib"])
def test_bremsstrahlung_component_metadata_matches_selected_spectrum(component):
    spec = physics.build_bremsstrahlung_spectrum(
        isd_calculator.calculate("p32", [(1710.7, 1.0)], daughter_z=16), component
    )
    eb, ib = spec.metadata["eb_yield"], spec.metadata["ib_yield"]
    np.testing.assert_allclose(spec.yields_per_decay, eb + ib)
    if component == "eb":
        assert np.all(ib == 0)
    elif component == "ib":
        assert np.all(eb == 0)
    else:
        assert np.any(eb > 0) and np.any(ib > 0)


@pytest.mark.parametrize(
    "bad_args",
    [
        {"isd_prefix": "../escaped"},
        {"isd_prefix": "sub/file"},
        {"isd_prefix": "sub\\file"},
        {"window_low_kev": [250.0]},
        {"window_high_kev": [float("nan")]},
        {"energy_kev": float("nan")},
        {"energy_kev": 0.0},
        {"backscatter_cm": float("inf")},
        {"collimator": "invalid/path"},
    ],
)
def test_invalid_spectrum_configuration_preserves_files_and_config(tmp_path, bad_args):
    output = tmp_path / "out"
    conn = SimindPythonConnector(configs.get("AnyScan.yaml"), output, "test")
    spec = physics.EmissionSpectrum("existing", [100.0], [1.0])
    (output / "existing.isd").write_text("old spectrum")
    (output / "test.win").write_text("old window")
    (tmp_path / "escaped.isd").write_text("outside")
    old_config = copy.deepcopy(conn.config.__dict__)
    old_switches = conn.runtime_switches.switches.copy()
    kwargs = dict(window_low_kev=[75.0], window_high_kev=[225.0])
    kwargs.update(bad_args)
    with pytest.raises(ValueError):
        physics.configure_simind_spectrum(conn, spec, **kwargs)
    assert conn.config.__dict__ == old_config
    assert conn.runtime_switches.switches == old_switches
    assert (output / "existing.isd").read_text() == "old spectrum"
    assert (output / "test.win").read_text() == "old window"
    assert (tmp_path / "escaped.isd").read_text() == "outside"
    assert {p.name for p in output.iterdir()} == {"existing.isd", "test.win"}


def test_invalid_spectrum_name_cannot_escape_output_dir(tmp_path):
    output = tmp_path / "out"
    conn = SimindPythonConnector(configs.get("AnyScan.yaml"), output, "test")
    spec = physics.EmissionSpectrum("../escaped", [100.0], [1.0])
    with pytest.raises(ValueError, match="simple file stem"):
        physics.configure_simind_spectrum(
            conn, spec, window_low_kev=[75.0], window_high_kev=[225.0]
        )
    assert not (tmp_path / "escaped.isd").exists()


def test_configure_spectrum_accepts_numpy_windows_and_signed_energy(tmp_path):
    conn = SimindPythonConnector(configs.get("AnyScan.yaml"), tmp_path, "test")
    spec = physics.EmissionSpectrum("spectrum", [140.0], [1.0])
    path = physics.configure_simind_spectrum(
        conn,
        spec,
        window_low_kev=np.array([120.0, 150.0]),
        window_high_kev=np.array([145.0, 180.0]),
        energy_kev=-140.0,
    )
    assert path == tmp_path / "spectrum.isd"
    assert conn.config.get_value(1) == -140.0
    assert (tmp_path / "test.win").read_text().splitlines() == [
        "120.0,145.0,0",
        "150.0,180.0,0",
    ]
