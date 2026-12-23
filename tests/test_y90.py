"""Unit tests for the pure-NumPy Y-90 bremsstrahlung physics module and v8 guards."""

from __future__ import annotations

import warnings
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest

from simind_python_connector import (
    ProjectionResult,
    SimindPythonConnector,
    configs,
    y90,
)
from simind_python_connector.core.types import ScoringRoutine


pytestmark = pytest.mark.unit


class TestY90Spectrum:
    def test_ebib_eb_ib_yields_above_30_kev(self):
        eb = y90.build_y90_spectrum("eb")
        ib = y90.build_y90_spectrum("ib")
        ebib = y90.build_y90_spectrum("ebib")

        assert eb.energies_kev.shape == (198,)
        assert eb.energies_kev[0] == pytest.approx(30.0)
        assert eb.energies_kev[-1] == pytest.approx(2000.0)
        assert eb.photons_per_decay == pytest.approx(0.033398, rel=1e-4)
        assert ib.photons_per_decay == pytest.approx(0.013412, rel=1e-3)
        assert ebib.photons_per_decay == pytest.approx(0.046810, rel=1e-3)
        np.testing.assert_allclose(ebib.total_yield, eb.total_yield + ib.total_yield)

    def test_ib_scale_zero_reproduces_eb_only(self):
        eb = y90.build_y90_spectrum("eb")
        ebib_zero = y90.build_y90_spectrum("ebib", ib_scale=0.0)
        np.testing.assert_allclose(ebib_zero.total_yield, eb.total_yield, rtol=1e-12)
        assert ebib_zero.ib_photons_per_decay == pytest.approx(0.0)

    def test_min_energy_truncation_and_window_fraction(self):
        full = y90.build_y90_spectrum("ebib")
        trunc = y90.build_y90_spectrum("ebib", min_energy_kev=60.0)
        assert trunc.energies_kev[0] == pytest.approx(60.0)
        assert trunc.photons_per_decay < full.photons_per_decay
        frac_full = full.ib_fraction_in_window(75.0, 225.0)
        frac_trunc = trunc.ib_fraction_in_window(75.0, 225.0)
        assert frac_full == pytest.approx(frac_trunc, rel=1e-12)
        assert 0.25 < frac_full < 0.35

    def test_format_isd_omits_bremsstrahlung_cpd_header(self, tmp_path: Path):
        spec = y90.build_y90_spectrum("ebib", min_energy_kev=60.0)
        text = spec.format_isd()
        assert text.startswith("CONTINUOUS=10.0\n")
        assert "BREMSSTRAHLUNG" not in text.upper()
        assert ".cpd" not in text.lower()
        out = spec.write_isd(tmp_path / "custom_y90.isd")
        assert out.read_text(encoding="utf-8") == text

    def test_invalid_arguments_raise(self):
        with pytest.raises(ValueError, match="component"):
            y90.build_y90_spectrum("unknown")
        with pytest.raises(ValueError, match="ib_scale"):
            y90.build_y90_spectrum(ib_scale=-0.1)
        with pytest.raises(ValueError, match="max_energy_kev"):
            y90.build_y90_spectrum(min_energy_kev=100.0, max_energy_kev=50.0)


class TestTissueEbYield:
    def test_density_curve_matches_lim2018_and_icru44(self):
        rho = np.array([0.0, 0.26, 0.95, 1.00, 1.08, 1.465, 1.85, 2.10])
        mult = y90.tissue_eb_yield_from_density(rho)
        assert mult.shape == rho.shape
        np.testing.assert_allclose(mult[:5], 1.0)
        assert mult[6] == pytest.approx(1.62, rel=1e-6)
        assert mult[4] < mult[5] < mult[6] < mult[7]

    def test_hu_curve_with_and_without_adipose(self):
        hu = np.array([-1000.0, -70.0, 0.0, 120.0, 1500.0])
        with_ad = y90.tissue_eb_yield_from_hu(hu, include_adipose=True)
        no_ad = y90.tissue_eb_yield_from_hu(hu, include_adipose=False)
        assert with_ad[1] == pytest.approx(0.85, rel=1e-6)
        assert no_ad[1] == pytest.approx(1.00, rel=1e-6)
        assert with_ad[2] == pytest.approx(1.00)
        assert with_ad[4] == pytest.approx(1.62)


class TestIsotropicBetaRange:
    @staticmethod
    def _mean_radius_mm(vol: np.ndarray, center: tuple[int, int, int], vox_mm: float):
        iz, iy, ix = np.indices(vol.shape)
        r = np.sqrt(
            (iz - center[0]) ** 2 + (iy - center[1]) ** 2 + (ix - center[2]) ** 2
        )
        total = float(vol.sum())
        return float((vol * r).sum() / total) * vox_mm

    @staticmethod
    def _centroid_offset(vol: np.ndarray, center: tuple[int, int, int]):
        iz, iy, ix = np.indices(vol.shape)
        total = float(vol.sum())
        return (
            float((vol * (iz - center[0])).sum() / total),
            float((vol * (iy - center[1])).sum() / total),
            float((vol * (ix - center[2])).sum() / total),
        )

    def test_uniform_water_isotropic_zero_bias_and_mass_conserved(self):
        shape = (31, 31, 31)
        c = (15, 15, 15)
        vox = 2.0
        act = np.zeros(shape, dtype=np.float32)
        act[c] = 1.0
        rho = np.ones(shape, dtype=np.float32)

        maps = y90.apply_isotropic_beta_range(act, rho, (vox, vox, vox))
        dz, dy, dx = self._centroid_offset(maps.eb_map, c)
        assert abs(dz) < 1e-6
        assert abs(dy) < 1e-6
        assert abs(dx) < 1e-6
        assert maps.eb_map.sum() == pytest.approx(1.0, abs=1e-2)
        assert maps.eb_activity_scale == pytest.approx(1.0, abs=1e-2)
        mean_r = self._mean_radius_mm(maps.eb_map, c, vox)
        assert 2.0 <= mean_r <= 3.1

    def test_lung_expands_range_and_bone_boosts_yield_and_shrinks_range(self):
        shape = (41, 41, 41)
        c = (20, 20, 20)
        vox = 2.0
        act = np.zeros(shape, dtype=np.float32)
        act[c] = 1.0

        m_water = y90.apply_isotropic_beta_range(
            act, np.ones(shape, dtype=np.float32), (vox,) * 3
        )
        m_lung = y90.apply_isotropic_beta_range(
            act, np.full(shape, 0.26, dtype=np.float32), (vox,) * 3
        )
        m_bone = y90.apply_isotropic_beta_range(
            act, np.full(shape, 1.85, dtype=np.float32), (vox,) * 3
        )

        r_water = self._mean_radius_mm(m_water.eb_map, c, vox)
        r_lung = self._mean_radius_mm(m_lung.eb_map, c, vox)
        r_bone = self._mean_radius_mm(m_bone.eb_map, c, vox)

        assert r_lung > 3.0 * r_water
        assert m_lung.eb_map.sum() == pytest.approx(1.0, abs=0.03)
        assert r_bone < 0.70 * r_water
        assert m_bone.eb_activity_scale == pytest.approx(1.62, rel=0.02)
        assert m_bone.ib_activity_scale == pytest.approx(1.0)
        expected_comb = m_bone.ib_fraction + (1.0 - m_bone.ib_fraction) * 1.62
        assert m_bone.combined_activity_scale == pytest.approx(expected_comb, rel=0.02)

    def test_air_voxels_receive_zero_eb(self):
        shape = (21, 21, 21)
        act = np.zeros(shape, dtype=np.float32)
        act[10, 10, 10] = 1.0
        rho = np.zeros(shape, dtype=np.float32)
        rho[:, :, :11] = 1.0  # x >= 11 is air

        maps = y90.apply_isotropic_beta_range(act, rho, (2.0, 2.0, 2.0))
        assert float(maps.eb_map[:, :, 11:].sum()) == 0.0
        assert float(maps.eb_map[:, :, :11].sum()) > 0.0
        legacy = y90.apply_isotropic_beta_range(
            act, rho, (2.0, 2.0, 2.0), legacy_transport=True
        )
        assert float(legacy.eb_map[:, :, 11].sum()) > 0.0

    def test_pure_ib_returns_unblurred_activity(self):
        act = np.zeros((11, 11, 11), dtype=np.float32)
        act[5, 5, 5] = 3.5
        rho = np.ones_like(act)
        maps = y90.apply_isotropic_beta_range(
            act, rho, (2.0, 2.0, 2.0), ib_fraction=1.0
        )
        np.testing.assert_array_equal(maps.combined_map, act)
        assert maps.eb_activity_scale == 0.0
        assert maps.ib_activity_scale == 1.0


class TestConnectorHelpersAndV8Guardrails:
    def test_configure_y90_simind_writes_isd_and_sets_config(self, tmp_path: Path):
        conn = SimindPythonConnector(
            configs.get("AnyScan.yaml"), str(tmp_path), "y90_cfg"
        )
        spec = y90.configure_y90_simind(
            conn,
            component="ebib",
            min_energy_kev=60.0,
            window_low_kev=(75.0,),
            window_high_kev=(225.0,),
            backscatter_cm=8.0,
            collimator="ma-mlegp",
        )
        isd = tmp_path / "y90_ebib.isd"
        assert isd.is_file()
        assert "BREMSSTRAHLUNG" not in isd.read_text(encoding="utf-8").upper()
        assert conn.runtime_switches.switches["FI"] == "y90_ebib"
        assert conn.runtime_switches.switches["CC"] == "ma-mlegp"
        assert conn.config.get_value(1) == pytest.approx(-150.0)
        assert conn.config.get_value(83) == pytest.approx(0.0)
        assert conn.config.get_value(11) == pytest.approx(8.0)
        assert conn.config.get_flag(7) is True
        assert spec.energies_kev[0] == pytest.approx(60.0)

    def test_run_y90_two_component_scales_and_sums_projection_results(self):
        act = np.zeros((11, 11, 11), dtype=np.float32)
        act[5, 5, 5] = 1.0
        rho = np.full_like(act, 1.85)
        calls: list[tuple[str, float, str]] = []

        def fake_run(
            component: str, source: np.ndarray, spec: y90.Y90Spectrum, act_mbq
        ):
            calls.append((component, act_mbq, spec.component))
            val = np.full((2, 3, 3), act_mbq, dtype=np.float32)
            return {
                "tot_w1": ProjectionResult(
                    projection=val,
                    header_path=Path(f"{component}.h00"),
                    data_path=Path(f"{component}.a00"),
                    metadata={"component": component},
                )
            }

        res = y90.run_y90_two_component(
            fake_run, act, rho, (2.0, 2.0, 2.0), total_activity_mbq=100.0
        )
        assert [c[0] for c in calls] == ["eb", "ib"]
        assert [c[2] for c in calls] == ["eb", "ib"]
        assert calls[0][1] == pytest.approx(100.0 * res.maps.eb_activity_scale)
        assert calls[1][1] == pytest.approx(100.0)
        np.testing.assert_allclose(
            res.total_outputs["tot_w1"].projection,
            res.eb_outputs["tot_w1"].projection + res.ib_outputs["tot_w1"].projection,
        )

    def test_two_component_uses_truncated_yield_and_skips_zero_yield(self):
        act = np.ones((3, 3, 3))
        simulate = MagicMock(return_value={"tot": np.ones(2)})
        options = dict(
            total_activity_mbq=1.0,
            min_energy_kev=110.0,
            max_energy_kev=120.0,
        )
        res = y90.run_y90_two_component(simulate, act, act, (7.0,) * 3, **options)
        expected = y90.build_y90_spectrum(
            min_energy_kev=110.0, max_energy_kev=120.0
        ).ib_fraction_in_window(75.0, 225.0)
        assert res.maps.ib_fraction == pytest.approx(expected)
        assert simulate.call_count == 2

        simulate.reset_mock()
        res = y90.run_y90_two_component(
            simulate, act, act, (7.0,) * 3, ib_scale=0.0, **options
        )
        simulate.assert_called_once()
        assert simulate.call_args.args[0] == "eb"
        assert res.maps.ib_fraction == 0.0
        assert res.ib_outputs == {}
        np.testing.assert_array_equal(res.total_outputs["tot"], res.eb_outputs["tot"])

        simulate.reset_mock()
        with pytest.raises(ValueError, match="No photon yield in energy window"):
            y90.run_y90_two_component(
                simulate, act, act, (7.0,) * 3, window_kev=(75.0, 100.0), **options
            )
        simulate.assert_not_called()

    def _make_mocked_connector(self, tmp_path: Path, prefix: str = "g"):
        conn = SimindPythonConnector(
            configs.get("AnyScan.yaml"),
            str(tmp_path),
            prefix,
            simind_version=8,
        )
        conn.add_config_value(84, ScoringRoutine.SCATTWIN.value)
        conn.set_energy_windows([75.0], [225.0], [0])
        conn.executor = MagicMock()
        conn._ensure_interfile_headers = MagicMock(return_value=[])
        conn._load_projection_outputs = MagicMock(return_value={})
        return conn

    def test_v8_warns_on_index_83_cutoff(self, tmp_path: Path):
        conn = self._make_mocked_connector(tmp_path, "warn83")
        conn.add_config_value(83, 55.0)
        with pytest.warns(UserWarning, match="Index 83.*MaxScatterOrder"):
            conn.run()

    def test_v8_warns_on_bremsstrahlung_cpd_header(self, tmp_path: Path):
        conn = self._make_mocked_connector(tmp_path, "warncpd")
        (tmp_path / "bad_y90.isd").write_text(
            "BREMSSTRAHLUNG=y90.cpd\nCONTINUOUS=10.0\n1.0E+02\t1.0E-03\n",
            encoding="utf-8",
        )
        conn.add_config_value(1, -150.0)
        conn.add_config_value(83, 0.0)
        conn.add_runtime_switch("FI", "bad_y90")
        with pytest.warns(UserWarning, match="BREMSSTRAHLUNG=.*-Y"):
            conn.run()

    def test_v8_clean_y90_spectrum_emits_no_guardrail_warnings(self, tmp_path: Path):
        conn = self._make_mocked_connector(tmp_path, "cleany90")
        conn.add_config_value(84, ScoringRoutine.SCATTWIN.value)
        y90.configure_y90_simind(
            conn,
            component="ebib",
            min_energy_kev=60.0,
            window_low_kev=(75.0,),
            window_high_kev=(225.0,),
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            conn.run()
        assert not [
            w
            for w in caught
            if "Index 83" in str(w.message) or "BREMSSTRAHLUNG=" in str(w.message)
        ]
