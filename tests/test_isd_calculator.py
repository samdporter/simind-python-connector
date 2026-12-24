"""Tests for the bremsstrahlung calculator."""

import numpy as np
import pytest

from simind_python_connector import isd_calculator, physics


pytestmark = pytest.mark.unit


@pytest.fixture(scope="module")
def y90():
    return isd_calculator.calculate(
        "y90", [(2278.5, 1.0)], daughter_z=40, unique_first_forbidden=True
    )


def _per_kev(table, values, kev):
    centres = table.eb_spectrum_kev + table.bin_width_kev / 2.0
    keep = values > 0
    log = np.interp(np.log(kev), np.log(centres[keep]), np.log(values[keep]))
    return np.exp(log) / table.bin_width_kev


def test_y90_beta_spectrum_mean_energy():
    energy, betas = isd_calculator.beta_spectrum(
        [(2278.5, 1.0)], 40, unique_first_forbidden=True
    )
    assert betas.sum() == pytest.approx(1.0)
    assert (energy * betas).sum() == pytest.approx(933.0, abs=8.0)


def test_y90_distances_match_direct_geant4_run(y90):
    # Geant4 run of the whole Y-90 beta spectrum: within 1, 2, ... 8 mm.
    direct = [0.251, 0.475, 0.659, 0.798, 0.893, 0.952, 0.982, 0.995]
    cdf = y90.eb_range_cdf
    within = np.interp(np.arange(1, 9) / 10.0, cdf.r_water_cm, cdf.cdf)
    np.testing.assert_allclose(within, direct, atol=0.005)


def test_y90_external_matches_gate_fasty90(y90):
    # GateSourceFastY90Tables.cc, water: EB photons / keV / decay.
    kev = np.array([50.0, 100.0, 150.0, 200.0, 300.0, 500.0, 1000.0])
    gate = [2.578e-4, 9.842e-5, 5.250e-5, 3.220e-5, 1.507e-5, 4.857e-6, 5.357e-7]
    ours = _per_kev(y90, y90.eb_photons_per_decay, kev)
    np.testing.assert_allclose(ours, gate, rtol=0.06)


def test_y90_against_lim_2018(y90):
    # Lim et al. (2018), Table 2, water: photons / keV / decay.
    kev = np.array([50.0, 100.0, 150.0, 200.0, 500.0, 1000.0])
    lim_eb = np.array([3.67e-4, 1.22e-4, 6.15e-5, 3.69e-5, 5.13e-6, 5.07e-7])
    lim_total = np.array([4.66e-4, 1.66e-4, 8.85e-5, 5.55e-5, 1.01e-5, 1.55e-6])
    eb = _per_kev(y90, y90.eb_photons_per_decay, kev)
    ib = _per_kev(y90, y90.ib_photons_per_decay, kev)
    # The EB share is what the Y-90 model uses.
    np.testing.assert_allclose(eb / (eb + ib), lim_eb / lim_total, atol=0.12)
    np.testing.assert_allclose(ib / (lim_total - lim_eb), 0.68, atol=0.05)


def test_lower_beta_energy_means_fewer_photons_closer_to_the_decay(y90):
    p32 = isd_calculator.calculate("p32", [(1710.7, 1.0)], daughter_z=16)
    lu177 = isd_calculator.calculate(
        "lu177", [(498.3, 0.794), (385.3, 0.09), (176.5, 0.116)], daughter_z=72
    )
    photons = [table.eb_photons_per_decay.sum() for table in (y90, p32, lu177)]
    distance = [table.eb_range_cdf.mean_radius_mm for table in (y90, p32, lu177)]
    assert photons == sorted(photons, reverse=True)
    assert distance == sorted(distance, reverse=True)
    assert distance[-1] < 0.6


def test_command_line_writes_isd(tmp_path, capsys):
    path = tmp_path / "p32.isd"
    isd_calculator.main(
        ["p32", "--daughter-z", "16", "--branch", "1710.7", "1", "--output", str(path)]
    )
    assert str(path) in capsys.readouterr().out
    spectrum = physics.read_isd(path)
    table = isd_calculator.calculate("p32", [(1710.7, 1.0)], daughter_z=16)
    total = table.eb_photons_per_decay + table.ib_photons_per_decay
    np.testing.assert_allclose(spectrum.yields_per_decay, total, rtol=1e-4)
    assert spectrum.bin_width_kev == 10.0


def test_read_isd_by_name_and_as_lines(tmp_path, monkeypatch):
    smc_dir = tmp_path / "smc_dir"
    smc_dir.mkdir()
    (smc_dir / "fr221.isd").write_text("# comment\nhalflife:0.08\n218.12 0.1142\n")
    monkeypatch.delenv("SIMIND_SMC_DIR", raising=False)
    monkeypatch.setenv("SMC_DIR", str(smc_dir))
    spectrum = physics.read_isd("fr221")
    assert spectrum.mode == "discrete"
    assert spectrum.energies_kev.tolist() == [218.12]
    assert spectrum.yields_per_decay.tolist() == [0.1142]
    (tmp_path / "empty.isd").write_text("# nothing\n")
    with pytest.raises(ValueError, match="no photon energies"):
        physics.read_isd(tmp_path / "empty.isd")


@pytest.mark.parametrize(
    "branches, daughter_z, match",
    [
        ([], 40, "empty"),
        ([(2278.5, 1.0)], 0, "daughter_z"),
        ([(3000.0, 1.0)], 40, "maximum beta energy"),
        ([(1000.0, -1.0)], 40, "betas per decay"),
    ],
)
def test_invalid_arguments(branches, daughter_z, match):
    with pytest.raises(ValueError, match=match):
        isd_calculator.calculate("bad", branches, daughter_z=daughter_z)
