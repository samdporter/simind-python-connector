"""Window yield integration for discrete lines and continuous ISD bins."""

import numpy as np
import pytest

from examples._spectral import load_isd_spectrum, spectrum_yield_in_window
from simind_python_connector.physics import EmissionSpectrum


@pytest.mark.unit
def test_continuous_yield_uses_fractional_bin_overlap(tmp_path):
    path = tmp_path / "continuum.isd"
    path.write_text("CONTINUOUS=10.0\n50 1.0\n60 2.0\n", encoding="utf-8")
    spectrum = load_isd_spectrum(path)

    assert spectrum.bin_width_kev == 10.0
    assert spectrum_yield_in_window(spectrum, 50.0, 70.0) == pytest.approx(3.0)
    assert spectrum_yield_in_window(spectrum, 55.0, 65.0) == pytest.approx(1.5)
    assert spectrum_yield_in_window(spectrum, 52.0, 58.0) == pytest.approx(0.6)


@pytest.mark.unit
def test_adjacent_continuous_windows_conserve_yield(tmp_path):
    path = tmp_path / "continuum.isd"
    path.write_text("CONTINUOUS=10\n50 1\n60 2\n", encoding="utf-8")
    spectrum = load_isd_spectrum(path)

    left = spectrum_yield_in_window(spectrum, 50.0, 55.0)
    right = spectrum_yield_in_window(spectrum, 55.0, 70.0)
    assert left + right == pytest.approx(spectrum_yield_in_window(spectrum, 50, 70))
    assert left + right == pytest.approx(3.0)


@pytest.mark.unit
def test_continuous_width_does_not_require_matching_row_spacing(tmp_path):
    path = tmp_path / "continuous_half_steps.isd"
    path.write_text("CONTINUOUS=10.0\n5 1\n10 2\n15 3\n", encoding="utf-8")

    spectrum = load_isd_spectrum(path)

    assert spectrum.bin_width_kev == 10.0
    assert spectrum_yield_in_window(spectrum, 5.0, 25.0) == pytest.approx(6.0)


@pytest.mark.unit
def test_discrete_yield_keeps_inclusive_point_selection():
    spectrum = EmissionSpectrum(
        "lines",
        np.array([50.0, 60.0, 70.0]),
        np.array([1.0, 2.0, 4.0]),
    )

    assert spectrum_yield_in_window(spectrum, 50.0, 60.0) == pytest.approx(3.0)
    assert spectrum_yield_in_window(spectrum, 50.1, 59.9) == pytest.approx(0.0)


@pytest.mark.unit
@pytest.mark.parametrize(
    "header",
    [
        "CONTINUOUS",
        "CONTINUOUS=",
        "CONTINUOUS=bad",
        "CONTINUOUS=nan",
        "CONTINUOUS=inf",
        "CONTINUOUS=0",
        "CONTINUOUS=-1",
    ],
)
def test_load_isd_rejects_invalid_continuous_width(tmp_path, header):
    path = tmp_path / "invalid.isd"
    path.write_text(f"{header}\n50 1\n", encoding="utf-8")

    with pytest.raises(ValueError, match="CONTINUOUS"):
        load_isd_spectrum(path)


@pytest.mark.unit
def test_continuous_width_round_trips_through_isd_writer(tmp_path):
    source = EmissionSpectrum(
        "fractional_width",
        np.array([50.0, 52.5]),
        np.array([1.0, 2.0]),
        bin_width_kev=2.5,
    )
    path = source.write_isd(tmp_path / "fractional_width.isd")
    loaded = load_isd_spectrum(path)

    assert loaded.bin_width_kev == pytest.approx(2.5)
    assert loaded.energies_kev == pytest.approx(source.energies_kev)
    assert loaded.yields_per_decay == pytest.approx(source.yields_per_decay)
    assert spectrum_yield_in_window(loaded, 51.25, 53.75) == pytest.approx(1.5)
