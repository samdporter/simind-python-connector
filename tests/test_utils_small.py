import math

import numpy as np
import pytest

from simind_python_connector.utils.simind_utils import (
    create_window_file,
    validate_energy_windows,
)


@pytest.mark.unit
def test_create_window_file_writes_expected_lines(tmp_path):
    win_stem = tmp_path / "energy"
    create_window_file(140.0, 160.0, 0, output_filename=str(win_stem))

    win_file = win_stem.with_suffix(".win")
    assert win_file.exists()
    assert win_file.read_text() == "140.0,160.0,0\n"


@pytest.mark.unit
def test_create_window_file_rejects_empty_windows(tmp_path):
    with pytest.raises(ValueError, match="provided"):
        create_window_file([], [], [], output_filename=str(tmp_path / "w"))


@pytest.mark.unit
def test_create_window_file_rejects_mismatched_lengths(tmp_path):
    with pytest.raises(ValueError, match="same length"):
        create_window_file([120, 130], [140], [0], output_filename=str(tmp_path / "w"))


@pytest.mark.unit
def test_create_window_file_rejects_inverted_bounds(tmp_path):
    with pytest.raises(ValueError, match="lower"):
        create_window_file([150.0], [140.0], [0], output_filename=str(tmp_path / "w"))
    with pytest.raises(ValueError, match="lower"):
        create_window_file([140.0], [140.0], [0], output_filename=str(tmp_path / "w"))


@pytest.mark.unit
def test_create_window_file_rejects_non_finite_bounds(tmp_path):
    for bad in (math.nan, math.inf, -math.inf):
        with pytest.raises(ValueError, match="finite"):
            create_window_file([bad], [160.0], [0], output_filename=str(tmp_path / "w"))
        with pytest.raises(ValueError, match="finite"):
            create_window_file([120.0], [bad], [0], output_filename=str(tmp_path / "w"))


@pytest.mark.unit
def test_create_window_file_rejects_negative_scatter_orders(tmp_path):
    with pytest.raises(ValueError, match="[Ss]catter"):
        create_window_file([120.0], [140.0], [-1], output_filename=str(tmp_path / "w"))


@pytest.mark.unit
def test_create_window_file_rejects_non_integral_scatter_orders(tmp_path):
    with pytest.raises(ValueError, match="[Ss]catter"):
        create_window_file([120.0], [140.0], [1.5], output_filename=str(tmp_path / "w"))


@pytest.mark.unit
def test_create_window_file_overwrites_existing(tmp_path):
    win_file = tmp_path / "overwrite.win"
    win_file.write_text("old contents")

    create_window_file([120], [140], [1], output_filename=str(win_file))

    contents = win_file.read_text()
    assert contents != "old contents"
    assert "120.0,140.0,1" in contents


@pytest.mark.unit
def test_validate_energy_windows_handles_0d_ndarray_and_rejects_bool_str_nonfinite():
    lower, upper, orders = validate_energy_windows(
        np.array(126.0), np.array(154.0), np.array(0)
    )
    assert (lower, upper, orders) == ([126.0], [154.0], [0])

    for bad_args in (
        (True, 150.0, 0),
        (120.0, True, 0),
        (120.0, 150.0, True),
        ([True], [150.0], [0]),
        ([120.0], [150.0], [False]),
        ("120", 150.0, 0),
        (["120"], [150.0], [0]),
        (120.0, 150.0, "0"),
        ([120.0], [150.0], ["0"]),
        (120.0, 150.0, math.inf),
        (120.0, 150.0, math.nan),
    ):
        with pytest.raises(ValueError):
            validate_energy_windows(*bad_args)


@pytest.mark.unit
def test_create_window_file_accepts_pathlike(tmp_path):
    win_stem = tmp_path / "path_energy"
    create_window_file([126.0], [154.0], [0], output_filename=win_stem)

    win_file = win_stem.with_suffix(".win")
    assert win_file.read_text() == "126.0,154.0,0\n"
