"""DICOM conversion tests for the acquisition builder (no SIRF/STIR needed)."""

import warnings
from pathlib import Path

import numpy as np
import pydicom
import pytest
from pydicom.dataset import Dataset, FileDataset, FileMetaDataset

from simind_python_connector.builders.acquisition_builder import (
    STIRSPECTAcquisitionDataBuilder,
)


pytestmark = pytest.mark.unit


def _make_dicom(
    path: Path,
    frames: int,
    rows: int = 4,
    cols: int = 5,
    with_rotation: bool = True,
    with_time: bool = True,
    with_energy_windows: bool = True,
    start_angle: float = 180,
    detectors: int | None = None,
    frames_in_rotation: int | None = None,
    rotations: int | None = None,
    acquisition_duration: float | None = None,
    rotation_specs: list[tuple[int, int]] | None = None,
    angular_view_vector: list[int] | None = None,
    rotation_vector: list[int] | None = None,
    energy_window_vector: list[int] | None = None,
    energy_window_count: int = 1,
) -> Path:
    """Write a minimal NM DICOM file exercising the builder's parsing."""
    file_meta = FileMetaDataset()
    file_meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.20"
    file_meta.MediaStorageSOPInstanceUID = "1.2.3"
    file_meta.TransferSyntaxUID = pydicom.uid.ImplicitVRLittleEndian

    ds = FileDataset(str(path), {}, file_meta=file_meta, preamble=b"\0" * 128)
    ds.Modality = "NM"
    ds.SOPClassUID = file_meta.MediaStorageSOPClassUID
    ds.SOPInstanceUID = file_meta.MediaStorageSOPInstanceUID
    ds.Rows = rows
    ds.Columns = cols
    ds.PixelSpacing = [1.5, 2.0]
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.BitsAllocated = 16
    ds.BitsStored = 16
    ds.HighBit = 15
    ds.PixelRepresentation = 0
    if frames > 1:
        ds.NumberOfFrames = frames

    pixel = np.arange(frames * rows * cols, dtype=np.uint16).reshape(frames, rows, cols)
    ds.PixelData = pixel.tobytes()
    if detectors is not None:
        ds.NumberOfDetectors = detectors
    if frames_in_rotation is not None:
        ds.NumberOfFramesInRotation = frames_in_rotation
    if rotations is not None:
        ds.NumberOfRotations = rotations
    if acquisition_duration is not None:
        ds.AcquisitionDuration = acquisition_duration
    if angular_view_vector is not None:
        ds.AngularViewVector = angular_view_vector
    if rotation_vector is not None:
        ds.RotationVector = rotation_vector
    if energy_window_vector is not None:
        ds.EnergyWindowVector = energy_window_vector
    if energy_window_count > 1:
        ds.NumberOfEnergyWindows = energy_window_count

    if with_rotation:
        rot = Dataset()
        rot.StartAngle = start_angle
        rot.ScanArc = 360
        rot.RotationDirection = "CW"
        if rotation_specs is not None:
            rot.NumberOfFramesInRotation = rotation_specs[0][0]
            rot.ActualFrameDuration = rotation_specs[0][1]
        elif with_time:
            from pydicom.dataelem import DataElement

            # ActualFrameDuration (0018,1242), in ms
            rot[(0x0018, 0x1242)] = DataElement((0x0018, 0x1242), "IS", 500)
        rotations_sequence = [rot]
        if rotation_specs is not None:
            rotations_sequence = []
            for frames_in_rotation, frame_duration_ms in rotation_specs:
                item = Dataset()
                item.StartAngle = start_angle
                item.ScanArc = 360
                item.RotationDirection = "CW"
                item.NumberOfFramesInRotation = frames_in_rotation
                item.ActualFrameDuration = frame_duration_ms
                rotations_sequence.append(item)
        ds.RotationInformationSequence = rotations_sequence

    if with_energy_windows:
        window_range = Dataset()
        window_range.EnergyWindowLowerLimit = 126.0
        window_range.EnergyWindowUpperLimit = 154.0
        window_item = Dataset()
        window_item.EnergyWindowRangeSequence = [window_range]
        windows = [window_item]
        for _ in range(energy_window_count - 1):
            other_range = Dataset()
            other_range.EnergyWindowLowerLimit = 154.0
            other_range.EnergyWindowUpperLimit = 180.0
            other_item = Dataset()
            other_item.EnergyWindowRangeSequence = [other_range]
            windows.append(other_item)
        ds.EnergyWindowInformationSequence = windows

    ds.save_as(path, write_like_original=False)
    return path


def _new_builder() -> STIRSPECTAcquisitionDataBuilder:
    return STIRSPECTAcquisitionDataBuilder()


def test_single_frame_dicom_populates_header_and_pixels(tmp_path: Path):
    dicom_path = _make_dicom(tmp_path / "single.dcm", frames=1)

    builder = _new_builder()
    with pytest.warns(UserWarning, match="NumberOfFrames"):
        builder.update_header_from_dicom(str(dicom_path))

    assert builder.header["!matrix size [1]"] == "5"
    assert builder.header["!matrix size [2]"] == "4"
    assert builder.header["scaling factor (mm/pixel) [1]"] == "2.0"
    assert builder.header["scaling factor (mm/pixel) [2]"] == "1.5"
    assert builder.pixel_array is not None
    assert builder.pixel_array.ndim == 4
    assert builder.pixel_array.shape == (1, 4, 1, 5)
    # Rows and columns keep their DICOM order, as in the vendor Interfile export.
    source = np.arange(20, dtype=np.uint16).reshape(4, 5)
    expected = source[np.newaxis, :, np.newaxis, :]
    assert np.array_equal(builder.pixel_array, expected)


def test_multiframe_pixels_keep_frame_row_column_order(tmp_path: Path):
    dicom_path = _make_dicom(tmp_path / "order.dcm", frames=3)

    builder = _new_builder()
    builder.update_header_from_dicom(str(dicom_path))

    pixel = np.arange(3 * 4 * 5, dtype=np.uint16).reshape(3, 4, 5)
    assert builder.pixel_array.shape == (1, 4, 3, 5)
    for frame in range(3):
        for row in range(4):
            for col in range(5):
                assert builder.pixel_array[0, row, frame, col] == pixel[frame, row, col]


def test_start_angle_preserves_fractional_degrees(tmp_path: Path):
    dicom_path = _make_dicom(tmp_path / "angle.dcm", frames=4, start_angle=22.5)

    builder = _new_builder()
    builder.update_header_from_dicom(str(dicom_path))

    assert float(builder.header["start angle"]) == 22.5


def test_fractional_acquisition_duration_is_preserved(tmp_path: Path):
    dicom_path = _make_dicom(tmp_path / "duration.dcm", frames=3)
    builder = _new_builder()
    builder.update_header_from_dicom(str(dicom_path))
    assert float(builder.header["!image duration (sec)[1]"]) == 1.5


def test_single_frame_pixels_match_explicit_one_frame_multiframe(tmp_path: Path):
    single = _new_builder()
    with pytest.warns(UserWarning, match="NumberOfFrames"):
        single.update_header_from_dicom(
            str(_make_dicom(tmp_path / "single.dcm", frames=1))
        )
    multi = _new_builder()
    multi.update_header_from_dicom(str(_make_dicom(tmp_path / "multi1.dcm", frames=1)))

    assert np.array_equal(single.pixel_array, multi.pixel_array)


def test_multiframe_dicom_sets_projection_count(tmp_path: Path):
    dicom_path = _make_dicom(tmp_path / "multi.dcm", frames=6)

    builder = _new_builder()
    builder.update_header_from_dicom(str(dicom_path))

    assert builder.header["!number of projections"] == "6"
    # 500 ms per projection * 6 projections
    assert builder.header["number of time frames"] == "1"
    assert builder.header["!image duration (sec)[1]"] == "3"


def test_nested_rotation_counts_define_elapsed_duration_with_multiple_detectors(
    tmp_path: Path,
):
    dicom_path = _make_dicom(
        tmp_path / "two_heads.dcm",
        frames=12,
        detectors=2,
        rotation_specs=[(6, 500), (6, 500)],
    )
    builder = _new_builder()
    builder.update_header_from_dicom(str(dicom_path))

    # Each RotationInformationSequence item explicitly specifies six angular
    # frames at 0.5 s, independent of the two detector frames stored per view.
    assert builder.header["!image duration (sec)[1]"] == "6"


def test_varying_nested_rotation_durations_sum_without_uniform_projection_time(
    tmp_path: Path,
):
    dicom_path = _make_dicom(
        tmp_path / "varying_rotations.dcm",
        frames=6,
        rotation_specs=[(4, 500), (2, 1000)],
    )
    builder = _new_builder()
    builder.update_header_from_dicom(str(dicom_path))

    assert builder.header["!image duration (sec)[1]"] == "4"
    assert "!time per projection (sec)[1]" not in builder.header


def test_explicit_acquisition_duration_overrides_frame_estimate(tmp_path: Path):
    dicom_path = _make_dicom(
        tmp_path / "explicit_duration.dcm", frames=4, acquisition_duration=2.25
    )
    builder = _new_builder()
    builder.update_header_from_dicom(str(dicom_path))

    assert builder.header["!image duration (sec)[1]"] == "2.25"


def test_energy_window_frames_retain_shared_exposure_positions(tmp_path: Path):
    dicom_path = _make_dicom(
        tmp_path / "parallel_windows.dcm",
        frames=8,
        with_time=False,
        energy_window_count=2,
        energy_window_vector=[1, 2, 1, 2, 1, 2, 1, 2],
        angular_view_vector=[1, 1, 2, 2, 3, 3, 4, 4],
        acquisition_duration=2,
    )
    builder = _new_builder()
    builder.update_header_from_dicom(str(dicom_path))

    assert builder.header["!image duration (sec)[1]"] == "2"
    assert builder.dicom_exposure_positions == [
        (1, 1),
        (1, 1),
        (1, 2),
        (1, 2),
        (1, 3),
        (1, 3),
        (1, 4),
        (1, 4),
    ]


@pytest.mark.parametrize(
    ("rotations", "rotation_specs"),
    [(2, None), (1, [(4, 500), (4, 500)])],
)
def test_missing_rotation_vector_does_not_assume_single_rotation(
    tmp_path: Path, rotations, rotation_specs
):
    dicom_path = _make_dicom(
        tmp_path / "multiple_rotations_no_vector.dcm",
        frames=8,
        rotations=rotations,
        rotation_specs=rotation_specs,
        with_time=False,
        energy_window_count=2,
        energy_window_vector=[1, 2] * 4,
        angular_view_vector=[1, 1, 2, 2, 3, 3, 4, 4],
        acquisition_duration=2,
    )
    builder = _new_builder()
    builder.update_header_from_dicom(str(dicom_path))

    assert builder.dicom_exposure_positions is None
    assert builder.header["!image duration (sec)[1]"] == "2"


def test_multidetector_frame_count_alone_does_not_guess_elapsed_duration(
    tmp_path: Path,
):
    dicom_path = _make_dicom(
        tmp_path / "two_heads_ambiguous.dcm", frames=12, detectors=2
    )
    builder = _new_builder()
    builder.update_header_from_dicom(str(dicom_path))

    assert "!image duration (sec)[1]" not in builder.header
    assert builder.header["!time per projection (sec)[1]"] == "0.5"


def test_reusing_builder_does_not_keep_previous_dicom_duration(tmp_path: Path):
    builder = _new_builder()
    timed = _make_dicom(tmp_path / "timed.dcm", frames=4)
    builder.update_header_from_dicom(str(timed))
    assert builder.header["!image duration (sec)[1]"] == "2"

    ambiguous = _make_dicom(tmp_path / "ambiguous.dcm", frames=12, detectors=2)
    builder.update_header_from_dicom(str(ambiguous))

    assert "!image duration (sec)[1]" not in builder.header
    assert "number of time frames" not in builder.header
    assert builder.header["!time per projection (sec)[1]"] == "0.5"


def test_reusing_builder_resets_missing_dicom_geometry_and_windows(tmp_path: Path):
    builder = _new_builder()
    builder.update_header({"start angle": "33", "Radius": "280"})
    first = _make_dicom(
        tmp_path / "geometry.dcm",
        frames=4,
        start_angle=22.5,
        energy_window_count=2,
    )
    builder.update_header_from_dicom(str(first))
    assert float(builder.header["start angle"]) == 22.5
    assert builder.header["!number of energy windows"] == "2"

    second = _make_dicom(
        tmp_path / "no_geometry.dcm",
        frames=2,
        with_rotation=False,
        with_energy_windows=False,
    )
    builder.update_header_from_dicom(str(second))

    assert builder.header["start angle"] == "33"
    assert builder.header["Radius"] == "280"
    assert builder.header["!direction of rotation"] == "CW"
    assert "orbit" not in builder.header
    assert "!number of energy windows" not in builder.header
    assert "energy window lower level[1]" not in builder.header
    assert builder.energy_windows == []


@pytest.mark.parametrize("bad_value", ["NaN", "Infinity"])
def test_non_finite_nested_rotation_timing_is_omitted(
    tmp_path: Path, monkeypatch, bad_value: str
):
    dicom_path = _make_dicom(tmp_path / "bad_timing.dcm", frames=4)
    dataset = pydicom.dcmread(dicom_path)
    rotation = dataset.RotationInformationSequence[0]
    # Bypass IS's constructor validation to exercise defensive parsing of a
    # malformed value returned by a DICOM reader.
    rotation[(0x0018, 0x1242)]._value = bad_value
    monkeypatch.setattr(
        "simind_python_connector.builders.acquisition_builder.pydicom.dcmread",
        lambda _path: dataset,
    )

    builder = _new_builder()
    builder.update_header_from_dicom(str(dicom_path))

    assert "!image duration (sec)[1]" not in builder.header
    assert "!time per projection (sec)[1]" not in builder.header


def test_missing_time_per_projection_preserves_other_metadata(tmp_path: Path):
    dicom_path = _make_dicom(tmp_path / "notime.dcm", frames=4, with_time=False)

    builder = _new_builder()
    builder.update_header_from_dicom(str(dicom_path))

    assert float(builder.header["start angle"]) == pytest.approx(180.0)
    assert builder.header["!direction of rotation"] in {"CW", "CCW"}
    assert float(builder.header["!extent of rotation"]) == pytest.approx(360.0)
    assert "!image duration (sec)[1]" not in builder.header
    assert "!time per projection (sec)[1]" not in builder.header


def test_missing_rotation_sequence_warns_but_keeps_pixel_data(tmp_path: Path):
    dicom_path = _make_dicom(tmp_path / "norot.dcm", frames=2, with_rotation=False)

    builder = _new_builder()
    with pytest.warns(UserWarning, match="Rotation Information"):
        builder.update_header_from_dicom(str(dicom_path))

    assert builder.pixel_array is not None


def test_missing_energy_windows_warns(tmp_path: Path):
    dicom_path = _make_dicom(
        tmp_path / "nowin.dcm", frames=2, with_energy_windows=False
    )

    builder = _new_builder()
    with pytest.warns(UserWarning, match="Energy Window"):
        builder.update_header_from_dicom(str(dicom_path))

    assert not hasattr(builder, "energy_windows") or not builder.energy_windows


def test_dicom_energy_window_vector_is_read(tmp_path: Path):
    dicom_path = _make_dicom(tmp_path / "vector.dcm", frames=4)
    ds = pydicom.dcmread(dicom_path)
    ds.EnergyWindowVector = [1, 2, 1, 2]
    ds.save_as(dicom_path)

    builder = _new_builder()
    builder.update_header_from_dicom(str(dicom_path))

    assert builder.energy_window_vector == [1, 2, 1, 2]


def test_dicom_non_integral_energy_window_vector_raises(tmp_path, monkeypatch):
    from simind_python_connector.builders import acquisition_builder as builder_mod

    dicom_path = _make_dicom(tmp_path / "bad_vector.dcm", frames=4)
    real_dcmread = pydicom.dcmread

    def dcmread_with_float_vector(path, *args, **kwargs):
        ds = real_dcmread(path, *args, **kwargs)
        with warnings.catch_warnings():
            # pydicom warns that a float cannot be assigned to the US VR, but
            # keeps it in memory, which is what the parser must reject.
            warnings.simplefilter("ignore", UserWarning)
            ds.EnergyWindowVector = [1, 1.5, 1, 2]
        return ds

    monkeypatch.setattr(builder_mod.pydicom, "dcmread", dcmread_with_float_vector)

    builder = _new_builder()
    with pytest.raises(ValueError, match="EnergyWindowVector"):
        builder.update_header_from_dicom(str(dicom_path))


def test_detector_info_without_tomo_view_offset_falls_back_to_radial_position(
    tmp_path: Path, monkeypatch
):
    from simind_python_connector.builders import acquisition_builder as builder_mod

    dicom_path = _make_dicom(tmp_path / "det_no_tvo.dcm", frames=2)
    real_dcmread = pydicom.dcmread

    def dcmread_det(path, *args, **kwargs):
        ds = real_dcmread(path, *args, **kwargs)
        ds.RotationInformationSequence[0].RadialPosition = 150.0
        ds.add_new((0x0055, 0x1022), "SQ", [Dataset()])
        return ds

    monkeypatch.setattr(builder_mod.pydicom, "dcmread", dcmread_det)
    builder = _new_builder()
    builder.update_header_from_dicom(str(dicom_path))

    assert builder.header["Radius"] == "150.0"
    assert builder.header["orbit"] == "circular"


def test_un_bytes_tomo_view_offset_not_iterated_as_mm(tmp_path: Path, monkeypatch):
    from simind_python_connector.builders import acquisition_builder as builder_mod

    dicom_path = _make_dicom(tmp_path / "un_tvo.dcm", frames=2)
    real_dcmread = pydicom.dcmread

    def dcmread_un(path, *args, **kwargs):
        ds = real_dcmread(path, *args, **kwargs)
        ds.RotationInformationSequence[0].RadialPosition = 175.0
        det = Dataset()
        det.add_new((0x0013, 0x101E), "UN", b"\x01\x02\x03\x04\x05\x06")
        ds.add_new((0x0055, 0x1022), "SQ", [det])
        return ds

    monkeypatch.setattr(builder_mod.pydicom, "dcmread", dcmread_un)
    builder = _new_builder()
    with pytest.warns(UserWarning, match="non-numeric Tomo View Offset"):
        builder.update_header_from_dicom(str(dicom_path))

    assert "Radii" not in builder.header
    assert builder.header["Radius"] == "175.0"


def test_none_actual_frame_duration_does_not_abort_rotation_parsing(
    tmp_path: Path, monkeypatch
):
    from pydicom.dataelem import DataElement

    from simind_python_connector.builders import acquisition_builder as builder_mod

    dicom_path = _make_dicom(tmp_path / "none_dur.dcm", frames=2, with_time=False)
    real_dcmread = pydicom.dcmread

    def dcmread_none_dur(path, *args, **kwargs):
        ds = real_dcmread(path, *args, **kwargs)
        rot = ds.RotationInformationSequence[0]
        rot[(0x0018, 0x1242)] = DataElement((0x0018, 0x1242), "IS", None)
        rot.RadialPosition = 160.0
        return ds

    monkeypatch.setattr(builder_mod.pydicom, "dcmread", dcmread_none_dur)
    builder = _new_builder()
    builder.update_header_from_dicom(str(dicom_path))

    assert "!image duration (sec)[1]" not in builder.header
    assert builder.header["Radius"] == "160.0"
