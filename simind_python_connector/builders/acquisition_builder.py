from __future__ import annotations

import os
import tempfile
import warnings
from pathlib import Path
from typing import Literal, Optional

import numpy as np
import pydicom

from simind_python_connector.builders import _native


class STIRSPECTAcquisitionDataBuilder:
    """
    A builder class for creating a uniform STIR AcquisitionData object.

    Default header parameters for the STIR format are set during initialization but
    can be
    overridden via constructor parameters or by using the `update_header` method.
    """

    def __init__(
        self,
        header_overrides=None,
        backend: Optional[Literal["sirf", "stir"]] = None,
    ):
        if backend is not None and backend not in {"sirf", "stir"}:
            raise ValueError("backend must be one of: 'sirf', 'stir', or None")
        self.backend = backend

        # Define default header for all keys
        self.header = {
            "!INTERFILE": "",
            "!imaging modality": "NM",
            "name of data file": "temp.s",
            "!version of keys": "3.3",
            "data_offset_in_bytes": "0",
            "!GENERAL DATA": "",
            "!GENERAL IMAGE DATA": "",
            "!type of data": "Tomographic",
            "imagedata byte order": "LITTLEENDIAN",
            "!SPECT STUDY (General)": "",
            "!number format": "float",
            "!number of bytes per pixel": "4",
            "!number of projections": "1",
            "!extent of rotation": "360",
            "process status": "acquired",
            "!SPECT STUDY (acquired data)": "",
            "!direction of rotation": "CW",
            "start angle": "180",
            "Radius": "200",
            "!matrix size [1]": "128",
            "scaling factor (mm/pixel) [1]": "1",
            "!matrix size [2]": "128",
            "scaling factor (mm/pixel) [2]": "1",
        }

        # Apply header overrides if provided
        if header_overrides is not None:
            self.header.update(header_overrides)

        # The header may be reused for multiple DICOMs. Keep the template
        # values so omitted tags in a later file do not inherit the prior
        # DICOM's geometry or energy-window metadata.
        self._dicom_header_defaults = None

        self.pixel_array = None

    def update_header(self, updates):
        """
        Update the header dictionary with new key-value pairs.

        Parameters:
            updates (dict): Dictionary of header key updates.
        """
        self.header.update(updates)
        if self._dicom_header_defaults is not None:
            self._dicom_header_defaults.update(updates)

    def build(self, output_path: Optional[str | Path] = None):
        """
        Build and return the STIR AcquisitionData object.
        """

        # Create a zeros array for acquisition data.
        # Dimensions follow the order: [ToF (not used), axial, projections, tangential]
        matrix_size_1 = int(self.header.get("!matrix size [1]", 128))
        matrix_size_2 = int(self.header.get("!matrix size [2]", 128))
        num_projections = int(self.header.get("!number of projections", 1))
        if self.pixel_array is None:
            pixel_array = np.zeros(
                (1, matrix_size_2, num_projections, matrix_size_1), dtype=np.float32
            )
        else:
            pixel_array = np.array(self.pixel_array, dtype=np.float32)

        expected_shape = (
            1,
            matrix_size_2,
            num_projections,
            matrix_size_1,
        )
        if pixel_array.shape != expected_shape:
            raise ValueError(
                f"pixel array shape {pixel_array.shape} does not match "
                f"header dimensions {expected_shape} "
                "(tof, axial, view, bin)"
            )

        def _write(base_path: Path):
            header_path = base_path.with_suffix(".hs")
            raw_file_path = base_path.with_suffix(".s")

            self.header["name of data file"] = raw_file_path.name
            # Keys added since an earlier build must come before the terminator.
            self.header.pop("!END OF INTERFILE", None)
            self.header["!END OF INTERFILE"] = ""

            with open(header_path, "w") as f:
                for key, value in self.header.items():
                    f.write(f"{key} := {value}\n")

            pixel_array.tofile(raw_file_path)

            backend = _native.resolve_backend(self.backend)
            acqdata = _native.load_acquisition(str(header_path), backend)
            return _native.refill_acquisition(
                acqdata, pixel_array, str(header_path), backend
            )

        if output_path is None:
            with tempfile.TemporaryDirectory() as tmp_dir:
                return _write(Path(tmp_dir) / "spect_acq")

        return _write(Path(output_path))

    def build_multi_energy(
        self,
        output_path_base: str | os.PathLike = "temp",
        multiple_data_files=True,
    ):
        """Build one acquisition per energy window.

        Each output is saved with a suffix identifying its window. If no energy
        windows were extracted, this returns a one-element list from ``build()``.
        """
        if not hasattr(self, "energy_windows") or not self.energy_windows:
            warnings.warn("No energy window information found. Using standard build().")
            acqdata = self.build(output_path=output_path_base)
            return [acqdata]

        if self.pixel_array is None:
            raise ValueError(
                "build_multi_energy requires pixel_array to be set "
                "(use update_header_from_dicom or set it directly)"
            )

        num_windows = len(self.energy_windows)
        total_projections = int(self.header.get("!number of projections", 1))
        if self.pixel_array.ndim != 4 or (
            self.pixel_array.shape[2] != total_projections
        ):
            raise ValueError(
                f"pixel array shape {self.pixel_array.shape} does not match "
                f"declared {total_projections} projections"
            )
        window_vector = getattr(self, "energy_window_vector", None)
        if window_vector is not None:
            window_vector = np.asarray(window_vector)
            if len(window_vector) != total_projections:
                raise ValueError(
                    f"EnergyWindowVector has {len(window_vector)} entries for "
                    f"{total_projections} frames"
                )
            if not np.issubdtype(window_vector.dtype, np.integer) or not np.all(
                (window_vector >= 1) & (window_vector <= num_windows)
            ):
                raise ValueError(
                    f"EnergyWindowVector entries must be window numbers "
                    f"1..{num_windows}"
                )
            frames_per_window = [
                np.flatnonzero(window_vector == idx + 1) for idx in range(num_windows)
            ]
            if any(frames.size == 0 for frames in frames_per_window):
                raise ValueError(
                    "EnergyWindowVector selects no frames for at least one "
                    "energy window"
                )
        else:
            if total_projections % num_windows != 0:
                raise ValueError(
                    f"Number of projections ({total_projections}) must be divisible "
                    f"by the number of energy windows ({num_windows})"
                )
            # Without a window vector, assume one contiguous block per window.
            frames_per_window = np.array_split(
                np.arange(total_projections), num_windows
            )

        base_path = Path(output_path_base)
        if base_path.suffix == ".hs":
            base_path = base_path.with_suffix("")

        original_pixel_array = self.pixel_array
        original_header = dict(self.header)
        duration = original_header.get("!image duration (sec)[1]")
        exposure_positions = getattr(self, "dicom_exposure_positions", None)
        if (
            exposure_positions is not None
            and len(exposure_positions) != total_projections
        ):
            # Malformed or partial DICOM view vectors cannot establish whether
            # split windows cover the full scan. Keep splitting frames, but do
            # not infer a duration from incomplete per-frame metadata.
            exposure_positions = None
        try:
            acqdata_list = []
            for idx, ew in enumerate(self.energy_windows):
                frames = frames_per_window[idx]
                self.header["!number of projections"] = str(len(frames))
                self.header["!number of energy windows"] = "1"
                self.header["energy window lower level[1]"] = ew["lower"]
                self.header["energy window upper level[1]"] = ew["upper"]
                if duration is not None:
                    # Window vectors label frames but do not establish whether
                    # windows overlap in time. A window gets the full scan
                    # duration only when explicit rotation and angular-view
                    # vectors show that it covers every exposure position.
                    selected_exposure_positions = exposure_positions
                    if window_vector is None:
                        # The contiguous-block fallback below cannot prove
                        # which exposure positions belong to each window.
                        selected_exposure_positions = None
                    if selected_exposure_positions is None:
                        self.header.pop("!image duration (sec)[1]", None)
                    else:
                        full_positions = set(selected_exposure_positions)
                        selected_positions = {
                            selected_exposure_positions[frame] for frame in frames
                        }
                        if selected_positions == full_positions:
                            self.header["!image duration (sec)[1]"] = duration
                        else:
                            self.header.pop("!image duration (sec)[1]", None)
                output_path = base_path.with_name(f"{base_path.name}_ew{idx + 1}")
                self.pixel_array = original_pixel_array[:, :, frames, :]
                acqdata = self.build(output_path=output_path)
                acqdata_list.append(acqdata)
            return acqdata_list
        finally:
            self.pixel_array = original_pixel_array
            self.header = original_header

    def update_header_from_dicom(self, dicom_filepath):
        """
        Update header values from a DICOM file. Extracts as many relevant values as
        possible,
        with warnings if an expected tag is missing.

        Also extracts energy window information into self.energy_windows.

        Parameters:
            dicom_filepath (str): Path to the DICOM file.
        """
        ds = pydicom.dcmread(dicom_filepath)
        dicom_header_keys = (
            "!imaging modality",
            "!number of projections",
            "!matrix size [1]",
            "!matrix size [2]",
            "scaling factor (mm/pixel) [1]",
            "scaling factor (mm/pixel) [2]",
            "!number of energy windows",
            "energy window lower level[1]",
            "energy window upper level[1]",
            "start angle",
            "!direction of rotation",
            "!extent of rotation",
            "Radius",
            "Radii",
            "orbit",
            "!time per projection (sec)[1]",
            "!image duration (sec)[1]",
            "number of time frames",
            ";#acquisition date",
            ";#acquisition time",
            ";#acquisition number",
            ";#manufacturer",
            ";#institution name",
            ";#patient name",
            ";#study name",
        )
        if self._dicom_header_defaults is None:
            # Capture direct header edits made after construction but before
            # the first DICOM update as deliberate template settings.
            self._dicom_header_defaults = dict(self.header)
        for key in dicom_header_keys:
            if key in self._dicom_header_defaults:
                self.header[key] = self._dicom_header_defaults[key]
            else:
                self.header.pop(key, None)

        # Keep detector metadata available to build_multi_energy. DICOM frames
        # from multiple detector heads may describe simultaneous exposures.
        try:
            self.dicom_number_of_detectors = int(ds.get("NumberOfDetectors", 1))
        except (TypeError, ValueError):
            self.dicom_number_of_detectors = None
        self.energy_windows = []
        self.energy_window_vector = None
        self.dicom_exposure_positions = None

        # (Existing updates for modality, matrix sizes, pixel spacing, number of
        # projections, etc.)
        try:
            self.header["!imaging modality"] = ds.Modality
        except AttributeError:
            warnings.warn(
                "Modality not found in DICOM. Retaining default '!imaging modality'."
            )
        try:
            self.header["!matrix size [1]"] = str(ds.Columns)
            self.header["!matrix size [2]"] = str(ds.Rows)
        except AttributeError:
            warnings.warn(
                "Rows/Columns not found in DICOM. Retaining default matrix sizes."
            )
        try:
            pixel_spacing = ds.PixelSpacing
            # DICOM PixelSpacing is [row spacing, column spacing]; Interfile
            # [1] is the column/bin axis and [2] the row/axial axis.
            self.header["scaling factor (mm/pixel) [1]"] = str(pixel_spacing[1])
            self.header["scaling factor (mm/pixel) [2]"] = str(pixel_spacing[0])
        except AttributeError:
            warnings.warn(
                "PixelSpacing not found in DICOM. Retaining default scaling factors."
            )
        try:
            num_frames = ds.get("NumberOfFrames", None)
            if num_frames is not None:
                self.header["!number of projections"] = str(num_frames)
            else:
                warnings.warn(
                    "NumberOfFrames not found in DICOM. Retaining default "
                    "'!number of projections'."
                )
        except Exception as e:
            warnings.warn("Error accessing NumberOfFrames from DICOM: " + str(e))

        # A malformed EnergyWindowVector must propagate: the broad handler around
        # the sequence parsing below would otherwise swallow it and leave an
        # empty energy_windows, silently falling back to the ordinary build.
        vector = ds.get("EnergyWindowVector")
        if vector is None:
            self.energy_window_vector = None
        else:
            self.energy_window_vector = []
            for value in np.atleast_1d(vector):
                try:
                    number = float(value)
                except (TypeError, ValueError) as exc:
                    raise ValueError(
                        f"Invalid EnergyWindowVector entry {value!r}"
                    ) from exc
                if not number.is_integer():
                    raise ValueError(
                        "EnergyWindowVector entries must be whole window "
                        f"numbers, got {value!r}"
                    )
                self.energy_window_vector.append(int(number))

        # AngularViewVector and RotationVector are per-frame identifiers. The
        # pair describes exposure positions across a multi-rotation study and
        # can show that energy windows share every temporal position.
        angular_views = ds.get("AngularViewVector")
        rotation_vector = ds.get("RotationVector")
        if angular_views is not None:
            angular_views = np.atleast_1d(angular_views).tolist()
            if rotation_vector is None:
                rotation_count = ds.get("NumberOfRotations")
                rotation_sequence = ds.get("RotationInformationSequence", []) or []
                try:
                    declared_single_rotation = (
                        rotation_count is not None
                        and int(rotation_count) == 1
                        and float(rotation_count) == 1.0
                    )
                except (TypeError, ValueError, OverflowError):
                    declared_single_rotation = False
                single_rotation = (
                    declared_single_rotation and len(rotation_sequence) <= 1
                ) or (rotation_count is None and len(rotation_sequence) == 1)
                rotation_vector = [1] * len(angular_views) if single_rotation else None
            if rotation_vector is None:
                self.dicom_exposure_positions = None
            else:
                rotation_vector = np.atleast_1d(rotation_vector).tolist()
                if len(rotation_vector) == len(angular_views):
                    self.dicom_exposure_positions = list(
                        zip(rotation_vector, angular_views)
                    )
                else:
                    self.dicom_exposure_positions = None
        else:
            self.dicom_exposure_positions = None

        # Extract energy window information
        try:
            ewi_seq_tag = (0x0054, 0x0012)
            if ewi_seq_tag in ds:
                ewi_seq = ds[ewi_seq_tag].value
                for ewi_item in ewi_seq:
                    # Look for the Energy Window Range Sequence (tag 0054,0013)
                    rwr_tag = (0x0054, 0x0013)
                    if rwr_tag in ewi_item:
                        rwr_seq = ewi_item[rwr_tag].value
                        # It is common that there is one item per energy window.
                        for rwr_item in rwr_seq:
                            lower = rwr_item.get((0x0054, 0x0014), None)
                            upper = rwr_item.get((0x0054, 0x0015), None)
                            if lower is not None and upper is not None:
                                self.energy_windows.append(
                                    {
                                        "lower": str(lower.value),
                                        "upper": str(upper.value),
                                    }
                                )
                self.header["!number of energy windows"] = str(len(self.energy_windows))
                if len(self.energy_windows) == 1:
                    # For a single window, also set header keys for convenience.
                    self.header["energy window lower level[1]"] = self.energy_windows[
                        0
                    ]["lower"]
                    self.header["energy window upper level[1]"] = self.energy_windows[
                        0
                    ]["upper"]
            else:
                warnings.warn("Energy Window Information Sequence not found in DICOM.")
        except Exception as e:
            warnings.warn(
                "Error processing Energy Window Information Sequence: " + str(e)
            )

        # Rotation Information Sequence processing
        num_frames = ds.get("NumberOfFrames", None)
        time_per_projection = None
        try:
            if (0x0054, 0x0052) in ds:
                rot_seq = ds[(0x0054, 0x0052)].value
                if len(rot_seq) > 0:
                    rot_item = rot_seq[0]

                    # Extract basic rotation parameters
                    if "StartAngle" in rot_item:
                        self.header["start angle"] = str(rot_item.StartAngle)
                    elif (0x0054, 0x0200) in rot_item:
                        self.header["start angle"] = str(
                            rot_item[(0x0054, 0x0200)].value
                        )

                    durations_ms = []
                    elapsed_duration = 0.0
                    has_complete_rotation_timing = True
                    for item in rot_seq:
                        frame_duration = item.get("ActualFrameDuration")
                        frames_in_rotation = item.get("NumberOfFramesInRotation")
                        if frame_duration is None:
                            has_complete_rotation_timing = False
                            break
                        try:
                            frame_duration = float(frame_duration)
                        except (TypeError, ValueError):
                            has_complete_rotation_timing = False
                            break
                        if not np.isfinite(frame_duration) or frame_duration <= 0:
                            has_complete_rotation_timing = False
                            break
                        durations_ms.append(frame_duration)
                        if frames_in_rotation is None:
                            has_complete_rotation_timing = False
                        else:
                            try:
                                frames_in_rotation = float(frames_in_rotation)
                            except (TypeError, ValueError):
                                has_complete_rotation_timing = False
                            else:
                                if (
                                    not np.isfinite(frames_in_rotation)
                                    or frames_in_rotation <= 0
                                    or not frames_in_rotation.is_integer()
                                ):
                                    has_complete_rotation_timing = False
                                else:
                                    elapsed_duration += (
                                        frame_duration * frames_in_rotation / 1000
                                    )

                    if durations_ms and all(
                        duration == durations_ms[0] for duration in durations_ms
                    ):
                        time_per_projection = f"{durations_ms[0] / 1000:g}"
                    if time_per_projection is not None:
                        self.header["!time per projection (sec)[1]"] = (
                            time_per_projection
                        )
                        detector_count = self.dicom_number_of_detectors
                        energy_count = ds.get("NumberOfEnergyWindows")
                        if energy_count is None:
                            energy_count = (
                                len(ds.get("EnergyWindowInformationSequence", []) or [])
                                or 1
                            )
                        try:
                            if has_complete_rotation_timing:
                                self.header["number of time frames"] = "1"
                                self.header["!image duration (sec)[1]"] = (
                                    f"{elapsed_duration:g}"
                                )
                            elif (
                                num_frames is not None
                                and detector_count == 1
                                and int(energy_count or 1) == 1
                            ):
                                self.header["number of time frames"] = "1"
                                total_duration = float(time_per_projection) * float(
                                    num_frames
                                )
                                self.header["!image duration (sec)[1]"] = (
                                    f"{total_duration:g}"
                                )
                        except (TypeError, ValueError):
                            self.header.pop("!image duration (sec)[1]", None)
                        else:
                            if not has_complete_rotation_timing and not (
                                num_frames is not None
                                and detector_count == 1
                                and int(energy_count or 1) == 1
                            ):
                                self.header.pop("!image duration (sec)[1]", None)
                    else:
                        self.header.pop("!time per projection (sec)[1]", None)
                        if has_complete_rotation_timing:
                            self.header["number of time frames"] = "1"
                            self.header["!image duration (sec)[1]"] = (
                                f"{elapsed_duration:g}"
                            )

                    if "RotationDirection" in rot_item:
                        rd = str(rot_item.RotationDirection)
                        self.header["!direction of rotation"] = (
                            "CCW" if rd == "CC" else ("CW" if rd == "C" else rd)
                        )
                    elif (0x0018, 0x1140) in rot_item:
                        rd = str(rot_item[(0x0018, 0x1140)].value)
                        self.header["!direction of rotation"] = (
                            "CCW" if rd == "CC" else ("CW" if rd == "C" else rd)
                        )

                    if "ScanArc" in rot_item:
                        self.header["!extent of rotation"] = str(rot_item.ScanArc)
                    elif (0x0018, 0x1143) in rot_item:
                        self.header["!extent of rotation"] = str(
                            rot_item[(0x0018, 0x1143)].value
                        )

                    # Handle radial position - this is the key section
                    mean_radial_position = 0.0  # default
                    radial_processed = False

                    if (0x0018, 0x1142) in rot_item:
                        rp_val = rot_item[(0x0018, 0x1142)].value

                        # Check if rp_val is an array with multiple values
                        if (
                            hasattr(rp_val, "__iter__")
                            and not isinstance(rp_val, str)
                            and len(rp_val) > 1
                        ):
                            # Use the array values directly as the radii of rotation
                            rp_list = [float(x) for x in rp_val]

                            # Check if all radii are the same (circular orbit) using
                            # proper tolerance
                            if len(set(rp_list)) == 1 or all(
                                abs(r - rp_list[0]) < 1e-3 for r in rp_list
                            ):
                                self.header["Radius"] = str(rp_list[0])
                                self.header["orbit"] = "circular"
                                # Remove Radii key if it exists
                                self.header.pop("Radii", None)
                            else:
                                self.header["Radii"] = (
                                    "{" + ",".join(str(r) for r in rp_list) + "}"
                                )
                                self.header["orbit"] = "non-circular"
                                # Remove Radius key if it exists
                                self.header.pop("Radius", None)

                            radial_processed = True
                            print(
                                f"Debug: Direct radii processed - all same: "
                                f"{len(set(rp_list)) == 1}, values: {rp_list[:5]}..."
                            )

                        else:
                            # Single value
                            mean_radial_position = float(rp_val)
                            print(
                                f"Debug: Single radial position: {mean_radial_position}"
                            )
                    else:
                        warnings.warn(
                            "Mean radial position not found in Rotation Information "
                            "Sequence. Using default 0.0."
                        )
                        mean_radial_position = 0.0

                    # Only process tomo view offset if we haven't already processed
                    # direct radii
                    if not radial_processed:
                        print(
                            "Debug: Processing tomo view offset since direct radii "
                            "not processed"
                        )

                        # Process Detector Information Sequence & Tomo View Offset
                        det_info_seq_tag = (0x0055, 0x1022)
                        tomo_view_offset_tag = (0x0013, 0x101E)

                        fallback_to_mean = True
                        if det_info_seq_tag in ds:
                            det_seq = ds[det_info_seq_tag].value
                            if len(det_seq) > 0:
                                det_item = det_seq[0]
                                if tomo_view_offset_tag in det_item:
                                    tvo = det_item[tomo_view_offset_tag].value
                                    if (
                                        hasattr(tvo, "__iter__")
                                        and not isinstance(tvo, (bytes, bytearray, str))
                                        and len(tvo) > 1
                                    ):
                                        # Compute radial positions by adding tomo view
                                        # offsets to the mean radial position
                                        radial_positions = [
                                            mean_radial_position + float(tvo[i])
                                            for i in range(2, min(len(tvo), 360), 3)
                                        ]

                                        # Handle empty radial_positions list
                                        if len(radial_positions) == 0:
                                            self.header["Radius"] = str(
                                                mean_radial_position
                                            )
                                            self.header["orbit"] = "circular"
                                        elif len(radial_positions) == 1 or all(
                                            abs(r - radial_positions[0]) < 1e-3
                                            for r in radial_positions
                                        ):
                                            self.header["Radius"] = str(
                                                radial_positions[0]
                                            )
                                            self.header["orbit"] = "circular"
                                        else:
                                            self.header["Radii"] = (
                                                "{"
                                                + ",".join(
                                                    str(r) for r in radial_positions
                                                )
                                                + "}"
                                            )
                                            self.header["orbit"] = "non-circular"
                                            self.header.pop("Radius", None)
                                        fallback_to_mean = False
                                    else:
                                        try:
                                            offset = float(tvo)
                                        except (TypeError, ValueError):
                                            warnings.warn(
                                                "Ignoring non-numeric Tomo View "
                                                "Offset; using mean radial position."
                                            )
                                        else:
                                            self.header["Radius"] = str(
                                                mean_radial_position + offset
                                            )
                                            self.header["orbit"] = "circular"
                                            fallback_to_mean = False
                        if fallback_to_mean:
                            self.header["Radius"] = str(mean_radial_position)
                            self.header["orbit"] = "circular"
                    else:
                        print(
                            "Debug: Skipping tomo view offset processing - direct "
                            "radii already processed"
                        )

                else:
                    warnings.warn("Rotation Information Sequence is empty.")
            else:
                warnings.warn("Rotation Information Sequence not found in DICOM.")

        except Exception as e:
            warnings.warn("Error processing Rotation Information Sequence: " + str(e))

        # AcquisitionDuration is an explicit elapsed duration in seconds and
        # takes precedence over estimates formed from frame organization.
        explicit_duration = ds.get("AcquisitionDuration")
        if explicit_duration is not None:
            try:
                explicit_duration = float(explicit_duration)
            except (TypeError, ValueError):
                warnings.warn("Ignoring invalid DICOM AcquisitionDuration.")
            else:
                if np.isfinite(explicit_duration) and explicit_duration > 0:
                    self.header["number of time frames"] = "1"
                    self.header["!image duration (sec)[1]"] = f"{explicit_duration:g}"
                else:
                    warnings.warn("Ignoring non-positive DICOM AcquisitionDuration.")

        # (Remaining updates: acquisition date & time, acquisition number,
        # manufacturer, etc.)
        try:
            self.header[";#acquisition date"] = ds.AcquisitionDate
        except AttributeError:
            warnings.warn("StudyDate not found in DICOM.")
        try:
            self.header[";#acquisition time"] = ds.AcquisitionTime
        except AttributeError:
            warnings.warn("StudyTime not found in DICOM.")
        try:
            acq_num = ds.get("AcquisitionNumber", None)
            if acq_num is not None:
                self.header[";#acquisition number"] = str(acq_num)
            else:
                warnings.warn("AcquisitionNumber not found in DICOM.")
        except Exception as e:
            warnings.warn("Error updating AcquisitionNumber: " + str(e))
        try:
            self.header[";#manufacturer"] = ds.Manufacturer
        except AttributeError:
            warnings.warn("Manufacturer not found in DICOM.")
        try:
            self.header[";#institution name"] = ds.InstitutionName
        except AttributeError:
            warnings.warn("InstitutionName not found in DICOM.")
        try:
            self.header[";#patient name"] = ds.PatientName
        except AttributeError:
            warnings.warn("PatientName not found in DICOM.")
        try:
            self.header[";#study name"] = ds.StudyDescription
        except AttributeError:
            warnings.warn("StudyDescription not found in DICOM.")
        try:
            raw_pixel_array = ds.pixel_array
        except AttributeError:
            warnings.warn("Pixel data not found in DICOM.")
            return

        raw_pixel_array = np.asarray(raw_pixel_array)
        if raw_pixel_array.ndim == 2:
            # Single frame: promote to (frames=1, rows, columns) so the
            # transpose below sees the same layout as multiframe data.
            raw_pixel_array = raw_pixel_array[np.newaxis, :, :]
        elif raw_pixel_array.ndim != 3:
            raise ValueError(
                f"pixel data must be 2D or 3D, got {raw_pixel_array.ndim}D"
            )
        self.pixel_array = np.transpose(raw_pixel_array, (1, 0, 2))[np.newaxis]
