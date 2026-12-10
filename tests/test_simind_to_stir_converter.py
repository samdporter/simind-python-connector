"""Tests for SIMIND to STIR converter."""

import logging
import re
from pathlib import Path

import pytest

from simind_python_connector.converters.simind_to_stir import (
    ConversionConfig,
    DataFileNameRule,
    EnergyWindowRule,
    ImageDurationRule,
    NumberFormatRule,
    OrbitConversionRule,
    OrbitFileRule,
    RadiusConversionRule,
    SimindToStirConverter,
    StartAngleConversionRule,
)
from simind_python_connector.core.types import PenetrateOutputType
from simind_python_connector.utils.interfile import (
    InterfileHeader,
    parse_interfile_line,
)


@pytest.mark.unit
class TestConversionRules:
    """Test individual conversion rules."""

    def test_radius_conversion_rule(self):
        """Test radius conversion honours its configured scale factor."""
        scaling_rule = RadiusConversionRule(scale_factor=2.0)

        # Test matching
        assert scaling_rule.matches("Radius := 134")
        assert not scaling_rule.matches("Radii := {134}")
        assert not scaling_rule.matches("start angle := 0")

        # Test conversion applies the factor
        line, context = scaling_rule.convert("Radius := 134.5", {})
        assert line == "Radius := 269.0"

        # Identity scaling passes the value through unchanged
        identity_rule = RadiusConversionRule(scale_factor=1.0)
        line, _ = identity_rule.convert("Radius := 134.5", {})
        assert line == "Radius := 134.5"

    def test_data_file_line_survives_ignored_substrings(self, tmp_path):
        """A data-file path containing ignored substrings must stay active."""
        h00_file = tmp_path / "output.h00"
        h00_file.write_text(
            "\n".join(
                [
                    "!INTERFILE :=",
                    "!name of data file := patient.a00",
                    "patient name := John Doe",
                    "!study ID := study123",
                    "!END OF INTERFILE :=",
                ]
            )
        )

        hs_file = tmp_path / "output.hs"
        SimindToStirConverter().convert_file(str(h00_file), str(hs_file))

        content_lines = [line.strip() for line in hs_file.read_text().splitlines()]
        active_data_file = [
            line for line in content_lines if line.startswith("!name of data file")
        ]
        assert active_data_file == ["!name of data file := patient.a00"]
        assert ";patient name := John Doe" in content_lines
        assert ";!study ID := study123" in content_lines

    def test_orbit_file_name_with_ignored_word_still_adds_radii(self, tmp_path):
        (tmp_path / "patient.cor").write_text("20.0 0\n25.0 0\n")
        h00_file = tmp_path / "output.h00"
        h00_file.write_text(
            "\n".join(
                [
                    "!INTERFILE :=",
                    "!name of data file := output.a00",
                    ";# Non-Uniform Orbit File := patient.cor",
                    "!END OF INTERFILE :=",
                ]
            )
        )

        hs_file = tmp_path / "output.hs"
        SimindToStirConverter().convert_file(str(h00_file), str(hs_file))

        assert "Radii := {200.0, 250.0}" in hs_file.read_text()

    def test_header_written_elsewhere_points_at_the_input_data(self, tmp_path):
        h00_file = tmp_path / "output.h00"
        h00_file.write_text(
            "!INTERFILE :=\n!name of data file := output.a00\n!END OF INTERFILE :=\n"
        )
        other_dir = tmp_path / "other"
        other_dir.mkdir()

        hs_file = other_dir / "output.hs"
        SimindToStirConverter().convert_file(str(h00_file), str(hs_file))

        key, value = parse_interfile_line(
            next(
                line
                for line in hs_file.read_text().splitlines()
                if line.startswith("!name of data file")
            )
        )
        assert Path(value) == (tmp_path / "output.a00").resolve()

    def test_start_angle_conversion_rule(self):
        """Test start angle conversion with offset."""
        rule = StartAngleConversionRule(angle_offset=180.0)

        # Test matching
        assert rule.matches("start angle := 0.000000")
        assert not rule.matches("Radius := 134")

        # Test conversion - 0 + 180 = 180 (anchored so 1800 or 1801 can't match)
        line, context = rule.convert("start angle := 0.000000", {})
        assert re.fullmatch(r"start angle := 180(\.0*)?", line)

        # Test conversion - 90 + 180 = 270
        line, context = rule.convert("start angle := 90.000000", {})
        assert re.fullmatch(r"start angle := 270(\.0*)?", line)

        # Test wrap-around - 270 + 180 = 450 % 360 = 90
        line, context = rule.convert("start angle := 270.000000", {})
        assert re.fullmatch(r"start angle := 90(\.0*)?", line)

    def test_number_format_rule(self):
        """Test number format conversion."""
        rule = NumberFormatRule()

        # Test matching
        assert rule.matches("!number format := short float")
        assert not rule.matches("!number format := float")

        # Test conversion
        line, context = rule.convert("!number format := short float", {})
        assert line == "!number format := float"

    def test_orbit_conversion_rule(self):
        """Test orbit specification conversion."""
        rule = OrbitConversionRule()

        # Test matching
        assert rule.matches("orbit := noncircular")
        assert not rule.matches("orbit := circular")

        # Test conversion
        line, context = rule.convert("orbit := noncircular", {})
        assert line == "orbit := non-circular"

    def test_image_duration_rule(self):
        """Test image duration conversion."""
        rule = ImageDurationRule()

        # Test matching
        assert rule.matches("image duration (sec) := 120.000000")
        assert not rule.matches("time per projection (sec) := 1.0")

        # Test conversion
        line, context = rule.convert("image duration (sec) := 120.000000", {})
        assert "number of time frames := 1" in line
        assert "image duration (sec) [1] := 120.000000" in line

    def test_energy_window_rule(self):
        """Test energy window conversion."""
        rule_lower = EnergyWindowRule("lower")
        rule_upper = EnergyWindowRule("upper")

        # Test matching
        assert rule_lower.matches(";energy window lower level := 126.16")
        assert rule_upper.matches(";energy window upper level := 36.84")
        assert not rule_lower.matches(";energy window upper level := 36.84")

        # Test conversion
        line, context = rule_lower.convert(";energy window lower level := 126.16", {})
        assert line == "energy window lower level[1] := 126.16"

        line, context = rule_upper.convert(";energy window upper level := 36.84", {})
        assert line == "energy window upper level[1] := 36.84"

    def test_data_file_name_rule(self):
        """Test data file name conversion."""
        rule = DataFileNameRule()

        # Test matching
        assert rule.matches("!name of data file := /path/to/output.a00")

        # Test conversion
        line, context = rule.convert("!name of data file := /path/to/output.a00", {})
        assert line == "!name of data file := output.a00"

        # Test with override
        rule_override = DataFileNameRule(override_filename="custom.b01")
        line, context = rule_override.convert("!name of data file := output.a00", {})
        assert line == "!name of data file := custom.b01"

    def test_rules_handle_comments_compact_assign_spaces_and_indices(self):
        start_rule = StartAngleConversionRule(angle_offset=180.0)
        assert not start_rule.matches(";start angle := 90.0")
        assert start_rule.matches("start angle:=90.0")
        assert start_rule.convert("start angle:=90.0", {})[0] == "start angle := 270.0"

        dur_rule = ImageDurationRule()
        assert not dur_rule.matches(";image duration (sec) := 60.0")
        assert dur_rule.matches("image duration:=60.0")
        assert (
            dur_rule.convert("image duration:=60.0", {})[0]
            == "number of time frames := 1\nimage duration (sec) [1] := 60.0"
        )

        data_rule = DataFileNameRule()
        assert not data_rule.matches(";!name of data file := output.a00")
        assert data_rule.matches("!name of data file:=/dir with spaces/my output.a00")
        assert (
            data_rule.convert("!name of data file:=/dir with spaces/my output.a00", {})[
                0
            ]
            == "!name of data file := my output.a00"
        )

        ew_rule = EnergyWindowRule("lower")
        assert ew_rule.matches(";energy window lower level[2]:=126.16")
        assert (
            ew_rule.convert(";energy window lower level[2]:=126.16", {})[0]
            == "energy window lower level[2] := 126.16"
        )
        assert (
            ew_rule.convert(";energy window lower level:=126.16", {})[0]
            == "energy window lower level[1] := 126.16"
        )


@pytest.mark.unit
class TestOrbitFileRule:
    """Test orbit file processing rule."""

    def test_orbit_file_rule_with_valid_file(self, tmp_path):
        """Test orbit file conversion with valid .cor file."""
        # Create a test orbit file
        orbit_file = tmp_path / "test.cor"
        radii_cm = [14.0, 15.5, 16.0, 14.0]  # cm
        with open(orbit_file, "w") as f:
            for r in radii_cm:
                f.write(f"      {r:6.3f}    64\n")

        # Create rule with input directory
        rule = OrbitFileRule(input_file_dir=tmp_path)

        # Test matching
        assert rule.matches(";# Non-Uniform Orbit File := test.cor")
        assert not rule.matches("orbit := noncircular")

        # Test conversion
        line, context = rule.convert(";# Non-Uniform Orbit File := test.cor", {})

        # Check that Radii line was created
        assert "Radii := {140.0, 155.0, 160.0, 140.0}" in line
        assert ";# Non-Uniform Orbit File := test.cor" in line

    def test_orbit_file_rule_keeps_tenths_of_a_millimetre(self, tmp_path):
        (tmp_path / "test.cor").write_text("24.53\n")
        rule = OrbitFileRule(input_file_dir=tmp_path)
        line, _ = rule.convert(";# Non-Uniform Orbit File := test.cor", {})
        assert "Radii := {245.3}" in line

    def test_orbit_file_rule_missing_file(self, tmp_path):
        """Test orbit file rule when .cor file doesn't exist."""
        rule = OrbitFileRule(input_file_dir=tmp_path)

        # Test with non-existent file
        line, context = rule.convert(";# Non-Uniform Orbit File := missing.cor", {})

        # Should return original line when file not found
        assert line == ";# Non-Uniform Orbit File := missing.cor"

    def test_orbit_file_rule_only_processes_once(self, tmp_path):
        """Test that orbit file is only processed once."""
        orbit_file = tmp_path / "test.cor"
        with open(orbit_file, "w") as f:
            f.write("14.0    64\n15.0    64\n")

        rule = OrbitFileRule(input_file_dir=tmp_path)

        # First call should process
        assert rule.matches(";# Non-Uniform Orbit File := test.cor")
        line1, _ = rule.convert(";# Non-Uniform Orbit File := test.cor", {})
        assert "Radii" in line1

        # Second call should not match (already processed)
        assert not rule.matches(";# Non-Uniform Orbit File := test.cor")


@pytest.mark.unit
class TestSimindToStirConverter:
    """Test the main converter class."""

    def test_converter_initialization(self):
        """Test converter initialization."""
        converter = SimindToStirConverter()
        assert converter is not None
        assert converter.config is not None
        assert len(converter.rules) > 0

    def test_converter_with_custom_config(self, tmp_path):
        """Test converter with custom configuration."""
        config = ConversionConfig(
            radius_scale_factor=1.0,
            angle_offset=90.0,
        )
        converter = SimindToStirConverter(config)
        assert converter.config.radius_scale_factor == 1.0

        # The 90 degree offset must reach the written header: SIMIND's start
        # angle 0 becomes 90 (the default offset of 180 would give 180).
        h00_file = tmp_path / "output.h00"
        h00_file.write_text(
            "!INTERFILE :=\n"
            "!name of data file := output.a00\n"
            "start angle := 0.000000\n"
            "!END OF INTERFILE :=\n"
        )
        hs_file = tmp_path / "output.hs"
        converter.convert_file(str(h00_file), str(hs_file))
        start_lines = [
            line
            for line in hs_file.read_text().splitlines()
            if line.startswith("start angle")
        ]
        assert len(start_lines) == 1
        assert re.fullmatch(r"start angle := 90(\.0*)?", start_lines[0])

    def test_penetrate_headers_apply_enum_metadata(self, tmp_path):
        """Ensure penetrate metadata from enum is propagated to headers."""
        converter = SimindToStirConverter()
        h00_file = tmp_path / "output.h00"
        h00_file.write_text(
            "\n".join(
                [
                    "!name of data file := output.a00",
                    "patient name := phantom",
                    "!study ID := study123",
                    "data description := placeholder",
                    "!END OF INTERFILE :=",
                ]
            )
        )
        component = PenetrateOutputType.COLL_SCATTER_PRIMARY_ATT_BACK
        binary_file = tmp_path / f"output.b{component.value:02d}"
        binary_file.write_bytes(b"\x00\x00\x00\x00")

        outputs = converter.create_penetrate_headers_from_template(
            str(h00_file), "output", str(tmp_path)
        )
        header_path = tmp_path / f"output_component_{component.value:02d}.hs"
        header_text = header_path.read_text()

        assert outputs == {component.slug: header_path}
        assert f"patient name := {component.slug}_{binary_file.name}" in header_text
        assert component.description in header_text

    def test_numbered_engine_headers_match_their_component_payloads(self, tmp_path):
        converter = SimindToStirConverter()
        (tmp_path / "output.h01").write_text(
            "!INTERFILE :=\n!name of data file := output.b01\n"
            "!number format := float\n!number of bytes per pixel := 4\n"
            "!matrix size [1] := 2\n!matrix size [2] := 2\n"
            "!matrix size [3] := 1\n!END OF INTERFILE :=\n"
        )
        (tmp_path / "output.b01").write_bytes(b"\0" * 16)

        outputs = converter.create_penetrate_headers_from_template(
            str(tmp_path / "output.h01"), "output", str(tmp_path)
        )

        component = PenetrateOutputType.ALL_INTERACTIONS
        assert outputs[component.slug].name == "output_component_01.hs"
        assert (
            InterfileHeader.from_file(outputs[component.slug]).get("name of data file")
            == "output.b01"
        )

    def test_converter_resets_data_dir_between_calls(self, tmp_path):
        input_dir = tmp_path / "input"
        input_dir.mkdir()
        h00_file = input_dir / "output.h00"
        h00_file.write_text(
            "!INTERFILE :=\n!name of data file := output.a00\n!END OF INTERFILE :=\n"
        )
        other_dir = tmp_path / "other"
        other_dir.mkdir()

        converter = SimindToStirConverter()
        converter.convert_file(str(h00_file), str(other_dir / "output.hs"))

        # The relocated-header rule must not leak into the next conversion.
        line, _ = converter.convert_line("!name of data file := output.a00", {})
        assert line == "!name of data file := output.a00"

    def test_converter_repeated_orbit_conversions_keep_radii(self, tmp_path):
        (tmp_path / "output.cor").write_text("20.0 0\n25.0 0\n")
        h00_file = tmp_path / "output.h00"
        h00_file.write_text(
            "\n".join(
                [
                    "!INTERFILE :=",
                    "!name of data file := output.a00",
                    ";# Non-Uniform Orbit File := output.cor",
                    "!END OF INTERFILE :=",
                ]
            )
        )
        hs_file = tmp_path / "output.hs"

        converter = SimindToStirConverter()
        converter.convert_file(str(h00_file), str(hs_file))
        converter.convert_file(str(h00_file), str(hs_file))

        assert "Radii := {200.0, 250.0}" in hs_file.read_text()

    def test_convert_line(self):
        """Test single line conversion."""
        converter = SimindToStirConverter()

        # Test number format conversion
        line, context = converter.convert_line("!number format := short float", {})
        assert line == "!number format := float"

        # Test start angle conversion
        line, context = converter.convert_line("start angle := 0.000000", {})
        assert "180" in line

    def test_parse_interfile_line(self):
        """Test interfile line parsing using shared parser."""
        # Test valid parameter line
        key, value = parse_interfile_line("!matrix size [1] := 128")
        assert key == "!matrix size [1]"
        assert value == "128"

        # Test with spaces
        key, value = parse_interfile_line("scaling factor (mm/pixel) [1] := 4.419600")
        assert key == "scaling factor (mm/pixel) [1]"
        assert value == "4.419600"

        # Test comment line
        key, value = parse_interfile_line(";# This is a comment")
        assert key is None
        assert value is None

        # Test section header
        key, value = parse_interfile_line("!GENERAL DATA :=")
        assert key is None
        assert value is None


@pytest.mark.unit
class TestConverterWithRealData:
    """Test converter with realistic SIMIND data."""

    def create_sample_h00_file(self, tmp_path, include_orbit=False):
        """Create a sample SIMIND .h00 file."""
        h00_file = tmp_path / "output.h00"

        content = """!INTERFILE :=
!imaging modality := nucmed
!originating system := simind
!version of keys := 3.3
program author := M Ljungberg, Lund University

!GENERAL DATA :=
!data offset in bytes := 0
!name of data file := output.a00
patient name := test_patient

!GENERAL IMAGE DATA :=
!type of data := tomographic
imagedata byte order := LITTLEENDIAN
;energy window lower level := 126.16
;energy window upper level := 36.84
!number of energy windows := 1
!matrix size [1] := 128
!matrix size [2] := 128
!number format := short float
!number of bytes per pixel := 4
scaling factor (mm/pixel) [1] := 4.419600
scaling factor (mm/pixel) [2] := 4.419600

!SPECT STUDY (General) :=
!extent of rotation := 360
!process status := acquired
!number of projections := 60
image duration (sec) := 60.000000

!SPECT STUDY (acquired data) :=
"""

        if include_orbit:
            content += "orbit := noncircular\n"
            content += ";# Non-Uniform Orbit File := output.cor\n"

            # Create corresponding .cor file
            cor_file = tmp_path / "output.cor"
            with open(cor_file, "w") as f:
                for i in range(60):
                    radius = 15.0 + (i % 10) * 0.5  # Varying radius
                    f.write(f"      {radius:6.3f}    64\n")
        else:
            content += "orbit := circular\n"

        content += """!direction of rotation := CW
start angle := 0.000000

!END OF INTERFILE :=
"""

        with open(h00_file, "w") as f:
            f.write(content)

        return h00_file

    def test_convert_file_basic(self, tmp_path):
        """Test basic file conversion."""
        h00_file = self.create_sample_h00_file(tmp_path, include_orbit=False)
        hs_file = tmp_path / "output.hs"

        converter = SimindToStirConverter()
        converter.convert_file(str(h00_file), str(hs_file))

        # Check output file exists
        assert hs_file.exists()

        # Read and verify content
        with open(hs_file, "r") as f:
            content = f.read()

            # Check key conversions
            assert "!number format := float" in content
            assert "start angle := 180" in content
            assert "orbit := circular" in content
            assert "number of time frames := 1" in content
            assert "image duration (sec) [1] := 60.000000" in content
            assert "energy window lower level[1] := 126.16" in content

    def test_convert_file_with_orbit(self, tmp_path):
        """Test file conversion with non-circular orbit."""
        h00_file = self.create_sample_h00_file(tmp_path, include_orbit=True)
        hs_file = tmp_path / "output.hs"

        converter = SimindToStirConverter()
        converter.convert_file(str(h00_file), str(hs_file))

        # Check output file exists
        assert hs_file.exists()

        # Read and verify content
        with open(hs_file, "r") as f:
            content = f.read()

            # Check orbit-specific conversions
            assert "orbit := non-circular" in content
            assert "Radii := {" in content

            # Verify Radii array has correct number of values
            radii_line = [line for line in content.split("\n") if "Radii :=" in line][0]
            radii_count = radii_line.count(",") + 1
            assert radii_count == 60  # Should match number of projections

            # Verify radii are in mm (should be 150-195 based on our test data)
            radii_str = radii_line.split("{")[1].split("}")[0]
            radii = [float(x.strip()) for x in radii_str.split(",")]
            assert all(140 <= r <= 200 for r in radii)

    def test_convert_file_default_output_name(self, tmp_path):
        """Test that output filename defaults to .hs extension."""
        h00_file = self.create_sample_h00_file(tmp_path)

        converter = SimindToStirConverter()
        converter.convert_file(str(h00_file))

        # Default output should be .hs
        hs_file = tmp_path / "output.hs"
        assert hs_file.exists()

    def test_convert_file_and_penetrate_accept_pathlib_paths(self, tmp_path):
        h00_file = self.create_sample_h00_file(tmp_path)
        hs_file = tmp_path / "from_path.hs"
        converter = SimindToStirConverter()
        converter.convert_file(h00_file, hs_file)
        assert hs_file.exists()

        component = PenetrateOutputType.ALL_INTERACTIONS
        (tmp_path / f"output.b{component.value:02d}").write_bytes(b"\x00\x00\x00\x00")
        outputs = converter.create_penetrate_headers_from_template(
            h00_file, "output", tmp_path
        )
        assert component.slug in outputs
        assert outputs[component.slug].exists()

    def test_converted_header_can_be_read_and_edited(self, tmp_path):
        """Converted headers are edited with InterfileHeader."""
        h00_file = self.create_sample_h00_file(tmp_path)
        hs_file = tmp_path / "output.hs"
        SimindToStirConverter().convert_file(str(h00_file), str(hs_file))

        header = InterfileHeader.from_file(hs_file)
        assert header.get("!matrix size [1]") == "128"
        assert header.get("scaling factor (mm/pixel) [1]") == "4.419600"

        header.set("!matrix size [1]", "256")
        header.write(hs_file)
        assert InterfileHeader.from_file(hs_file).get("!matrix size [1]") == "256"


@pytest.mark.unit
def test_conversion_config_defaults():
    """Test ConversionConfig default values."""
    config = ConversionConfig()

    # Default passes SIMIND's millimetre Radius values through unchanged
    assert config.radius_scale_factor == 1.0
    assert config.angle_offset == 180.0
    assert config.default_number_format == "float"
    assert len(config.ignored_patterns) > 0
    assert "program" in config.ignored_patterns
    assert "patient" in config.ignored_patterns


def make_penetrate_outputs(tmp_path) -> Path:
    """Create the PENETRATE .h00 template plus one binary per component."""
    h00_file = tmp_path / "output.h00"
    h00_file.write_text(
        "\n".join(
            [
                "!name of data file := output.a00",
                "patient name := phantom",
                "!study ID := study123",
                "data description := placeholder",
                "!END OF INTERFILE :=",
            ]
        )
    )
    for component in PenetrateOutputType:
        (tmp_path / f"output.b{component.value:02d}").write_bytes(b"\x00\x00\x00\x00")
    return h00_file


def component_header(tmp_path, component) -> Path:
    return tmp_path / f"output_component_{component.value:02d}.hs"


def patch_failing_write(monkeypatch, failing_name, error):
    original_write = InterfileHeader.write

    def failing_write(self, path, *args, **kwargs):
        if Path(path).name == failing_name:
            raise error
        return original_write(self, path, *args, **kwargs)

    monkeypatch.setattr(InterfileHeader, "write", failing_write)


@pytest.mark.unit
class TestPenetrateConversion:
    """PENETRATE conversion preserves engine files and surfaces output failures."""

    def test_component_header_permission_error_propagates(self, tmp_path, monkeypatch):
        h00_file = make_penetrate_outputs(tmp_path)
        component = PenetrateOutputType.COLL_SCATTER_PRIMARY_ATT_BACK
        patch_failing_write(
            monkeypatch,
            component_header(tmp_path, component).name,
            PermissionError("permission denied writing header"),
        )

        with pytest.raises(PermissionError, match="permission denied"):
            SimindToStirConverter().create_penetrate_headers_from_template(
                str(h00_file), "output", str(tmp_path)
            )

    def test_component_write_failure_preserves_engine_inputs(
        self, tmp_path, monkeypatch
    ):
        h00_file = make_penetrate_outputs(tmp_path)
        h00_before = h00_file.read_bytes()
        binaries_before = {
            path.name: path.read_bytes() for path in tmp_path.glob("output.b*")
        }

        component = PenetrateOutputType.COLL_SCATTER_PRIMARY_ATT_BACK
        patch_failing_write(
            monkeypatch,
            component_header(tmp_path, component).name,
            OSError("disk full while writing header"),
        )

        with pytest.raises(OSError, match="disk full while writing header"):
            SimindToStirConverter().create_penetrate_headers_from_template(
                str(h00_file), "output", str(tmp_path)
            )

        assert h00_file.read_bytes() == h00_before
        after = {path.name: path.read_bytes() for path in tmp_path.glob("output.b*")}
        assert after == binaries_before

    def test_component_header_parse_failure_propagates(self, tmp_path, monkeypatch):
        h00_file = make_penetrate_outputs(tmp_path)
        expected_header = component_header(
            tmp_path, PenetrateOutputType.ALL_INTERACTIONS
        )

        def failing_from_file(filename):
            assert Path(filename) == expected_header
            raise ValueError("corrupt component header")

        monkeypatch.setattr(
            InterfileHeader, "from_file", staticmethod(failing_from_file)
        )

        with pytest.raises(ValueError, match="corrupt component header"):
            SimindToStirConverter().create_penetrate_headers_from_template(
                str(h00_file), "output", str(tmp_path)
            )

    def test_component_conversion_failure_propagates(self, tmp_path, monkeypatch):
        h00_file = make_penetrate_outputs(tmp_path)

        def failing_convert_file(
            self, input_filename, output_filename=None, *args, **kwargs
        ):
            Path(output_filename).write_text("partial component")
            raise OSError("conversion failed")

        monkeypatch.setattr(SimindToStirConverter, "convert_file", failing_convert_file)

        with pytest.raises(OSError, match="conversion failed"):
            SimindToStirConverter().create_penetrate_headers_from_template(
                str(h00_file), "output", str(tmp_path)
            )

    def test_header_write_failure_surfaces(self, tmp_path, monkeypatch):
        h00_file = make_penetrate_outputs(tmp_path)
        component = PenetrateOutputType.COLL_SCATTER_PRIMARY_ATT_BACK
        patch_failing_write(
            monkeypatch,
            component_header(tmp_path, component).name,
            OSError("disk full while writing header"),
        )

        with pytest.raises(OSError, match="disk full while writing header"):
            SimindToStirConverter().create_penetrate_headers_from_template(
                str(h00_file), "output", str(tmp_path)
            )


@pytest.mark.unit
class TestPenetrateRejectedInput:
    """A rejected input is refused before any scratch path can alias it."""

    @pytest.mark.parametrize("filename", ["case.H00", "case.txt", "case"])
    def test_rejected_input_keeps_its_bytes(self, tmp_path, filename):
        target = tmp_path / filename
        target.write_bytes(b"caller-owned bytes")

        with pytest.raises(ValueError, match="SIMIND .hNN extension"):
            SimindToStirConverter().create_penetrate_headers_from_template(
                str(target), "case", str(tmp_path)
            )

        assert target.read_bytes() == b"caller-owned bytes"
        assert [p.name for p in tmp_path.iterdir()] == [filename]

    def test_rejected_input_in_h00_directory_touches_no_other_paths(self, tmp_path):
        rejected_dir = tmp_path / "run.h00"
        rejected_dir.mkdir()
        target = rejected_dir / "case.txt"
        target.write_bytes(b"caller-owned bytes")

        # A whole-path ".h00" substitution would land on this decoy instead.
        decoy = tmp_path / "run_template.hs" / "case.txt"
        decoy.parent.mkdir()
        decoy.write_bytes(b"unrelated bytes")

        with pytest.raises(ValueError, match="SIMIND .hNN extension"):
            SimindToStirConverter().create_penetrate_headers_from_template(
                str(target), "case", str(rejected_dir)
            )

        assert target.read_bytes() == b"caller-owned bytes"
        assert decoy.read_bytes() == b"unrelated bytes"

    def test_valid_h00_in_h00_directory_uses_sibling_scratch(self, tmp_path):
        directory = tmp_path / "run.h00"
        directory.mkdir()
        h00_file = make_penetrate_outputs(directory)
        h00_before = h00_file.read_bytes()

        outputs = SimindToStirConverter().create_penetrate_headers_from_template(
            str(h00_file), "output", str(directory)
        )

        assert outputs
        assert all(Path(header).parent == directory for header in outputs.values())
        assert not (directory / "output_template.hs").exists()
        assert sorted(p.name for p in tmp_path.iterdir()) == ["run.h00"]
        assert h00_file.read_bytes() == h00_before


@pytest.mark.unit
class TestFindPenetrateH00File:
    """The output prefix must only claim its own PENETRATE outputs."""

    def test_overlapping_prefixes_do_not_collide(self, tmp_path):
        (tmp_path / "s.h00").write_text("x")
        (tmp_path / "s2.h00").write_text("x")
        (tmp_path / "sx.h00").write_text("x")

        found = SimindToStirConverter().find_penetrate_h00_file("s", str(tmp_path))

        assert found == str(tmp_path / "s.h00")
        assert SimindToStirConverter().find_penetrate_h00_file(
            "s2", str(tmp_path)
        ) == str(tmp_path / "s2.h00")

    def test_underscore_suffixed_output_matches_prefix(self, tmp_path):
        (tmp_path / "s_extra.h00").write_text("x")

        found = SimindToStirConverter().find_penetrate_h00_file("s", str(tmp_path))

        assert found == str(tmp_path / "s_extra.h00")

    def test_genuine_ambiguity_still_raises(self, tmp_path):
        (tmp_path / "s.h00").write_text("x")
        (tmp_path / "s_extra.h00").write_text("x")

        with pytest.raises(ValueError, match="Multiple .h00 files match prefix 's'"):
            SimindToStirConverter().find_penetrate_h00_file("s", str(tmp_path))

    def test_no_match_returns_none_with_warning(self, tmp_path, caplog):
        (tmp_path / "s2.h00").write_text("x")

        with caplog.at_level(logging.WARNING):
            found = SimindToStirConverter().find_penetrate_h00_file("s", str(tmp_path))

        assert found is None
        assert any(
            record.levelno == logging.WARNING
            and "No .h00 file found with prefix s" in record.getMessage()
            for record in caplog.records
        )

    def test_directory_named_like_output_is_ignored(self, tmp_path, caplog):
        (tmp_path / "s.h00").mkdir()

        with caplog.at_level(logging.WARNING):
            found = SimindToStirConverter().find_penetrate_h00_file("s", str(tmp_path))

        assert found is None
