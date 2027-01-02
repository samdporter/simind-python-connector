from __future__ import annotations

from types import SimpleNamespace

import pytest

from simind_python_connector.connectors._simind_materials import resolve_material_model


pytestmark = pytest.mark.unit


def _material_file(path, density, photo, compton, coherent, pair):
    path.write_text(
        "SIMIND material\n"
        f"{density} g/cm3 ! Density of the material\n"
        "Energy Photo Compton Coherent Pair\n"
        f"10 {photo} {compton} {coherent} {pair}\n"
        f"20 {photo * 2} {compton * 2} {coherent * 2} {pair * 2}\n"
    )


def _settings(tmp_path, *, threshold=1170, mode=1, exclusion1=0, exclusion2=0):
    tmp_path.joinpath("simind.ini").write_text(
        f"{exclusion1} ! 14. Exclude Main9 interactions\n"
        f"{exclusion2} ! 15. Exclude Main10 interactions\n"
        f"{threshold} ! 21. Density threshold in mg/cm3\n"
        f"{mode} ! 22. Aligned phantom map mode\n"
    )
    _material_file(tmp_path / "h2o.cr4", 1.0, 0.1, 0.2, 0.3, 0.4)
    _material_file(tmp_path / "bone.cr4", 1.85, 0.5, 0.6, 0.7, 0.8)


def test_resolver_uses_configured_materials_threshold_and_strict_exclusions(
    tmp_path, monkeypatch
):
    _settings(tmp_path, threshold=1170, exclusion1=1, exclusion2=4)
    monkeypatch.setenv("SMC_DIR", str(tmp_path))
    config = SimpleNamespace(get_data_file=lambda index: ("h2o", "bone")[index - 1])

    model = resolve_material_model(config, {}, SimpleNamespace(executable="simind"))

    assert model.density_threshold_g_cm3 == pytest.approx(1.17)
    assert model.main9.reference_density_g_cm3 == pytest.approx(1.0)
    assert model.main10.reference_density_g_cm3 == pytest.approx(1.85)
    assert model.main9.mass_attenuation(10) == pytest.approx(0.7)
    assert model.main10.mass_attenuation(10) == pytest.approx(0.5)


def test_runtime_material_and_ini_overrides_are_resolved(tmp_path, monkeypatch):
    _settings(tmp_path, threshold=1170)
    monkeypatch.setenv("SMC_DIR", str(tmp_path))
    config = SimpleNamespace(get_data_file=lambda index: "h2o")

    model = resolve_material_model(
        config,
        {"X1": "bone", "X2": "h2o", "IN": "x21,1200xx22,3x"},
        SimpleNamespace(executable="simind"),
    )

    assert model.main9.name == "bone"
    assert model.main10.name == "h2o"
    assert model.density_threshold_g_cm3 == pytest.approx(1.2)
    assert model.aligned_map_mode == 3


def test_resolver_rejects_malformed_material_ini_override(tmp_path, monkeypatch):
    _settings(tmp_path)
    monkeypatch.setenv("SMC_DIR", str(tmp_path))
    config = SimpleNamespace(get_data_file=lambda index: "h2o")

    with pytest.raises(ValueError, match="field 21 must be numeric"):
        resolve_material_model(
            config,
            {"IN": "x21,not-a-numberx"},
            SimpleNamespace(executable="simind"),
        )


@pytest.mark.parametrize("field, value", [(14, "1.9"), (15, "-1"), (22, "3.5")])
def test_resolver_rejects_invalid_integer_material_fields(
    tmp_path, monkeypatch, field, value
):
    _settings(tmp_path)
    with (tmp_path / "simind.ini").open("a") as handle:
        handle.write(f"{value} ! {field}. invalid test override\n")
    monkeypatch.setenv("SMC_DIR", str(tmp_path))
    config = SimpleNamespace(get_data_file=lambda index: "h2o")

    with pytest.raises(ValueError, match=f"field {field}"):
        resolve_material_model(config, {}, SimpleNamespace(executable="simind"))
