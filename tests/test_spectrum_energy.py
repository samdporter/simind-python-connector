"""Energy and density edge cases in SIMIND configuration."""

import numpy as np
import pytest

from simind_python_connector import SimindPythonConnector, SimulationConfig, configs
from simind_python_connector.converters.attenuation import get_attenuation_coefficient


pytestmark = pytest.mark.unit


@pytest.mark.parametrize("energy", [True, np.bool_(True)])
def test_attenuation_coefficient_rejects_boolean_energy(energy):
    with pytest.raises(ValueError, match="energy_kev"):
        get_attenuation_coefficient("water", energy)


@pytest.mark.parametrize("energy", [True, np.bool_(True), np.nan, np.inf, 0.0])
def test_configure_voxel_phantom_rejects_invalid_mu_energy(tmp_path, energy):
    connector = SimindPythonConnector(configs.get("Example.yaml"), tmp_path, "energy")
    source = np.ones((2, 2, 2), dtype=np.float32)
    mu_map = np.full_like(source, 0.15)

    with pytest.raises(ValueError, match="mu_map_energy_kev"):
        connector.configure_voxel_phantom(source, mu_map, mu_map_energy_kev=energy)


@pytest.mark.parametrize("energy", [np.nan, np.inf, True, "invalid"])
def test_config_validation_rejects_nonfinite_or_non_numeric_energy(energy, capsys):
    config = SimulationConfig(configs.get("Example.yaml"))
    config.set_value("photon_energy", energy)

    assert config.validate_parameters() is False
    assert "Photon energy must be a finite number" in capsys.readouterr().out


def test_config_validation_describes_absolute_energy_range(capsys):
    config = SimulationConfig(configs.get("Example.yaml"))
    config.set_value("photon_energy", -1500.0)

    assert config.validate_parameters() is False
    assert (
        "|photon_energy| outside typical range (10-1000 keV)" in capsys.readouterr().out
    )


def test_partial_density_underflow_warns_when_most_positive_mu_voxels_are_lost(
    tmp_path, caplog
):
    connector = SimindPythonConnector(
        configs.get("Example.yaml"), tmp_path, "underflow"
    )
    connector.get_config().set_flag(11, True)
    source = np.ones((4, 4, 4), dtype=np.float32)
    mu_map = np.full_like(source, 1e-6)
    mu_map[0, 0, 0] = 0.15

    with caplog.at_level("WARNING"):
        _, density_path = connector.configure_voxel_phantom(
            source, mu_map, voxel_size_mm=4.0, mu_map_energy_kev=140.0
        )

    density_u16 = np.fromfile(density_path, dtype=np.uint16)
    assert density_u16.max() > 0
    assert np.count_nonzero(density_u16 == 0) == density_u16.size - 1
    assert "98.4% of positive attenuation voxels" in caplog.text
    assert "63/64 voxels" in caplog.text
