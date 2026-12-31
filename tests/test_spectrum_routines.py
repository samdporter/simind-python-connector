from pathlib import Path
from types import SimpleNamespace

import pytest

from simind_python_connector.configs import get
from simind_python_connector.connectors.python_connector import SimindPythonConnector
from simind_python_connector.core.config import RuntimeSwitches
from simind_python_connector.core.types import ScoringRoutine


@pytest.mark.unit
def test_python_connector_reports_configured_scoring_routine(tmp_path: Path):
    connector = SimindPythonConnector(
        config_source=get("AnyScan.yaml"),
        output_dir=tmp_path,
        output_prefix="routine",
    )

    connector.add_config_value(84, ScoringRoutine.PENETRATE.value)

    assert connector.get_scoring_routine() is ScoringRoutine.PENETRATE


@pytest.mark.unit
def test_penetrate_does_not_auto_select_stored_window_file(tmp_path: Path):
    connector = SimindPythonConnector(
        config_source=get("AnyScan.yaml"),
        output_dir=tmp_path,
        output_prefix="routine",
    )
    connector.set_energy_windows([100.0], [120.0], [0])
    connector.add_config_value(84, ScoringRoutine.PENETRATE.value)
    switches = RuntimeSwitches()

    selected = connector._resolve_window_file(ScoringRoutine.PENETRATE, switches)

    assert selected is None
    assert "FW" not in switches.switches


@pytest.mark.unit
def test_clear_energy_windows_removes_connector_selection(tmp_path: Path):
    connector = SimindPythonConnector(
        config_source=get("AnyScan.yaml"),
        output_dir=tmp_path,
        output_prefix="routine",
    )
    connector.set_energy_windows([100.0], [120.0], [0])
    window_file = connector._window_file_path
    assert window_file is not None and window_file.is_file()

    connector.clear_energy_windows()

    assert connector._window_file_path is None
    assert window_file.is_file()


@pytest.mark.unit
def test_pytomography_reports_and_clears_effective_routine():
    from simind_python_connector.connectors.pytomography_adaptor import (
        PyTomographySimindAdaptor,
    )

    adaptor = object.__new__(PyTomographySimindAdaptor)
    adaptor._scoring_routine = ScoringRoutine.PENETRATE
    adaptor._energy_windows = ([100.0], [120.0], [0])
    adaptor.python_connector = SimpleNamespace(
        clear_energy_windows=lambda: setattr(adaptor, "_core_windows_cleared", True),
        get_scoring_routine=lambda: ScoringRoutine.SCATTWIN,
    )

    assert adaptor.get_scoring_routine() is ScoringRoutine.PENETRATE
    adaptor.clear_energy_windows()

    assert adaptor._energy_windows is None
    assert adaptor._core_windows_cleared is True
