"""Verify that importing simind_python_connector.contrib stays backend-free."""

from __future__ import annotations

import subprocess
import sys

import pytest


FORBIDDEN_BACKENDS = ("cil", "sirf", "stir", "pytomography", "scipy")


@pytest.mark.unit
@pytest.mark.parametrize(
    "statement",
    [
        "import simind_python_connector",
        "import simind_python_connector.contrib",
        "import simind_python_connector.contrib.priors",
        "import simind_python_connector.contrib.preconditioners",
        "import simind_python_connector.contrib.callbacks",
        (
            "from simind_python_connector.contrib import "
            "DualWindowCallback, ESKPreconditioner, "
            "MultiWindowScatterCallback, RelativeDirectionalDifferencePrior"
        ),
    ],
)
def test_contrib_imports_do_not_load_optional_backends(statement: str) -> None:
    code = (
        "import sys; "
        f"{statement}; "
        "loaded = [m for m in sys.modules if any("
        f"m == b or m.startswith(b + '.') for b in {FORBIDDEN_BACKENDS!r})]; "
        "assert not loaded, f'Unexpected optional imports: {loaded}'"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr or result.stdout


@pytest.mark.unit
def test_top_level_package_does_not_eagerly_import_contrib() -> None:
    code = (
        "import sys, simind_python_connector; "
        "assert 'simind_python_connector.contrib' not in sys.modules"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr or result.stdout
