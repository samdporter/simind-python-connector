"""The scatter-normalisation tutorial exposes five usable strategies."""

import ast
from pathlib import Path

import numpy as np
import pytest

from examples._scatter_normalisation import STRATEGIES, strategy_options
from simind_python_connector.connectors.python_connector import SimindPythonConnector


class _Array:
    def __init__(self, values):
        self.values = np.asarray(values, dtype=float)

    def as_array(self):
        return self.values


class _Model:
    def direct(self, image):
        return _Array(np.ones((1, 2, 2)))


class _Measured:
    def as_array(self):
        return np.ones((1, 2, 2))


@pytest.mark.unit
def test_every_scatter_normalisation_strategy_is_constructible():
    options = strategy_options(_Model(), _Measured(), 1.0, 2.0)
    assert set(options) == set(STRATEGIES)
    for settings in options.values():
        assert "projector" in settings
        assert "correction" in settings

    outputs = {"geom_coll_primary": _Array(np.ones((1, 2, 2)))}
    for title in ("Reference, sum", "Reference, trimmed"):
        normalise = options[title]["projector"]["normalise"]
        assert normalise(outputs, None) == pytest.approx(1.0)


@pytest.mark.unit
def test_plot_12_builds_valid_simind_output_prefixes_for_all_strategies():
    script = (
        Path(__file__).resolve().parents[1]
        / "examples"
        / "mc_scatter"
        / "plot_12_scatter_normalisation.py"
    )
    tree = ast.parse(script.read_text(), filename=str(script))
    reconstruct = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "reconstruct"
    )
    slug_assign = next(
        node
        for node in reconstruct.body
        if isinstance(node, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "slug" for t in node.targets)
    )
    slug_expr = compile(ast.Expression(slug_assign.value), str(script), "eval")

    for title in STRATEGIES:
        slug = eval(slug_expr, {"re": __import__("re"), "title": title})
        SimindPythonConnector._validate_output_prefix(f"{slug}_12345")
