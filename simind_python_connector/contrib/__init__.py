"""Contributed reconstruction priors, preconditioners, and callbacks.

Optional backends such as CIL and SIRF are imported lazily when objects are
instantiated or invoked, keeping the core package importable without them.
"""

from __future__ import annotations

import importlib
from typing import Any


_EXPORTS = {
    "DualWindowCallback": ".callbacks",
    "ESKPreconditioner": ".preconditioners",
    "MultiWindowScatterCallback": ".callbacks",
    "RelativeDirectionalDifferencePrior": ".priors",
}


def __getattr__(name: str) -> Any:
    module_name = _EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = importlib.import_module(module_name, __name__)
    obj = getattr(module, name)
    globals()[name] = obj
    return obj


__all__ = [
    "DualWindowCallback",
    "ESKPreconditioner",
    "MultiWindowScatterCallback",
    "RelativeDirectionalDifferencePrior",
]
