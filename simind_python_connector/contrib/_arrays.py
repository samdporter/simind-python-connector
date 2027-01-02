"""Array/container conversion helpers shared by contrib components."""

from __future__ import annotations

from typing import Any

import numpy as np


def _as_array(x: Any) -> np.ndarray:
    """Return a NumPy array view or copy for an array or SIRF/CIL container."""
    return np.asarray(x.as_array() if hasattr(x, "as_array") else x)


def _container_dtype(obj: Any) -> np.dtype[Any]:
    dtype = getattr(obj, "dtype", None)
    if dtype is not None:
        dt = np.dtype(dtype)
        if np.issubdtype(dt, np.floating):
            return dt
    if hasattr(obj, "as_array"):
        arr = np.asarray(obj.as_array())
        if np.issubdtype(arr.dtype, np.floating):
            return arr.dtype
    return np.dtype(np.float32)


def _to_container_like(template: Any, array: np.ndarray, out: Any = None) -> Any:
    """Wrap *array* in a container like *template*, or fill *out* in place."""
    values = np.asarray(array)
    if out is not None:
        if isinstance(out, np.ndarray):
            out[...] = values
        else:
            out.fill(values.astype(_container_dtype(out), copy=False))
        return out
    if not hasattr(template, "clone"):
        if isinstance(template, np.ndarray) and np.issubdtype(
            template.dtype, np.floating
        ):
            return values.astype(template.dtype, copy=False)
        return values
    result = template.clone()
    result.fill(values.astype(_container_dtype(template), copy=False))
    return result
