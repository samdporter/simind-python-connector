import math
import os
from numbers import Number

import numpy as np


# SIMIND writes per-window output names as "{prefix}_tot_w{N}.a00" into a fixed
# 60-character buffer. With the 47-character output-prefix cap, a two-digit N
# keeps the longest name (47 + 10 + 2 = 59) inside the buffer; three-digit N
# would overflow it, so the window count is capped at 99.
MAX_ENERGY_WINDOWS = 99
MAX_ENERGY_WINDOW_PREFIX_LENGTH = 15


def validate_energy_window_prefix(prefix: str) -> None:
    """Reject prefixes SIMIND truncates when reading ``.win`` files."""
    if len(prefix) > MAX_ENERGY_WINDOW_PREFIX_LENGTH:
        raise ValueError(
            "output_prefix must be at most "
            f"{MAX_ENERGY_WINDOW_PREFIX_LENGTH} characters when energy windows "
            f"are used, got {len(prefix)}"
        )


def _normalise_window_sequence(values, name: str) -> list:
    if isinstance(values, (bool, np.bool_, str, bytes)):
        raise ValueError(f"{name} must be numeric or a sequence of numbers")
    if isinstance(values, np.ndarray):
        if values.ndim == 0:
            return [values.item()]
        if values.ndim > 1:
            raise ValueError(f"{name} must be 1-dimensional, got {values.ndim}D")
        return values.tolist()
    if isinstance(values, Number):
        return [values]
    return list(values)


def validate_energy_windows(lower_bounds, upper_bounds, scatter_orders):
    """Normalise and validate energy-window arguments."""
    lower_bounds = _normalise_window_sequence(lower_bounds, "lower_bounds")
    upper_bounds = _normalise_window_sequence(upper_bounds, "upper_bounds")
    scatter_orders = _normalise_window_sequence(scatter_orders, "scatter_orders")

    if not lower_bounds:
        raise ValueError("At least one energy window must be provided")
    if not len(lower_bounds) == len(upper_bounds) == len(scatter_orders):
        raise ValueError(
            "lower_bounds, upper_bounds and scatter_orders must have same length"
        )
    if len(lower_bounds) > MAX_ENERGY_WINDOWS:
        raise ValueError(
            f"At most {MAX_ENERGY_WINDOWS} energy windows are supported, got "
            f"{len(lower_bounds)}"
        )

    validated_lower = []
    validated_upper = []
    validated_orders = []
    for lower, upper, order in zip(lower_bounds, upper_bounds, scatter_orders):
        if isinstance(lower, (bool, np.bool_, str, bytes)) or isinstance(
            upper, (bool, np.bool_, str, bytes)
        ):
            raise ValueError("Energy-window bounds must be numeric, not bool or str")
        try:
            lower_f = float(lower)
            upper_f = float(upper)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("Energy-window bounds must be numeric") from exc
        if not math.isfinite(lower_f) or not math.isfinite(upper_f):
            raise ValueError("Energy-window bounds must be finite")
        if lower_f >= upper_f:
            raise ValueError(
                f"Energy-window lower bound {lower_f} must be below "
                f"upper bound {upper_f}"
            )
        if isinstance(order, (bool, np.bool_, str, bytes)):
            raise ValueError(f"Scatter orders must be integers, got {order!r}")
        if isinstance(order, (int, np.integer)):
            order_int = int(order)
        else:
            try:
                order_f = float(order)
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValueError(
                    f"Scatter orders must be integers, got {order!r}"
                ) from exc
            if not math.isfinite(order_f):
                raise ValueError(f"Scatter orders must be finite, got {order!r}")
            order_int = int(order_f)
            if order_int != order_f:
                raise ValueError(f"Scatter orders must be integers, got {order!r}")
        if order_int < 0:
            raise ValueError(f"Scatter orders must be non-negative, got {order_int}")
        validated_lower.append(lower_f)
        validated_upper.append(upper_f)
        validated_orders.append(order_int)

    return validated_lower, validated_upper, validated_orders


def create_window_file(
    lower_bounds: list,
    upper_bounds: list,
    scatter_orders: list,
    output_filename: str | os.PathLike = "input",
):
    """
    Creates a window file for simind simulation

    Args:
        lower_bounds (list): lower bounds of energy windows
        upper_bounds (list): upper bounds of energy windows
        scatter_orders (list): scatter orders of energy windows
        output_filename (str or os.PathLike, optional): name of output file.
            Defaults to 'input'.
    """

    output_filename = os.fspath(output_filename)
    # if path suffix is not. win, add it
    if not output_filename.endswith(".win"):
        output_filename += ".win"

    lower_bounds, upper_bounds, scatter_orders = validate_energy_windows(
        lower_bounds, upper_bounds, scatter_orders
    )

    # remove previous window file if present
    if os.path.exists(output_filename):
        os.remove(output_filename)

    with open(output_filename, "w") as file:
        for lower, upper, order in zip(lower_bounds, upper_bounds, scatter_orders):
            file.write(f"{float(lower)},{float(upper)},{int(order)}\n")
