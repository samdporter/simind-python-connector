"""Small, backend-independent evaluation and output helpers for the gallery."""

from __future__ import annotations

import csv
import json
import time
from pathlib import Path
from typing import Any

import numpy as np


def cached_simulation(cache: dict[str, Any], key: str, compute: Any) -> Any:
    """Run an immutable MC expectation once per key in the current process."""
    if key not in cache:
        cache[key] = compute()
    return cache[key]


def make_run_dir(root: Path, *, phantom: str, scatter: str, seed: int) -> Path:
    """Create an unambiguous output directory for one experiment."""
    stamp = time.strftime("%Y%m%d-%H%M%S")
    path = root / f"{phantom}-{scatter}-seed{seed}-{stamp}"
    path.mkdir(parents=True, exist_ok=False)
    return path


def scatter_refresh_seed(
    base_seed: int, replicate_index: int, refresh_index: int, isotope_index: int
) -> int:
    """Return a compact, unique SIMIND RR seed for refresh/replicate/isotope."""
    values = (base_seed, replicate_index, refresh_index, isotope_index)
    if any(isinstance(value, bool) or int(value) != value for value in values):
        raise ValueError("scatter refresh seed indices must be integers")
    if (
        replicate_index < 0
        or refresh_index not in range(3)
        or isotope_index not in (0, 1)
    ):
        raise ValueError("scatter refresh seed indices are outside their valid range")
    # The experiment uses at most three refreshes per replicate. Six RR values
    # are reserved per replicate so neighboring repeats cannot collide.
    return int(
        base_seed + 100 + 6 * replicate_index + 2 * refresh_index + isotope_index
    )


def save_configuration(path: Path, config: dict[str, Any]) -> None:
    (path / "configuration.json").write_text(
        json.dumps(config, indent=2, sort_keys=True, default=str) + "\n"
    )


def save_metrics(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError("at least one metrics row is required")
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with (path / "metrics.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def activity_metrics(
    tc: np.ndarray,
    iodine: np.ndarray,
    truth_tc: np.ndarray,
    truth_iodine: np.ndarray,
    *,
    masks: dict[str, np.ndarray] | None = None,
) -> dict[str, float]:
    """Return global activity bias and optional per-region fraction/leakage."""
    estimates = (np.asarray(tc, float), np.asarray(iodine, float))
    truths = (np.asarray(truth_tc, float), np.asarray(truth_iodine, float))
    if any(a.shape != b.shape for a, b in zip(estimates, truths)):
        raise ValueError("estimate and truth arrays must have matching shapes")
    if any(not np.all(np.isfinite(a)) or np.any(a < 0) for a in estimates):
        raise ValueError("reconstructed activity must be finite and nonnegative")
    out: dict[str, float] = {}
    for name, estimate, truth in zip(("tc", "iodine"), estimates, truths):
        total = float(truth.sum())
        out[f"{name}_activity_bias_fraction"] = (
            float((estimate.sum() - total) / total) if total > 0 else 0.0
        )
    if masks:
        for label, mask in masks.items():
            region = np.asarray(mask, dtype=bool)
            if region.shape != estimates[0].shape:
                raise ValueError(f"mask {label!r} has the wrong shape")
            denominator = float((truths[0] + truths[1])[region].sum())
            true_fraction = (
                float(truths[0][region].sum() / denominator) if denominator else 0.0
            )
            estimated_total = float((estimates[0] + estimates[1])[region].sum())
            estimated_fraction = (
                float(estimates[0][region].sum() / estimated_total)
                if estimated_total
                else 0.0
            )
            out[f"{label}_tc_fraction_error"] = estimated_fraction - true_fraction
            if true_fraction <= 1e-12:
                out[f"{label}_tc_leakage_fraction"] = estimated_fraction
            elif true_fraction >= 1 - 1e-12:
                out[f"{label}_iodine_leakage_fraction"] = 1 - estimated_fraction
    return out


def validate_reconstruction(
    images: list[np.ndarray], expected_shape: tuple[int, ...]
) -> None:
    if len(images) != 2:
        raise ValueError("expected one reconstructed image per isotope")
    for image in images:
        array = np.asarray(image)
        if array.shape != expected_shape:
            raise ValueError("reconstruction is not on the original image grid")
        if not np.all(np.isfinite(array)) or np.any(array < 0):
            raise ValueError("reconstruction must be finite and nonnegative")


def simind_to_sirf_projection(values: np.ndarray) -> np.ndarray:
    """Convert SIMIND ``(view, axial, bin)`` data to SIRF ``(1, axial, view, bin)``."""
    array = np.asarray(values)
    if array.ndim != 3:
        raise ValueError("SIMIND projections must have view, axial and bin axes")
    return np.transpose(array, (1, 0, 2))[np.newaxis, ...]


def sirf_to_simind_projection(values: np.ndarray) -> np.ndarray:
    """Convert singleton-frame SIRF data to SIMIND ``(view, axial, bin)`` order."""
    array = np.asarray(values)
    if array.ndim != 4 or array.shape[0] != 1:
        raise ValueError("SIRF projections must have one frame and three spatial axes")
    return np.transpose(array[0], (1, 0, 2))
