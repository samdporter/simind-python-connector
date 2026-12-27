"""Numerical tools for multi-isotope, multi-window SPECT reconstruction."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np


def _response(m: Any, *, full_rank: bool = False) -> np.ndarray:
    matrix = np.asarray(m, dtype=float)
    if matrix.ndim != 2 or not np.all(np.isfinite(matrix)) or np.any(matrix < 0):
        raise ValueError("response must be a finite, nonnegative 2D matrix")
    if matrix.shape[0] == 0 or matrix.shape[1] == 0:
        raise ValueError("response must have at least one window and isotope")
    if full_rank:
        singular_values = np.linalg.svd(matrix, compute_uv=False)
        if np.linalg.matrix_rank(matrix) < matrix.shape[1]:
            raise ValueError(
                "response must have full column rank; "
                f"singular values={singular_values.tolist()}"
            )
    return matrix


def response_diagnostics(m: Any) -> dict[str, Any]:
    """Return singular values and condition number for an unmixing response."""
    matrix = _response(m, full_rank=True)
    singular_values = np.linalg.svd(matrix, compute_uv=False)
    return {
        "singular_values": singular_values,
        "condition_number": float(singular_values[0] / singular_values[-1]),
    }


def mix(m: Any, p: Any) -> np.ndarray:
    """Mix isotope-first projections into window-first projections."""
    matrix = _response(m)
    values = np.asarray(p)
    if values.ndim < 1 or values.shape[0] != matrix.shape[1]:
        raise ValueError(
            f"projection isotope axis must be {matrix.shape[1]}, got {values.shape}"
        )
    return np.tensordot(matrix, values, axes=(1, 0))


def backmix(m: Any, r: Any) -> np.ndarray:
    """Apply the transpose of the spectral response to window-first data."""
    matrix = _response(m)
    values = np.asarray(r)
    if values.ndim < 1 or values.shape[0] != matrix.shape[0]:
        raise ValueError(
            f"residual window axis must be {matrix.shape[0]}, got {values.shape}"
        )
    return np.tensordot(matrix.T, values, axes=(1, 0))


def poisson_nll(measured: Any, expected: Any) -> float:
    """Poisson NLL without data-only factorials.

    A zero expected rate is valid for a zero observation and has infinite NLL
    for a positive observation.
    """
    y, mu = np.asarray(measured, dtype=float), np.asarray(expected, dtype=float)
    if y.shape != mu.shape or np.any(~np.isfinite(y)) or np.any(y < 0):
        raise ValueError(
            "measured data must be finite, nonnegative, and match expected"
        )
    if np.any(~np.isfinite(mu)) or np.any(mu < 0):
        raise ValueError("expected counts must be finite and nonnegative")
    if np.any((y > 0) & (mu == 0)):
        return float("inf")
    terms = mu.copy()
    positive = y > 0
    terms[positive] -= y[positive] * np.log(mu[positive])
    return float(np.sum(terms))


def _operators(models: Sequence[Callable], adjoints: Sequence[Callable] | None, n: int):
    if len(models) != n:
        raise ValueError(f"expected {n} forward models, got {len(models)}")
    if adjoints is None:
        resolved = []
        for model in models:
            adjoint = getattr(model, "adjoint", None)
            if not callable(adjoint):
                raise ValueError(
                    "each forward model needs an adjoint or adjoint_models"
                )
            resolved.append(adjoint)
        adjoints = resolved
    if len(adjoints) != n or not all(callable(fn) for fn in adjoints):
        raise ValueError(f"expected {n} callable adjoint models")
    return models, adjoints


def _em_reconstruct(
    response: Any,
    forward_models: Sequence[Callable],
    measured: Any,
    scatter: Any = None,
    initial: Sequence[Any] | None = None,
    adjoint_models: Sequence[Callable] | None = None,
    iterations: int = 20,
    tolerance: float | None = None,
    *,
    allow_zero_locked: bool = False,
) -> tuple[list[np.ndarray], list[float]]:
    """Full-data Poisson EM for fixed additive scatter.

    The returned objective history includes the initial estimate. Forward and
    adjoint operators act on one isotope image/projection at a time. Individual
    image voxels may start at zero and remain zero under multiplicative EM; each
    isotope must have some positive initial support.
    """
    matrix = _response(response, full_rank=True)
    if iterations < 0:
        raise ValueError("iterations must be nonnegative")
    forward_models, adjoint_models = _operators(
        forward_models, adjoint_models, matrix.shape[1]
    )
    y = np.asarray(measured, dtype=float)
    if (
        y.ndim < 1
        or y.shape[0] != matrix.shape[0]
        or np.any(~np.isfinite(y))
        or np.any(y < 0)
    ):
        raise ValueError("measured must be finite, nonnegative, and window-first")
    additive = np.zeros_like(y) if scatter is None else np.asarray(scatter, dtype=float)
    if (
        additive.shape != y.shape
        or np.any(~np.isfinite(additive))
        or np.any(additive < 0)
    ):
        raise ValueError("scatter must be finite, nonnegative, and match measured")
    if initial is None or len(initial) != matrix.shape[1]:
        if initial is not None:
            raise ValueError(f"expected {matrix.shape[1]} initial images")
        raise ValueError("initial images are required")
    x = [np.asarray(image, dtype=float).copy() for image in initial]
    if any(np.any(~np.isfinite(image)) or np.any(image < 0) for image in x):
        raise ValueError("initial images must be finite and nonnegative")
    if not allow_zero_locked and any(not np.any(image > 0) for image in x):
        raise ValueError(
            "each isotope needs positive initial support; multiplicative EM "
            "cannot recover an isotope initialized entirely at zero"
        )

    def predicted() -> np.ndarray:
        projections = [
            np.asarray(fn(image), dtype=float) for fn, image in zip(forward_models, x)
        ]
        if any(p.shape != y.shape[1:] for p in projections):
            raise ValueError(
                "all model projections must match measured trailing dimensions"
            )
        return mix(matrix, np.stack(projections)) + additive

    sensitivity_projection = backmix(matrix, np.ones_like(y))
    sensitivities = [
        np.asarray(fn(sensitivity_projection[n]), dtype=float)
        for n, fn in enumerate(adjoint_models)
    ]
    initial_prediction = predicted()
    if np.any((y > 0) & (initial_prediction == 0)):
        raise ValueError(
            "positive measured bins must have positive predicted support; "
            "check initial images, forward models, and scatter"
        )
    history = [poisson_nll(y, initial_prediction)]
    for _ in range(iterations):
        mu = predicted()
        ratio = np.divide(y, mu, out=np.zeros_like(y), where=mu > 0)
        backprojected = backmix(matrix, ratio)
        updated = []
        for n, adjoint in enumerate(adjoint_models):
            numerator = np.asarray(adjoint(backprojected[n]), dtype=float)
            denominator = sensitivities[n]
            if numerator.shape != x[n].shape or denominator.shape != x[n].shape:
                raise ValueError("adjoint output shape must match its image")
            value = x[n] * np.divide(
                numerator,
                denominator,
                out=np.zeros_like(numerator),
                where=denominator > 0,
            )
            updated.append(np.maximum(value, 0))
        x = updated
        objective = poisson_nll(y, predicted())
        if objective > history[-1] + 1e-10 * max(1.0, abs(history[-1])):
            raise RuntimeError("EM objective increased beyond numerical roundoff")
        history.append(objective)
        if tolerance is not None and abs(history[-2] - objective) <= tolerance * max(
            1.0, abs(history[-2])
        ):
            break
    return x, history


def em_reconstruct(
    response: Any,
    forward_models: Sequence[Callable],
    measured: Any,
    scatter: Any = None,
    initial: Sequence[Any] | None = None,
    adjoint_models: Sequence[Callable] | None = None,
    iterations: int = 20,
    tolerance: float | None = None,
) -> tuple[list[np.ndarray], list[float]]:
    """Public EM entry point; every isotope needs positive initial support."""
    return _em_reconstruct(
        response,
        forward_models,
        measured,
        scatter,
        initial,
        adjoint_models,
        iterations,
        tolerance,
    )


def ppgd_reconstruct(
    response: Any,
    forward_models: Sequence[Callable],
    measured: Any,
    scatter: Any = None,
    initial: Sequence[Any] | None = None,
    adjoint_models: Sequence[Callable] | None = None,
    iterations: int = 100,
    tolerance: float | None = None,
) -> tuple[list[np.ndarray], list[float]]:
    """Preconditioned projected gradient for the fixed-scatter KL objective.

    Individual zero image voxels are valid; every isotope must have positive
    starting support somewhere to avoid a zero-locked multiplicative direction.
    """
    if iterations < 0:
        raise ValueError("iterations must be nonnegative")
    matrix = _response(response, full_rank=True)
    forward_models, adjoint_models = _operators(
        forward_models, adjoint_models, matrix.shape[1]
    )
    y = np.asarray(measured, dtype=float)
    additive = np.zeros_like(y) if scatter is None else np.asarray(scatter, dtype=float)
    if (
        y.ndim < 1
        or y.shape[0] != matrix.shape[0]
        or np.any(~np.isfinite(y))
        or np.any(y < 0)
        or additive.shape != y.shape
        or np.any(~np.isfinite(additive))
        or np.any(additive < 0)
    ):
        raise ValueError("measured and scatter must be valid window-first arrays")
    if initial is None or len(initial) != matrix.shape[1]:
        raise ValueError(f"expected {matrix.shape[1]} initial images")
    x = [np.asarray(image, dtype=float).copy() for image in initial]
    if any(np.any(~np.isfinite(image)) or np.any(image < 0) for image in x):
        raise ValueError("initial images must be finite and nonnegative")
    if any(not np.any(image > 0) for image in x):
        raise ValueError(
            "each isotope needs positive initial support; projected updates "
            "cannot recover an isotope initialized entirely at zero"
        )

    def predicted(images: list[np.ndarray]) -> np.ndarray:
        projections = [
            np.asarray(model(image), dtype=float)
            for model, image in zip(forward_models, images)
        ]
        if any(projection.shape != y.shape[1:] for projection in projections):
            raise ValueError(
                "model projections must match measured trailing dimensions"
            )
        return mix(matrix, np.stack(projections)) + additive

    sensitivity = backmix(matrix, np.ones_like(y))
    diagonal = [
        np.asarray(adjoint(sensitivity[index]), dtype=float)
        for index, adjoint in enumerate(adjoint_models)
    ]
    initial_prediction = predicted(x)
    if np.any((y > 0) & (initial_prediction == 0)):
        raise ValueError(
            "positive measured bins must have positive predicted support; "
            "check initial images, forward models, and scatter"
        )
    history = [poisson_nll(y, initial_prediction)]
    for _ in range(iterations):
        mu = predicted(x)
        ratio = np.divide(y, mu, out=np.zeros_like(y), where=mu > 0)
        projection_gradient = backmix(matrix, 1.0 - ratio)
        gradient = [
            np.asarray(adjoint(projection_gradient[index]), dtype=float)
            for index, adjoint in enumerate(adjoint_models)
        ]
        direction = [
            np.divide(
                image,
                denom,
                out=np.zeros_like(image),
                where=denom > 0,
            )
            * grad
            for image, denom, grad in zip(x, diagonal, gradient)
        ]
        step = 1.0
        current = history[-1]
        while step > 1e-12:
            candidate = [
                np.maximum(image - step * change, 0)
                for image, change in zip(x, direction)
            ]
            objective = poisson_nll(y, predicted(candidate))
            if objective <= current + 1e-12 * max(1.0, abs(current)):
                break
            step *= 0.5
        if step <= 1e-12:
            break
        x = candidate
        history.append(objective)
        if tolerance is not None and abs(current - objective) <= tolerance * max(
            1.0, abs(current)
        ):
            break
    return x, history


def iterative_scatter_em(
    response: Any,
    forward_models: Sequence[Callable],
    measured: Any,
    initial: Sequence[Any],
    simulate_scatter: Callable[[list[np.ndarray]], Any],
    adjoint_models: Sequence[Callable] | None = None,
    iterations: int = 20,
    refresh_iterations: Sequence[int] = (5, 10, 15),
) -> tuple[list[np.ndarray], list[float], list[dict[str, Any]]]:
    """Run fixed-scatter EM between scheduled native scatter simulations.

    ``simulate_scatter`` receives current isotope image maps and must return
    nonnegative, already window-ordered additive scatter counts. The first
    estimate replaces zero scatter; subsequent estimates are blended equally
    with the previous estimate. Returned update records capture each estimate
    and the scatter used after blending.
    """
    if iterations < 0:
        raise ValueError("iterations must be nonnegative")
    if not callable(simulate_scatter):
        raise ValueError("simulate_scatter must be callable")
    raw_schedule = tuple(refresh_iterations)
    if any(isinstance(step, bool) or int(step) != step for step in raw_schedule):
        raise ValueError("refresh_iterations must contain integer steps")
    schedule = tuple(int(step) for step in raw_schedule)
    if (
        any(step <= 0 or step > iterations for step in schedule)
        or tuple(sorted(set(schedule))) != schedule
    ):
        raise ValueError(
            "refresh_iterations must be unique, increasing, and within the run"
        )
    matrix = _response(response, full_rank=True)
    forward_models, adjoint_models = _operators(
        forward_models, adjoint_models, matrix.shape[1]
    )
    y = np.asarray(measured, dtype=float)
    if (
        y.ndim < 1
        or y.shape[0] != matrix.shape[0]
        or np.any(~np.isfinite(y))
        or np.any(y < 0)
    ):
        raise ValueError("measured must be finite, nonnegative, and window-first")
    scatter = np.zeros_like(y)
    images = [np.asarray(image, dtype=float).copy() for image in initial]
    if len(images) != matrix.shape[1]:
        raise ValueError(f"expected {matrix.shape[1]} initial images")
    if any(np.any(~np.isfinite(image)) or np.any(image < 0) for image in images):
        raise ValueError("initial images must be finite and nonnegative")
    if any(not np.any(image > 0) for image in images):
        raise ValueError("each isotope needs positive initial support for EM")

    def objective_for(images: list[np.ndarray], background: np.ndarray) -> float:
        projections = [
            np.asarray(model(image), dtype=float)
            for model, image in zip(forward_models, images)
        ]
        if any(projection.shape != y.shape[1:] for projection in projections):
            raise ValueError(
                "model projections must match measured trailing dimensions"
            )
        return poisson_nll(y, mix(matrix, np.stack(projections)) + background)

    history: list[float] = []
    records: list[dict[str, Any]] = []
    reference_images = [image.copy() for image in images]
    completed = 0
    for step in range(1, iterations + 1):
        images, segment = _em_reconstruct(
            matrix,
            forward_models,
            y,
            scatter,
            images,
            adjoint_models,
            iterations=1,
            allow_zero_locked=True,
        )
        if not history:
            history.extend(segment)
        else:
            history.append(segment[-1])
        completed = step
        if step in schedule:
            fresh = np.asarray(
                simulate_scatter([image.copy() for image in images]), dtype=float
            )
            if (
                fresh.shape != y.shape
                or np.any(~np.isfinite(fresh))
                or np.any(fresh < 0)
            ):
                raise ValueError(
                    "scatter simulator must return valid window-first counts"
                )
            objective_before = history[-1]
            previous_scatter = scatter
            scatter = fresh if not records else 0.5 * (scatter + fresh)
            objective_after = objective_for(images, scatter)
            history.append(objective_after)
            image_delta = float(
                np.sqrt(
                    sum(
                        np.sum((image - previous) ** 2)
                        for image, previous in zip(images, reference_images)
                    )
                )
            )
            current_image_norm = float(
                np.sqrt(sum(np.sum(image**2) for image in images))
            )
            previous_image_norm = float(
                np.sqrt(sum(np.sum(previous**2) for previous in reference_images))
            )
            image_scale = max(current_image_norm, previous_image_norm)
            scatter_delta = float(np.linalg.norm(scatter - previous_scatter))
            scatter_scale = max(
                float(np.linalg.norm(previous_scatter)),
                float(np.linalg.norm(scatter)),
            )
            records.append(
                {
                    "iteration": step,
                    "estimate": fresh.copy(),
                    "scatter": scatter.copy(),
                    "scatter_fraction": float(np.sum(scatter) / max(np.sum(y), 1.0)),
                    "scatter_change_l2": scatter_delta,
                    "scatter_change_fraction": scatter_delta
                    / max(scatter_scale, 1e-12),
                    "image_change_l2": image_delta,
                    "image_change_fraction": image_delta / max(image_scale, 1e-12),
                    "objective_before": objective_before,
                    "objective_after": objective_after,
                }
            )
            reference_images = [image.copy() for image in images]
    if completed == 0:
        history.append(objective_for(images, scatter))
    return images, history, records
