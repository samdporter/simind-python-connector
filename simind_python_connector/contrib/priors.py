"""CT-guided edge-preserving priors for iterative reconstruction."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from simind_python_connector.contrib._arrays import _as_array, _to_container_like


_CIL_PRIOR_CACHE: dict[type[Any], type[Any]] = {}


def _resolve_cil_prior_class() -> type[Any] | None:
    try:
        from cil.optimisation.functions import Function as _CILFunction
    except ImportError:
        return None
    cached = _CIL_PRIOR_CACHE.get(_CILFunction)
    if cached is None:

        class _CILRelativeDirectionalDifferencePrior(
            RelativeDirectionalDifferencePrior, _CILFunction
        ):
            pass

        _CIL_PRIOR_CACHE[_CILFunction] = _CILRelativeDirectionalDifferencePrior
        cached = _CILRelativeDirectionalDifferencePrior
    return cached


class RelativeDirectionalDifferencePrior:
    """Ehrhardt-Betcke CT-guided Relative Directional Difference Prior (RDDP).

    When CIL is installed, instances inherit lazily from
    ``cil.optimisation.functions.Function`` so they compose with CIL
    ``SumFunction`` and optimisation algorithms without eagerly importing CIL.
    """

    def __new__(cls, *args: Any, **kwargs: Any) -> Any:
        if cls is RelativeDirectionalDifferencePrior:
            cil_cls = _resolve_cil_prior_class()
            if cil_cls is not None:
                return super().__new__(cil_cls)
        return super().__new__(cls)

    def __init__(
        self,
        mu_ref: Any,
        beta: float,
        gamma: float = 2.0,
        eps: float = 1e-3,
        eta_rel: float = 0.02,
    ) -> None:
        super().__init__()
        beta_val = float(beta)
        gamma_val = float(gamma)
        eps_val = float(eps)
        eta_rel_val = float(eta_rel)
        if not math.isfinite(beta_val) or beta_val < 0.0:
            raise ValueError(f"beta must be finite and >= 0, got {beta}")
        if not math.isfinite(gamma_val) or gamma_val < 0.0:
            raise ValueError(f"gamma must be finite and >= 0, got {gamma}")
        if not math.isfinite(eps_val) or eps_val <= 0.0:
            raise ValueError(f"eps must be finite and > 0, got {eps}")
        if not math.isfinite(eta_rel_val) or eta_rel_val <= 0.0:
            raise ValueError(f"eta_rel must be finite and > 0, got {eta_rel}")

        mu_arr = _as_array(mu_ref).astype(np.float64)
        if mu_arr.ndim != 3:
            raise ValueError(f"mu_ref must be 3D, got shape {mu_arr.shape}")
        if min(mu_arr.shape) < 2:
            raise ValueError(
                f"mu_ref dimensions must all be >= 2, got shape {mu_arr.shape}"
            )
        if not np.all(np.isfinite(mu_arr)):
            raise ValueError("mu_ref must contain only finite values")

        self.beta = beta_val
        self.gamma = gamma_val
        self.eps = eps_val
        self.eta_rel = eta_rel_val
        self._shape = mu_arr.shape

        gz, gy, gx = np.gradient(mu_arr)
        gnorm = np.sqrt(gz**2 + gy**2 + gx**2)
        eta = max(self.eta_rel * float(gnorm.max()), 1e-12)
        denom = np.sqrt(gnorm**2 + eta**2)
        self._axis_weights = [1.0 - (g / denom) ** 2 for g in (gz, gy, gx)]

    def _eval(
        self,
        x_arr: np.ndarray,
        compute_grad: bool = False,
        compute_diag_hessian: bool = False,
    ) -> tuple[float, np.ndarray | None, np.ndarray | None]:
        raw = x_arr.astype(np.float64)
        if raw.shape != self._shape:
            raise ValueError(
                f"x shape {raw.shape} does not match mu_ref shape {self._shape}"
            )
        x = np.maximum(raw, 0.0)
        val = 0.0
        grad = np.zeros_like(x) if compute_grad else None
        h_diag = np.zeros_like(x) if compute_diag_hessian else None
        for ax, w in enumerate(self._axis_weights):
            s0, s1 = [slice(None)] * 3, [slice(None)] * 3
            s0[ax], s1[ax] = slice(None, -1), slice(1, None)
            t0_sl, t1_sl = tuple(s0), tuple(s1)
            u, v = x[t0_sl], x[t1_sl]
            d = u - v
            abs_d = np.abs(d)
            den = u + v + self.gamma * abs_d + self.eps
            w_edge = w[t0_sl] + w[t1_sl]
            val += 0.5 * self.beta * float(np.sum(w_edge * (d**2 / den)))
            if compute_grad and grad is not None:
                c = 0.5 * self.beta * w_edge * d / (den**2)
                grad[t0_sl] += c * (u + 3.0 * v + self.gamma * abs_d + 2.0 * self.eps)
                grad[t1_sl] -= c * (3.0 * u + v + self.gamma * abs_d + 2.0 * self.eps)
            if compute_diag_hessian and h_diag is not None:
                sgn = np.sign(d)
                num_u = den - (1.0 + self.gamma * sgn) * d
                num_v = den - (1.0 - self.gamma * sgn) * (-d)
                den3 = den**3
                h_diag[t0_sl] += self.beta * w_edge * (num_u**2) / den3
                h_diag[t1_sl] += self.beta * w_edge * (num_v**2) / den3
        return val, grad, h_diag

    def __call__(self, x: Any) -> float:
        """Evaluate the RDDP penalty at *x*."""
        return self._eval(_as_array(x), compute_grad=False)[0]

    def gradient(self, x: Any, out: Any = None) -> Any:
        """Return the RDDP gradient at *x*, optionally writing into *out*."""
        _, grad, _ = self._eval(_as_array(x), compute_grad=True)
        return _to_container_like(x, grad, out=out)

    def diag_hessian(self, x: Any, out: Any = None) -> Any:
        """Return the analytical diagonal of the RDDP Hessian at *x*."""
        _, _, h_diag = self._eval(_as_array(x), compute_diag_hessian=True)
        return _to_container_like(x, h_diag, out=out)
