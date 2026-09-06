"""Log-optimal (growth-optimal) portfolio weights.

Exact form: maximise mean(log(1 + R w)) over the capped simplex (cvxpy).
Closed form: f = Sigma^-1 (mu - r_f), the continuous-time Kelly approximation.

Author: Leif Naess
"""

from __future__ import annotations

import cvxpy as cp
import numpy as np
import pandas as pd

CASH = "CASH"


class OptimizationError(RuntimeError):
    """Raised when the optimizer cannot produce a valid weight vector."""


def log_optimal_exact(returns: pd.DataFrame, w_max: float = 0.3) -> pd.Series:
    """Exact log-optimal weights, long-only, fully invested, per-asset cap.

    Args:
        returns: Per-period SIMPLE returns, one column per asset.
        w_max: Maximum weight per asset.

    Returns:
        Weights indexed by column name, summing to one.

    Raises:
        OptimizationError: Infeasible cap, ruin returns (<= -1), or solver failure.

    Author: Leif Naess
    """
    n = returns.shape[1]
    if n == 0 or len(returns) == 0:
        raise OptimizationError("empty return matrix")
    if n * w_max < 1.0 - 1e-12:
        raise OptimizationError(f"cap {w_max} infeasible for {n} assets")
    x = returns.to_numpy(dtype=float)
    if not np.isfinite(x).all():
        raise OptimizationError("returns contain NaN or inf")
    if (x <= -1.0).any():
        raise OptimizationError("a return of -100 % or worse makes log growth -inf")
    w = cp.Variable(n)
    objective = cp.Maximize(cp.sum(cp.log(1 + x @ w)) / len(x))
    constraints = [cp.sum(w) == 1, w >= 0, w <= w_max]  # pyright: ignore[reportArgumentType]
    problem = cp.Problem(objective, constraints)  # pyright: ignore[reportArgumentType]
    # The growth surface is flat near the optimum (a 1e-3 weight move changes
    # growth by ~1e-7), so Clarabel's default 1e-8 tolerances occasionally stall
    # in floating-point noise and report OPTIMAL_INACCURATE. 1e-6 clears every
    # window on ten years of daily data and moves weights by < 3e-3.
    try:
        problem.solve(
            solver=cp.CLARABEL, tol_gap_abs=1e-6, tol_gap_rel=1e-6, tol_feas=1e-6
        )
    except cp.SolverError as exc:
        raise OptimizationError(f"solver failed: {exc}") from exc
    if problem.status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE) or w.value is None:
        raise OptimizationError(f"solver status {problem.status}")
    vals = np.clip(np.asarray(w.value, dtype=float), 0.0, w_max)
    vals = vals / vals.sum()
    return pd.Series(vals, index=returns.columns, name="w")


def fractional_kelly(weights: pd.Series, fraction: float = 0.5) -> pd.Series:
    """Blend log-optimal weights with cash.

    Args:
        weights: Fully-invested weights summing to one.
        fraction: Kelly fraction in (0, 1]; 0.5 = half-Kelly.

    Returns:
        Weights with an added CASH row so the total is still one.

    Author: Leif Naess
    """
    if not 0.0 < fraction <= 1.0:
        raise OptimizationError(f"fraction must be in (0, 1], got {fraction}")
    out = weights * fraction
    out[CASH] = 1.0 - fraction
    return out


def kelly_closed_form(
    mu: np.ndarray,
    sigma: np.ndarray,
    r_f: float,
    fraction: float,
    w_max: float,
    lev_max: float,
) -> np.ndarray:
    """Continuous-time Kelly fractions f = fraction * Sigma^-1 (mu - r_f).

    Clipped to [0, w_max] per asset and scaled down if the sum exceeds lev_max.

    Args:
        mu: Per-period expected returns.
        sigma: Per-period covariance.
        r_f: Per-period risk-free rate.
        fraction: Kelly fraction.
        w_max: Per-asset cap.
        lev_max: Maximum gross exposure.

    Returns:
        Fraction vector (need not sum to one; remainder is cash).

    Author: Leif Naess
    """
    try:
        f = np.linalg.solve(sigma, mu - r_f)
    except np.linalg.LinAlgError as exc:
        raise OptimizationError("singular covariance") from exc
    f = np.clip(fraction * f, 0.0, w_max)
    total = f.sum()
    if total > lev_max:
        f = f * lev_max / total
    return f
