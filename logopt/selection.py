"""Greedy forward selection by walk-forward log growth (research step 3).

Author: Leif Naess
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from logopt.optimize import OptimizationError, log_optimal_exact


class SelectionError(ValueError):
    """Raised on impossible selection requests."""


def walk_forward_growth(
    returns: pd.DataFrame, n_folds: int = 3, w_max: float = 0.3
) -> float:
    """Mean out-of-sample per-period log growth over expanding-window folds.

    The sample is cut into n_folds + 1 consecutive blocks; for fold k the
    weights are fitted on blocks [0..k] and scored on block k+1.

    Args:
        returns: Per-period simple returns.
        n_folds: Number of out-of-sample blocks.
        w_max: Per-asset cap.

    Returns:
        Mean OOS log growth per period.

    Author: Leif Naess
    """
    if n_folds < 1 or len(returns) < (n_folds + 1) * 20:
        raise SelectionError("too few rows for the requested folds")
    edges = np.linspace(0, len(returns), n_folds + 2, dtype=int)
    scores = []
    for k in range(1, n_folds + 1):
        train = returns.iloc[: edges[k]]
        test = returns.iloc[edges[k] : edges[k + 1]]
        try:
            w = log_optimal_exact(train, w_max=w_max)
        except OptimizationError:
            return float("-inf")
        scores.append(float(np.mean(np.log1p(test.to_numpy() @ w.to_numpy()))))
    return float(np.mean(scores))


def greedy_forward_select(
    returns: pd.DataFrame, n_select: int = 10, n_folds: int = 3, w_max: float = 0.3
) -> list[str]:
    """Add the asset that most raises walk-forward log growth until n_select.

    The per-asset cap is relaxed to max(w_max, 1/k) while the chosen set is
    small so the problem stays feasible.

    Args:
        returns: Per-period simple returns, one column per candidate.
        n_select: Number of assets to pick.
        n_folds: Walk-forward folds.
        w_max: Per-asset cap once the set is large enough.

    Returns:
        Chosen column names in selection order.

    Raises:
        SelectionError: More assets requested than available.

    Author: Leif Naess
    """
    candidates = list(returns.columns)
    if n_select > len(candidates) or n_select < 1:
        raise SelectionError(f"cannot pick {n_select} of {len(candidates)}")
    chosen: list[str] = []
    while len(chosen) < n_select:
        k = len(chosen) + 1
        cap = max(w_max, 1.0 / k)
        best_name, best_score = None, float("-inf")
        for c in candidates:
            if c in chosen:
                continue
            subset = pd.DataFrame(returns[chosen + [c]])
            score = walk_forward_growth(subset, n_folds, cap)
            if score > best_score:
                best_name, best_score = c, score
        if best_name is None:
            raise SelectionError("no feasible candidate")
        chosen.append(best_name)
    return chosen
