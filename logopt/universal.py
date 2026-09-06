"""Cover's universal portfolio (1991), Monte Carlo over the simplex.

Each constant-rebalanced portfolio b is weighted by its realised wealth
S_t(b) = prod(1 + b . R_s); the next weight is the wealth-weighted average of b.

Author: Leif Naess
"""

from __future__ import annotations

import numpy as np
import pandas as pd


class UniversalError(ValueError):
    """Raised on unusable return input."""


def _sample_simplex(n_assets: int, n_samples: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.dirichlet(np.ones(n_assets), size=n_samples)


def _check(returns: pd.DataFrame) -> np.ndarray:
    x = returns.to_numpy(dtype=float)
    if x.ndim != 2 or x.shape[1] == 0:
        raise UniversalError("need at least one asset column")
    if len(x) and (not np.isfinite(x).all() or (x <= -1.0).any()):
        raise UniversalError("returns must be finite and > -1")
    return x


def universal_weights_path(
    returns: pd.DataFrame, n_samples: int = 20_000, seed: int = 0
) -> pd.DataFrame:
    """Weight used at each period t, computed from returns strictly before t.

    Args:
        returns: Per-period simple returns (T x N).
        n_samples: Number of simplex sample portfolios.
        seed: RNG seed.

    Returns:
        DataFrame (T x N): row t is the weight applied during period t.

    Author: Leif Naess
    """
    x = _check(returns)
    n_assets = x.shape[1]
    b = _sample_simplex(n_assets, n_samples, seed)  # S x N
    log_wealth = np.zeros(n_samples)
    out = np.empty_like(x)
    for t in range(len(x)):
        wts = np.exp(log_wealth - log_wealth.max())
        out[t] = wts @ b / wts.sum()
        log_wealth += np.log1p(b @ x[t])
    return pd.DataFrame(out, index=returns.index, columns=returns.columns)


def cover_universal(
    returns: pd.DataFrame, n_samples: int = 20_000, seed: int = 0
) -> pd.Series:
    """Next-period universal portfolio weight given the full history.

    Args:
        returns: Per-period simple returns to date (T x N); T may be zero.
        n_samples: Number of simplex sample portfolios.
        seed: RNG seed.

    Returns:
        Weights indexed by column, summing to one.

    Author: Leif Naess
    """
    x = _check(returns)
    b = _sample_simplex(x.shape[1], n_samples, seed)
    log_wealth = np.log1p(x @ b.T).sum(axis=0) if len(x) else np.zeros(n_samples)
    wts = np.exp(log_wealth - log_wealth.max())
    w = wts @ b / wts.sum()
    return pd.Series(w, index=returns.columns, name="w")
