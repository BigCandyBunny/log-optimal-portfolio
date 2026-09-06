"""Return estimation: log returns, mean and shrunk covariance.

Author: Leif Naess
"""

from __future__ import annotations

import numpy as np
import pandas as pd

MIN_OBS = 20


class EstimationError(ValueError):
    """Raised when the estimation window is unusable."""


def log_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Daily log returns from a wide close-price panel.

    Args:
        prices: Wide DataFrame, index = dates, columns = tickers.

    Returns:
        DataFrame of ln(P_t / P_{t-1}), first row dropped.

    Author: Leif Naess
    """
    return np.log(prices / prices.shift(1)).iloc[1:]


def shrink_covariance(sigma: np.ndarray, n_obs: int) -> np.ndarray:
    """Shrink a covariance matrix toward its diagonal.

    Ledoit-Wolf style constant-correlation-free target: off-diagonals are
    scaled by (1 - delta), where delta = min(1, p / n_obs) so the intensity
    falls as observations grow.

    Args:
        sigma: Sample covariance (p x p).
        n_obs: Number of observations used to estimate it.

    Returns:
        Shrunk covariance, same diagonal.

    Author: Leif Naess
    """
    if n_obs <= 0:
        raise EstimationError("n_obs must be positive")
    p = sigma.shape[0]
    delta = min(1.0, p / n_obs)
    diag = np.diag(np.diag(sigma))
    return (1.0 - delta) * sigma + delta * diag


def estimate(returns: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Mean vector and shrunk covariance of per-period returns.

    Args:
        returns: DataFrame of per-period simple or log returns.

    Returns:
        (mu, Sigma) as numpy arrays.

    Raises:
        EstimationError: Fewer than MIN_OBS rows or NaNs present.

    Author: Leif Naess
    """
    if len(returns) < MIN_OBS:
        raise EstimationError(f"need >= {MIN_OBS} observations, got {len(returns)}")
    if returns.isna().any().any():
        raise EstimationError("returns contain NaN")
    x = returns.to_numpy(dtype=float)
    mu = x.mean(axis=0)
    sigma = np.cov(x, rowvar=False, ddof=1)
    sigma = np.atleast_2d(sigma)
    return mu, shrink_covariance(sigma, n_obs=len(returns))
