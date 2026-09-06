"""Shared fixtures: synthetic return and price panels.

Author: Leif Naess
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


def make_prices(
    n_days: int = 1500, n_assets: int = 4, seed: int = 0, start: str = "2015-01-01"
) -> pd.DataFrame:
    """Geometric random-walk close prices, business-day index.

    Args:
        n_days: Number of trading days.
        n_assets: Number of tickers (named A, B, C, ...).
        seed: RNG seed.
        start: First date.

    Returns:
        Wide DataFrame, index = dates, columns = tickers.

    Author: Leif Naess
    """
    rng = np.random.default_rng(seed)
    mu = np.linspace(0.0002, 0.0006, n_assets)
    sigma = np.linspace(0.01, 0.02, n_assets)
    r = rng.normal(mu, sigma, size=(n_days, n_assets))
    idx = pd.bdate_range(start, periods=n_days)
    cols = [chr(ord("A") + i) for i in range(n_assets)]
    return pd.DataFrame(100.0 * np.exp(np.cumsum(r, axis=0)), index=idx, columns=cols)


@pytest.fixture
def prices() -> pd.DataFrame:
    """Four-asset synthetic price panel."""
    return make_prices()


@pytest.fixture
def simple_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Simple daily returns of the price fixture."""
    return prices.pct_change().dropna()
