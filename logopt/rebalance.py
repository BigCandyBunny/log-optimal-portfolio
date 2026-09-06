"""Target weights, drift check, and order generation.

Author: Leif Naess
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from logopt.optimize import CASH, OptimizationError, fractional_kelly, log_optimal_exact

TRADING_DAYS = 252


class RebalanceError(ValueError):
    """Raised on insufficient history or inconsistent holdings/prices."""


def trailing_window(prices: pd.DataFrame, window_years: int) -> pd.DataFrame:
    """Last window_years of prices, requiring at least 80 % of the expected days.

    Args:
        prices: Wide close panel.
        window_years: Window length in years; 0 means use everything.

    Returns:
        Trailing slice.

    Raises:
        RebalanceError: History shorter than the window.

    Author: Leif Naess
    """
    if window_years <= 0:
        return prices
    idx = pd.DatetimeIndex(prices.index)
    end = idx[-1]
    start = end - pd.DateOffset(years=window_years)
    sub = prices.loc[prices.index > start]
    if len(sub) < 0.8 * TRADING_DAYS * window_years or idx[0] > start:
        raise RebalanceError(
            f"need {window_years}y of history ending {str(end)[:10]}, "
            f"have {len(sub)} rows from {str(idx[0])[:10]}"
        )
    return sub


def target_weights(
    prices: pd.DataFrame,
    window_years: int = 5,
    fraction: float = 0.5,
    w_max: float = 0.3,
) -> pd.Series:
    """Fractional-Kelly log-optimal target weights from trailing prices.

    Args:
        prices: Wide close panel.
        window_years: Estimation window.
        fraction: Kelly fraction (0.5 = half-Kelly).
        w_max: Per-asset cap on the fully-invested weights.

    Returns:
        Weights including a CASH row, summing to one.

    Author: Leif Naess
    """
    window = trailing_window(prices, window_years)
    returns = window.pct_change().dropna()
    try:
        w = log_optimal_exact(returns, w_max=w_max)
    except OptimizationError as exc:
        raise RebalanceError(str(exc)) from exc
    return fractional_kelly(w, fraction)


def current_weights(
    holdings: pd.Series, last_price: pd.Series, nav: float
) -> pd.Series:
    """Portfolio weights from share counts, last prices and total NAV.

    Args:
        holdings: Shares per ticker.
        last_price: Last close per ticker.
        nav: Total account value including cash.

    Returns:
        Weights with a CASH row = 1 - invested share.

    Raises:
        RebalanceError: Non-positive NAV or a holding without a price.

    Author: Leif Naess
    """
    if nav <= 0:
        raise RebalanceError("nav must be positive")
    missing = set(holdings.index) - set(last_price.index)
    if missing:
        raise RebalanceError(f"no price for holdings {sorted(missing)}")
    value = holdings * last_price.reindex(holdings.index)
    w = pd.Series(value / nav, dtype=float)
    w[CASH] = 1.0 - float(w.sum())
    return w


def needs_rebalance(current: pd.Series, target: pd.Series, threshold: float) -> bool:
    """True if any weight drifted more than threshold from target.

    Author: Leif Naess
    """
    idx = current.index.union(target.index)
    drift = (
        current.reindex(idx, fill_value=0.0) - target.reindex(idx, fill_value=0.0)
    ).abs()
    return bool(drift.max() > threshold)


def build_orders(
    current: pd.Series, target: pd.Series, last_price: pd.Series, nav: float
) -> pd.DataFrame:
    """Whole-share orders that move current weights to target.

    Args:
        current: Current weights (may include CASH).
        target: Target weights (may include CASH).
        last_price: Last close per ticker.
        nav: Account value.

    Returns:
        DataFrame with ticker, side, shares, price, notional; zero-share rows dropped.

    Raises:
        RebalanceError: A traded ticker has no price.

    Author: Leif Naess
    """
    tickers = [t for t in current.index.union(target.index) if t != CASH]
    missing = [
        t
        for t in tickers
        if t not in last_price.index or not np.isfinite(last_price[t])
    ]
    if missing:
        raise RebalanceError(f"no price for {missing}")
    rows = []
    for t in tickers:
        px = float(last_price.at[t])
        tgt = float(target.at[t]) if t in target.index else 0.0
        cur = float(current.at[t]) if t in current.index else 0.0
        delta = (tgt - cur) * nav
        shares = int(round(delta / px))
        if shares == 0:
            continue
        rows.append(
            {
                "ticker": t,
                "side": "BUY" if shares > 0 else "SELL",
                "shares": abs(shares),
                "price": px,
                "notional": abs(shares) * px,
            }
        )
    return pd.DataFrame(rows, columns=["ticker", "side", "shares", "price", "notional"])
