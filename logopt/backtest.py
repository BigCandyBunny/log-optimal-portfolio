"""Walk-forward backtest of constant-rebalanced strategies.

Strategies:
  buy_and_hold  equal weight at start, never rebalanced
  equal_weight  equal weight, threshold rebalanced
  log_optimal   monthly refit of fractional-Kelly log-optimal weights on a
                trailing window (uses only data before the refit date)
  universal     Cover universal portfolio, weight updated daily from history

Author: Leif Naess
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from logopt.optimize import CASH, OptimizationError, fractional_kelly, log_optimal_exact
from logopt.universal import universal_weights_path

STRATEGIES = ("buy_and_hold", "equal_weight", "log_optimal", "universal")
TRADING_DAYS = 252


class BacktestError(ValueError):
    """Raised on bad configuration or unusable data."""


@dataclass(frozen=True)
class BacktestResult:
    """Wealth path, applied weights, turnover and summary metrics."""

    strategy: str
    wealth: pd.Series
    weights: pd.DataFrame
    turnover: float
    n_rebalances: int
    metrics: dict[str, float]


def metrics(
    wealth: pd.Series, turnover: float, n_rebalances: int = 0
) -> dict[str, float]:
    """Summary statistics of a wealth path.

    Args:
        wealth: Wealth indexed by date, starting near 1.
        turnover: Total one-way turnover over the path.
        n_rebalances: Number of rebalance events.

    Returns:
        Dict with final_wealth, cagr, log_growth_annual, vol_annual,
        max_drawdown, turnover_annual, rebalances_annual.

    Author: Leif Naess
    """
    r = np.log(wealth / wealth.shift(1)).dropna()
    years = max(len(r), 1) / TRADING_DAYS
    dd = wealth / wealth.cummax() - 1.0
    log_growth = float(r.sum() / years) if years > 0 else 0.0
    return {
        "final_wealth": float(wealth.iloc[-1]),
        "cagr": float(np.exp(log_growth) - 1.0),
        "log_growth_annual": log_growth,
        "vol_annual": float(r.std(ddof=1) * np.sqrt(TRADING_DAYS))
        if len(r) > 1
        else 0.0,
        "max_drawdown": float(dd.min()),
        "turnover_annual": float(turnover / years) if years > 0 else 0.0,
        "rebalances_annual": float(n_rebalances / years) if years > 0 else 0.0,
    }


def _refit_dates(index: pd.DatetimeIndex, first: pd.Timestamp) -> set[pd.Timestamp]:
    months = pd.Series(index, index=index).loc[first:]
    firsts = months.groupby([months.dt.year, months.dt.month]).first()
    return set(firsts.to_list())


def run_backtest(
    prices: pd.DataFrame,
    strategy: str,
    window_years: int = 5,
    fraction: float = 0.5,
    w_max: float = 0.3,
    threshold: float = 0.05,
    cost_bp: float = 10.0,
    n_samples: int = 5000,
) -> BacktestResult:
    """Simulate a strategy on daily closes.

    Weights are decided at the close of day t-1 and earn day t's return.
    Rebalancing costs cost_bp basis points of traded notional.

    Args:
        prices: Wide close panel.
        strategy: One of STRATEGIES.
        window_years: Trailing estimation window for log_optimal; all strategies
            start trading once it has elapsed (0 = start immediately).
        fraction: Kelly fraction for log_optimal.
        w_max: Per-asset cap for log_optimal.
        threshold: Max drift before rebalancing (0 = rebalance daily).
        cost_bp: Round-trip cost in basis points applied to one-way turnover.
        n_samples: Simplex samples for universal.

    Returns:
        BacktestResult.

    Raises:
        BacktestError: Unknown strategy or too little data.

    Author: Leif Naess
    """
    if strategy not in STRATEGIES:
        raise BacktestError(f"unknown strategy {strategy!r}; choose from {STRATEGIES}")
    if len(prices) < 3:
        raise BacktestError("need at least three price rows")
    rets = prices.pct_change().dropna()
    dates = pd.DatetimeIndex(rets.index)
    n = rets.shape[1]
    cost = cost_bp / 1e4
    cols = list(rets.columns) + [CASH]

    # Every strategy is measured from the same date: the end of the first
    # estimation window, so buy-and-hold does not get a head start on log_optimal.
    start = dates[0]
    if window_years > 0:
        start = prices.index[0] + pd.DateOffset(years=window_years)
        if start > dates[-1]:
            raise BacktestError(f"{window_years}y window exceeds available history")
    refits = _refit_dates(dates, start) if strategy == "log_optimal" else set()
    uni_path = None
    if strategy == "universal":
        uni_path = universal_weights_path(rets, n_samples=n_samples)

    wealth = np.empty(len(dates))
    applied = np.full((len(dates), n + 1), np.nan)
    w_cur = np.zeros(n + 1)
    w_cur[-1] = 1.0  # all cash until the strategy starts
    target = w_cur.copy()
    turnover = 0.0
    n_rebalances = 0
    value = 1.0

    for i, d in enumerate(dates):
        started = d >= start
        if (
            strategy in ("buy_and_hold", "equal_weight")
            and started
            and target[-1] == 1.0
        ):
            target = np.r_[np.full(n, 1.0 / n), 0.0]
        elif strategy == "log_optimal" and d in refits:
            hist = prices.loc[: d - pd.Timedelta(days=1)]
            if window_years > 0:
                hist = hist.loc[hist.index > d - pd.DateOffset(years=window_years)]
            try:
                w = fractional_kelly(
                    log_optimal_exact(hist.pct_change().dropna(), w_max), fraction
                )
            except OptimizationError as exc:
                raise BacktestError(f"refit failed at {d.date()}: {exc}") from exc
            target = w.reindex(cols).to_numpy()
        elif strategy == "universal" and uni_path is not None and started:
            target = np.r_[uni_path.iloc[i].to_numpy(), 0.0]

        drift = np.abs(w_cur - target).max()
        first_day = started and w_cur[-1] == 1.0 and target[-1] < 1.0
        rebalance = first_day or (
            strategy != "buy_and_hold"
            and (drift > threshold or (threshold == 0.0 and drift > 1e-12))
        )
        if rebalance:
            traded = 0.5 * np.abs(target - w_cur).sum()
            turnover += traded
            n_rebalances += 1
            value *= 1.0 - cost * traded
            w_cur = target.copy()

        applied[i] = w_cur if started else np.nan
        gross = 1.0 + np.r_[rets.iloc[i].to_numpy(), 0.0]
        growth = float(w_cur @ gross)
        value *= growth
        w_cur = w_cur * gross / growth
        wealth[i] = value

    keep = dates >= start
    wealth_s = pd.Series(wealth[keep], index=dates[keep], name=strategy)
    weights = pd.DataFrame(applied[keep], index=dates[keep], columns=cols)
    return BacktestResult(
        strategy=strategy,
        wealth=wealth_s,
        weights=weights,
        turnover=turnover,
        n_rebalances=n_rebalances,
        metrics=metrics(wealth_s, turnover, n_rebalances),
    )


def compare(
    prices: pd.DataFrame, strategies: tuple[str, ...] = STRATEGIES, **kwargs: object
) -> tuple[dict[str, BacktestResult], pd.DataFrame]:
    """Run several strategies and tabulate their metrics.

    Author: Leif Naess
    """
    results = {s: run_backtest(prices, s, **kwargs) for s in strategies}  # type: ignore[arg-type]
    table = pd.DataFrame({s: r.metrics for s, r in results.items()}).T
    return results, table
