"""Tests for logopt.backtest.

Author: Leif Naess
"""

import numpy as np
import pandas as pd
import pytest

from logopt.backtest import BacktestError, BacktestResult, metrics, run_backtest
from tests.conftest import make_prices


def test_buy_and_hold_equal_weight_no_cost_matches_wealth() -> None:
    p = make_prices(n_days=300, n_assets=2)
    res = run_backtest(p, strategy="buy_and_hold", cost_bp=0.0, window_years=0)
    final = res.wealth.iloc[-1]
    expected = 0.5 * (
        p["A"].iloc[-1] / p["A"].iloc[0] + p["B"].iloc[-1] / p["B"].iloc[0]
    )
    assert final == pytest.approx(expected, rel=1e-6)


def test_equal_weight_daily_rebalance_no_cost() -> None:
    p = make_prices(n_days=100, n_assets=3)
    res = run_backtest(
        p, strategy="equal_weight", cost_bp=0.0, threshold=0.0, window_years=0
    )
    r = p.pct_change().dropna()
    expected = np.prod(1 + r.mean(axis=1))
    assert res.wealth.iloc[-1] == pytest.approx(expected, rel=1e-6)


def test_costs_reduce_wealth() -> None:
    p = make_prices(n_days=300, n_assets=3)
    free = run_backtest(
        p, strategy="equal_weight", cost_bp=0.0, threshold=0.0, window_years=0
    )
    paid = run_backtest(
        p, strategy="equal_weight", cost_bp=50.0, threshold=0.0, window_years=0
    )
    assert paid.wealth.iloc[-1] < free.wealth.iloc[-1]
    assert paid.turnover > 0


def test_log_optimal_walk_forward_runs_and_uses_only_past() -> None:
    p = make_prices(n_days=1200, n_assets=3)
    res = run_backtest(
        p, strategy="log_optimal", window_years=2, fraction=0.5, w_max=0.6, cost_bp=10.0
    )
    assert isinstance(res, BacktestResult)
    # first weight decision happens only after the window is available
    first_active = res.weights.dropna(how="all").index[0]
    assert first_active >= p.index[0] + pd.DateOffset(years=2)
    assert np.isfinite(res.wealth).all()


def test_universal_strategy_runs() -> None:
    p = make_prices(n_days=400, n_assets=3)
    res = run_backtest(p, strategy="universal", window_years=0, n_samples=300)
    assert len(res.wealth) == len(p) - 1


def test_unknown_strategy_raises() -> None:
    p = make_prices(n_days=50, n_assets=2)
    with pytest.raises(BacktestError):
        run_backtest(p, strategy="nope", window_years=0)


def test_metrics_max_drawdown() -> None:
    wealth = pd.Series(
        [1.0, 1.2, 0.9, 1.0], index=pd.bdate_range("2024-01-01", periods=4)
    )
    m = metrics(wealth, turnover=0.0)
    assert m["max_drawdown"] == pytest.approx(-0.25)
    assert m["final_wealth"] == pytest.approx(1.0)


def test_all_strategies_share_a_start_date() -> None:
    p = make_prices(n_days=1000, n_assets=3)
    bh = run_backtest(p, strategy="buy_and_hold", window_years=2)
    lo = run_backtest(p, strategy="log_optimal", window_years=2, w_max=0.6)
    assert bh.wealth.index[0] == lo.wealth.index[0]
    assert bh.wealth.index[0] >= p.index[0] + pd.DateOffset(years=2)
    assert len(bh.wealth) == len(lo.wealth)


def test_rebalance_count_daily_vs_threshold() -> None:
    p = make_prices(n_days=300, n_assets=3)
    daily = run_backtest(p, strategy="equal_weight", threshold=0.0, window_years=0)
    thr = run_backtest(p, strategy="equal_weight", threshold=0.05, window_years=0)
    bh = run_backtest(p, strategy="buy_and_hold", window_years=0)
    assert daily.n_rebalances == len(daily.wealth)
    assert 1 <= thr.n_rebalances < daily.n_rebalances
    assert bh.n_rebalances == 1
