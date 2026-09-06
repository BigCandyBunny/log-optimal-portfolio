"""Tests for logopt.rebalance.

Author: Leif Naess
"""

import pandas as pd
import pytest

from logopt.rebalance import (
    RebalanceError,
    build_orders,
    current_weights,
    needs_rebalance,
    target_weights,
)


def test_target_weights_sum_to_one_including_cash(prices: pd.DataFrame) -> None:
    w = target_weights(prices, window_years=5, fraction=0.5, w_max=0.3)
    assert w.sum() == pytest.approx(1.0, abs=1e-6)
    assert w["CASH"] == pytest.approx(0.5, abs=1e-6)
    assert set(prices.columns) <= set(w.index)


def test_target_weights_requires_enough_history() -> None:
    p = pd.DataFrame(
        {"A": [1.0, 1.01, 1.02]}, index=pd.bdate_range("2024-01-01", periods=3)
    )
    with pytest.raises(RebalanceError):
        target_weights(p, window_years=5, fraction=0.5, w_max=1.0)


def test_current_weights_from_holdings() -> None:
    holdings = pd.Series({"A": 10, "B": 20})
    last = pd.Series({"A": 50.0, "B": 25.0})
    w = current_weights(holdings, last, nav=2000.0)
    assert w["A"] == pytest.approx(0.25)
    assert w["B"] == pytest.approx(0.25)
    assert w["CASH"] == pytest.approx(0.5)


def test_needs_rebalance_threshold() -> None:
    cur = pd.Series({"A": 0.5, "B": 0.5, "CASH": 0.0})
    tgt = pd.Series({"A": 0.53, "B": 0.47, "CASH": 0.0})
    assert not needs_rebalance(cur, tgt, threshold=0.05)
    assert needs_rebalance(cur, tgt, threshold=0.02)


def test_build_orders_closes_drift() -> None:
    cur = pd.Series({"A": 0.25, "B": 0.25, "CASH": 0.5})
    tgt = pd.Series({"A": 0.4, "B": 0.1, "CASH": 0.5})
    last = pd.Series({"A": 50.0, "B": 25.0})
    orders = build_orders(cur, tgt, last, nav=10_000.0)
    a = orders.set_index("ticker").loc["A"]
    b = orders.set_index("ticker").loc["B"]
    assert a["side"] == "BUY" and a["shares"] == 30  # 0.15 * 10000 / 50
    assert b["side"] == "SELL" and b["shares"] == 60  # 0.15 * 10000 / 25
    assert "CASH" not in orders["ticker"].values


def test_build_orders_rejects_missing_price() -> None:
    cur = pd.Series({"A": 0.0, "CASH": 1.0})
    tgt = pd.Series({"A": 0.5, "CASH": 0.5})
    with pytest.raises(RebalanceError):
        build_orders(cur, tgt, pd.Series(dtype=float), nav=1000.0)
