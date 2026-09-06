"""End-to-end test of trade.py on a synthetic parquet.

Author: Leif Naess
"""

from pathlib import Path

import pandas as pd

import trade
from tests.conftest import make_prices


def test_trade_cli_emits_orders(tmp_path: Path, capsys) -> None:  # type: ignore[no-untyped-def]
    prices = make_prices(n_days=1400, n_assets=3)
    pq = tmp_path / "p.parquet"
    prices.to_parquet(pq)
    hold = tmp_path / "h.csv"
    pd.DataFrame({"ticker": ["A"], "shares": [100]}).to_csv(hold, index=False)
    out = tmp_path / "orders.csv"
    rc = trade.main(
        [
            "--prices",
            str(pq),
            "--holdings",
            str(hold),
            "--nav",
            "1000000",
            "--window-years",
            "5",
            "--w-max",
            "0.6",
            "--out",
            str(out),
        ]
    )
    assert rc == 0
    orders = pd.read_csv(out)
    assert set(orders["side"]) <= {"BUY", "SELL"}
    assert (orders["shares"] > 0).all()
    assert "CASH" not in orders["ticker"].values


def test_trade_cli_reports_bad_file(tmp_path: Path, capsys) -> None:  # type: ignore[no-untyped-def]
    rc = trade.main(["--prices", str(tmp_path / "missing.parquet"), "--nav", "1"])
    assert rc == 1
    assert "error" in capsys.readouterr().err
