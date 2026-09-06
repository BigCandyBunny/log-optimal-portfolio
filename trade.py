"""Target weights and order list for the log-optimal portfolio.

Usage:
    uv run --frozen python trade.py --prices data/ibkr.parquet \
        --holdings holdings.csv --nav 1000000 [--threshold 0.05] [--out orders.csv]

holdings.csv has columns ticker,shares (cash is implied by nav - positions).
No broker connection: the order list is for review, then manual or external submission.

Author: Leif Naess
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from logopt.data import DataError, load_prices
from logopt.rebalance import (
    RebalanceError,
    build_orders,
    current_weights,
    needs_rebalance,
    target_weights,
)


def read_holdings(path: Path | None, tickers: list[str]) -> pd.Series:
    """Holdings CSV to a share-count Series; absent file means all cash.

    Author: Leif Naess
    """
    if path is None:
        return pd.Series(0.0, index=tickers)
    df = pd.read_csv(path)
    cols = {c.lower(): c for c in df.columns}
    if "ticker" not in cols or "shares" not in cols:
        raise RebalanceError(
            f"holdings needs ticker,shares columns, got {list(df.columns)}"
        )
    return pd.Series(df.set_index(cols["ticker"])[cols["shares"]], dtype=float)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point.

    Author: Leif Naess
    """
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--prices", required=True, type=Path)
    ap.add_argument("--holdings", type=Path, default=None)
    ap.add_argument("--nav", required=True, type=float)
    ap.add_argument("--threshold", type=float, default=0.05)
    ap.add_argument("--fraction", type=float, default=0.5)
    ap.add_argument("--w-max", type=float, default=0.3)
    ap.add_argument("--window-years", type=int, default=5)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)

    try:
        prices = load_prices(args.prices)
        target = target_weights(prices, args.window_years, args.fraction, args.w_max)
        last = prices.iloc[-1]
        holdings = read_holdings(args.holdings, list(prices.columns))
        current = current_weights(holdings, last, args.nav)
        orders = build_orders(current, target, last, args.nav)
    except (DataError, RebalanceError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    as_of = str(prices.index[-1])[:10]
    print(f"as of {as_of}  nav {args.nav:,.0f}")
    print(pd.DataFrame({"current": current, "target": target}).round(4).to_string())
    if not needs_rebalance(current, target, args.threshold):
        print(f"\nmax drift within {args.threshold:.0%}: no rebalance")
        return 0
    print(f"\norders ({len(orders)}), notional {orders['notional'].sum():,.0f}:")
    print(orders.to_string(index=False))
    if args.out:
        orders.to_csv(args.out, index=False)
        print(f"written to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
