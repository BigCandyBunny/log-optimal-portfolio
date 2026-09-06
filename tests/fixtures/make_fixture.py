"""Write a synthetic 10-ticker daily-close parquet in the IBKR long layout.

Usage:
    uv run --frozen python tests/fixtures/make_fixture.py [data/synthetic.parquet]

Author: Leif Naess
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

TICKERS = ["AAA", "BBB", "CCC", "DDD", "EEE", "FFF", "GGG", "HHH", "III", "JJJ"]


def make(n_days: int = 3000, seed: int = 42) -> pd.DataFrame:
    """Correlated geometric random walks, long (date, ticker, close, volume).

    Author: Leif Naess
    """
    rng = np.random.default_rng(seed)
    n = len(TICKERS)
    mu = rng.uniform(0.0002, 0.0006, n)
    vol = rng.uniform(0.012, 0.025, n)
    market = rng.normal(0, 1, n_days)
    idio = rng.normal(0, 1, (n_days, n))
    z = 0.5 * market[:, None] + np.sqrt(1 - 0.25) * idio
    r = mu + vol * z
    close = 100 * np.exp(np.cumsum(r, axis=0))
    idx = pd.bdate_range("2014-01-01", periods=n_days)
    wide = pd.DataFrame(close, index=idx, columns=TICKERS)
    long = pd.DataFrame({"close": wide.stack()}).reset_index()
    long.columns = pd.Index(["date", "ticker", "close"])
    long["volume"] = rng.integers(1_000_000, 5_000_000, len(long))
    return long


if __name__ == "__main__":
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "data/synthetic.parquet")
    out.parent.mkdir(parents=True, exist_ok=True)
    df = make()
    df.to_parquet(out, index=False)
    print(f"wrote {out}: {len(df)} rows, {df['ticker'].nunique()} tickers")
