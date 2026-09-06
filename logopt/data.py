"""Price panel loading and validation for IBKR parquet exports.

Author: Leif Naess
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

MAX_GAP_SHARE = 0.01
_DATE_NAMES = {"date", "datetime", "time", "timestamp"}
_TICKER_NAMES = {"ticker", "symbol", "sym", "conid", "localsymbol"}
_CLOSE_NAMES = {"close", "adj_close", "adjclose", "adjusted_close", "price"}


class DataError(ValueError):
    """Raised when the price file is missing, empty, malformed, or gappy."""


def _find(cols: list[str], names: set[str]) -> str | None:
    lower = {c.lower(): c for c in cols}
    for n in names:
        if n in lower:
            return lower[n]
    return None


def to_wide(df: pd.DataFrame) -> pd.DataFrame:
    """Normalise a long (date, ticker, close) or wide frame to wide closes.

    Column matching is case-insensitive; accepted names are listed in the
    module constants. An already-wide frame (DatetimeIndex, numeric columns)
    is returned unchanged.

    Args:
        df: Long or wide price frame.

    Returns:
        Wide DataFrame, DatetimeIndex sorted ascending, one column per ticker.

    Raises:
        DataError: No close column, or no ticker/date column in long form.

    Author: Leif Naess
    """
    cols = list(df.columns)
    date_col = _find(cols, _DATE_NAMES)
    ticker_col = _find(cols, _TICKER_NAMES)
    close_col = _find(cols, _CLOSE_NAMES)
    if isinstance(df.index, pd.DatetimeIndex) and ticker_col is None:
        return df.sort_index()
    if close_col is None:
        raise DataError(f"no close column among {cols}")
    if ticker_col is None or date_col is None:
        raise DataError(f"long form needs date and ticker columns, got {cols}")
    out = df.pivot_table(index=date_col, columns=ticker_col, values=close_col)
    out.index = pd.to_datetime(out.index)
    out.index.name = "date"
    out.columns.name = None
    return out.sort_index().astype(float)


def validate(prices: pd.DataFrame, max_gap_share: float = MAX_GAP_SHARE) -> None:
    """Fail loudly on empty panels or excessive gaps.

    Args:
        prices: Wide close panel.
        max_gap_share: Maximum allowed NaN share per column.

    Raises:
        DataError: Empty frame, non-positive prices, or a column over the gap limit.

    Author: Leif Naess
    """
    if prices.empty or prices.shape[1] == 0:
        raise DataError("price panel is empty")
    gap_arr = prices.isna().to_numpy().mean(axis=0)
    gaps = {str(c): float(g) for c, g in zip(prices.columns, gap_arr, strict=True)}
    bad = {c: g for c, g in gaps.items() if g > max_gap_share}
    if bad:
        raise DataError(f"gap share over {max_gap_share:.0%}: {bad}")
    if (prices.dropna() <= 0).any().any():
        raise DataError("non-positive prices present")


def load_prices(path: str | Path, max_gap_share: float = MAX_GAP_SHARE) -> pd.DataFrame:
    """Load a parquet of daily closes into a validated wide panel.

    Remaining small gaps are forward-filled.

    Args:
        path: Parquet file.
        max_gap_share: Maximum allowed NaN share per column.

    Returns:
        Wide DataFrame of closes.

    Raises:
        DataError: File missing or content invalid.

    Author: Leif Naess
    """
    p = Path(path)
    if not p.exists():
        raise DataError(f"{p} does not exist")
    wide = to_wide(pd.read_parquet(p))
    validate(wide, max_gap_share)
    return wide.ffill().dropna()
