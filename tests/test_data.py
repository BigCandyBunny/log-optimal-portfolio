"""Tests for logopt.data (parquet loading).

Author: Leif Naess
"""

from pathlib import Path

import pandas as pd
import pytest

from logopt.data import DataError, load_prices, to_wide


def test_to_wide_from_long_case_insensitive() -> None:
    df = pd.DataFrame(
        {
            "Date": ["2024-01-02", "2024-01-02", "2024-01-03", "2024-01-03"],
            "Symbol": ["A", "B", "A", "B"],
            "Close": [1.0, 2.0, 1.1, 2.2],
        }
    )
    wide = to_wide(df)
    assert list(wide.columns) == ["A", "B"]
    assert wide.loc[pd.Timestamp("2024-01-03"), "B"] == 2.2


def test_to_wide_accepts_already_wide() -> None:
    idx = pd.bdate_range("2024-01-01", periods=3)
    df = pd.DataFrame({"A": [1.0, 2.0, 3.0]}, index=idx)
    assert to_wide(df).equals(df)


def test_to_wide_rejects_missing_close() -> None:
    df = pd.DataFrame({"date": ["2024-01-02"], "ticker": ["A"], "open": [1.0]})
    with pytest.raises(DataError):
        to_wide(df)


def test_load_prices_rejects_gaps(tmp_path: Path) -> None:
    idx = pd.bdate_range("2024-01-01", periods=200)
    df = pd.DataFrame({"A": 1.0, "B": 1.0}, index=idx)
    df.iloc[10:20, 1] = float("nan")  # 5 % gaps in B
    path = tmp_path / "p.parquet"
    df.to_parquet(path)
    with pytest.raises(DataError):
        load_prices(path)


def test_load_prices_roundtrip(tmp_path: Path) -> None:
    idx = pd.bdate_range("2024-01-01", periods=50)
    df = pd.DataFrame({"A": range(1, 51), "B": range(2, 52)}, index=idx, dtype=float)
    path = tmp_path / "p.parquet"
    df.to_parquet(path)
    out = load_prices(path)
    assert out.shape == (50, 2)


def test_load_prices_rejects_empty(tmp_path: Path) -> None:
    path = tmp_path / "e.parquet"
    pd.DataFrame({"A": pd.Series(dtype=float)}).to_parquet(path)
    with pytest.raises(DataError):
        load_prices(path)
