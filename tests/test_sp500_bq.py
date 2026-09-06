"""Tests for the pure parts of logopt.sp500 and logopt.bq.

Author: Leif Naess
"""

from pathlib import Path

import pandas as pd
import pytest

from logopt.bq import BQError, sql_files
from logopt.sp500 import SP500Error, to_long_frame


def test_to_long_frame_flattens_yfinance_layout() -> None:
    idx = pd.to_datetime(["2024-01-02", "2024-01-03"])
    cols = pd.MultiIndex.from_product([["Close", "Volume"], ["AAA", "BBB"]])
    raw = pd.DataFrame(
        [[10.0, 20.0, 100, 200], [11.0, float("nan"), 110, 210]],
        index=idx,
        columns=cols,
    )
    out = to_long_frame(raw)
    assert list(out.columns) == ["ticker", "date", "close", "volume", "dollar_volume"]
    assert len(out) == 3  # NaN close dropped
    row = out[(out["ticker"] == "AAA") & (out["close"] == 11.0)].iloc[0]
    assert row["dollar_volume"] == pytest.approx(11.0 * 110)


def test_to_long_frame_rejects_flat_columns() -> None:
    with pytest.raises(SP500Error):
        to_long_frame(pd.DataFrame({"Close": [1.0]}))


def test_sql_files_ordered_and_skippable(tmp_path: Path) -> None:
    for name in ["02_b.sql", "00_a.sql", "10_c.sql", "notes.txt"]:
        (tmp_path / name).write_text("SELECT 1")
    files = sql_files(tmp_path, skip=("00",))
    assert [f.name for f in files] == ["02_b.sql", "10_c.sql"]


def test_sql_files_rejects_empty_dir(tmp_path: Path) -> None:
    with pytest.raises(BQError):
        sql_files(tmp_path)


def test_repo_sql_dir_has_nine_scripts() -> None:
    files = sql_files(Path(__file__).resolve().parents[1] / "sql")
    assert [f.name[:2] for f in files] == [f"{i:02d}" for i in range(9)]
