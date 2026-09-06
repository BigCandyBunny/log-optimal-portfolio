"""S&P 500 constituent list and bulk price download (pure parts testable).

Author: Leif Naess
"""

from __future__ import annotations

import logging
import urllib.request
from io import StringIO

import pandas as pd

WIKI_URL = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
# Wikipedia returns 403 to the default urllib agent.
USER_AGENT = "logopt/0.1 (leif.naess@justresults.no)"
logger = logging.getLogger(__name__)


class SP500Error(RuntimeError):
    """Raised when constituents or prices cannot be obtained."""


def constituents() -> list[str]:
    """Current S&P 500 tickers from Wikipedia, in yfinance form (BRK.B -> BRK-B).

    Returns:
        Sorted ticker list.

    Raises:
        SP500Error: Table missing or implausibly small.

    Author: Leif Naess
    """
    req = urllib.request.Request(WIKI_URL, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            html = resp.read().decode("utf-8")
        tables = pd.read_html(StringIO(html))
    except (ValueError, OSError) as exc:
        raise SP500Error(f"cannot read {WIKI_URL}: {exc}") from exc
    table = next((t for t in tables if "Symbol" in t.columns), None)
    if table is None:
        raise SP500Error("no table with a Symbol column on the Wikipedia page")
    tickers = sorted({str(s).replace(".", "-") for s in table["Symbol"]})
    if len(tickers) < 400:
        raise SP500Error(
            f"only {len(tickers)} constituents parsed; page layout changed?"
        )
    return tickers


def to_long_frame(raw: pd.DataFrame) -> pd.DataFrame:
    """Flatten a yfinance multi-ticker download to the raw_prices long layout.

    Args:
        raw: yfinance.download(..., auto_adjust=True, group_by='column') output with
            a two-level column index (field, ticker).

    Returns:
        Long DataFrame with the raw_prices schema, rows with NaN close dropped.

    Raises:
        SP500Error: Missing Close/Volume fields or no rows.

    Author: Leif Naess
    """
    if not isinstance(raw.columns, pd.MultiIndex):
        raise SP500Error("expected a two-level (field, ticker) column index")
    fields = set(raw.columns.get_level_values(0))
    if "Close" not in fields or "Volume" not in fields:
        raise SP500Error(f"need Close and Volume fields, got {sorted(fields)}")
    close = pd.DataFrame(raw["Close"]).stack(future_stack=True)
    volume = pd.DataFrame(raw["Volume"]).stack(future_stack=True)
    out = pd.DataFrame({"close": close, "volume": volume}).reset_index()
    out.columns = pd.Index(["date", "ticker", "close", "volume"])
    out = pd.DataFrame(out.dropna(subset=["close"]))
    if out.empty:
        raise SP500Error("no price rows after dropping NaN closes")
    out["date"] = pd.to_datetime(out["date"]).dt.date
    out["dollar_volume"] = out["close"] * out["volume"]
    return pd.DataFrame(out[["ticker", "date", "close", "volume", "dollar_volume"]])


def download(tickers: list[str], start: str) -> pd.DataFrame:
    """Download adjusted daily bars for many tickers via yfinance.

    Args:
        tickers: Ticker list.
        start: First date (YYYY-MM-DD).

    Returns:
        Long frame from to_long_frame.

    Author: Leif Naess
    """
    import yfinance as yf  # imported here so tests do not need network

    raw = yf.download(
        tickers,
        start=start,
        auto_adjust=True,
        group_by="column",
        threads=True,
        progress=False,
    )
    if raw is None or raw.empty:
        raise SP500Error("yfinance returned no data")
    return to_long_frame(raw)
