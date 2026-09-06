"""One-off: S&P 500 daily closes -> data/sp500_prices.parquet -> logopt.raw_prices.

Usage:
    uv run --frozen python scripts/load_sp500_prices.py [--start 2012-01-01] [--no-bq]

Author: Leif Naess
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd

from logopt.bq import DATASET, load_table, project_id, run_scripts
from logopt.sp500 import constituents, download

logger = logging.getLogger("load_sp500_prices")
ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    """Download, save to parquet, and optionally load to BigQuery.

    Author: Leif Naess
    """
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--start", default="2012-01-01")
    ap.add_argument("--out", default=str(ROOT / "data" / "sp500_prices.parquet"))
    ap.add_argument("--no-bq", action="store_true", help="only write the parquet")
    ap.add_argument(
        "--from-parquet",
        action="store_true",
        help="skip the download and load the existing --out file",
    )
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    out = Path(args.out)
    if args.from_parquet:
        df = pd.read_parquet(out)
        logger.info(
            "read %s: %d rows, %d tickers", out, len(df), df["ticker"].nunique()
        )
    else:
        tickers = constituents()
        logger.info("%d constituents", len(tickers))
        df = download(tickers, start=args.start)
        out.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(out, index=False)
        logger.info(
            "wrote %s: %d rows, %d tickers", out, len(df), df["ticker"].nunique()
        )

    if args.no_bq:
        return
    from google.cloud import bigquery

    client = bigquery.Client(project=project_id())
    run_scripts(client, [ROOT / "sql" / "00_raw_prices_schema.sql"])
    n = load_table(client, df, f"{DATASET}.raw_prices")
    logger.info("loaded %d rows into %s.raw_prices", n, DATASET)


if __name__ == "__main__":
    main()
