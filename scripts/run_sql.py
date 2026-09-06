"""Run the BigQuery selection pipeline and print the ten tickers.

Usage:
    uv run --frozen python scripts/run_sql.py [--from 01] [--to 08]

Requires LOGOPT_BQ_PROJECT and application-default credentials
(`gcloud auth application-default login`, run in your own terminal).

Author: Leif Naess
"""

from __future__ import annotations

import argparse
import logging
import re
from datetime import date
from pathlib import Path

from logopt.bq import DATASET, BQError, fetch, project_id, run_scripts, sql_files

logger = logging.getLogger("run_sql")
ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    """Execute sql/NN_*.sql in order, then report selection and correlations.

    Author: Leif Naess
    """
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--from", dest="first", default="01")
    ap.add_argument("--to", dest="last", default="08")
    ap.add_argument(
        "--as-of",
        default=date.today().isoformat(),
        help="selection cutoff YYYY-MM-DD; rows after it are ignored (default today)",
    )
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    from google.cloud import bigquery

    client = bigquery.Client(project=project_id())
    if not (re.fullmatch(r"\d{2}", args.first) and re.fullmatch(r"\d{2}", args.last)):
        raise BQError("--from/--to must be two-digit prefixes, e.g. 01 08")
    files = [
        f for f in sql_files(ROOT / "sql") if args.first <= f.name[:2] <= args.last
    ]
    if not files:
        raise BQError(f"no scripts in range {args.first}..{args.last}")
    as_of = date.fromisoformat(args.as_of)
    client.query(
        f"CREATE OR REPLACE TABLE {DATASET}.params AS SELECT DATE '{as_of}' AS as_of"
    ).result()
    logger.info("selection as of %s", as_of)
    run_scripts(client, files)

    sel = fetch(
        client, f"SELECT * FROM {DATASET}.selected_tickers ORDER BY centroid_id"
    )
    if sel["ticker"].nunique() != 10:
        got = sel["ticker"].tolist()
        raise BQError(f"expected 10 tickers, got {len(got)}: {got}")
    corr = fetch(client, f"SELECT * FROM {DATASET}.selected_corr ORDER BY rho DESC")
    ew = fetch(
        client,
        f"SELECT MAX(cum_log_growth) AS cum_log_growth, MIN(drawdown) AS max_dd "
        f"FROM {DATASET}.backtest_ew",
    )

    md = [
        f"# Selected tickers as of {as_of}",
        "",
        sel.to_markdown(index=False, floatfmt=".4f"),
        "",
    ]
    md += [
        "## Highest pairwise correlations",
        "",
        corr.head(10).to_markdown(index=False),
        "",
    ]
    md += [
        "## Equal-weight CRP sanity backtest (SQL)",
        "",
        ew.to_markdown(index=False),
        "",
    ]
    doc = ROOT / "docs" / f"selected_tickers_{as_of}.md"
    doc.parent.mkdir(exist_ok=True)
    doc.write_text("\n".join(md))
    print("\n".join(md))
    print(f"\nwritten to {doc}")


if __name__ == "__main__":
    main()
