"""BigQuery helpers: ordered SQL scripts, execution, table load.

Author: Leif Naess
"""

from __future__ import annotations

import logging
import os
import re
from pathlib import Path
from typing import Any

import pandas as pd

logger = logging.getLogger(__name__)
ENV_PROJECT = "LOGOPT_BQ_PROJECT"
DATASET = "logopt"
_ORDER = re.compile(r"^(\d{2})_.*\.sql$")


class BQError(RuntimeError):
    """Raised on configuration or execution failures."""


def project_id() -> str:
    """GCP project id from the environment.

    Raises:
        BQError: Variable unset.

    Author: Leif Naess
    """
    pid = os.environ.get(ENV_PROJECT, "").strip()
    if not pid:
        raise BQError(f"set {ENV_PROJECT} to the GCP project id")
    return pid


def sql_files(sql_dir: Path, skip: tuple[str, ...] = ()) -> list[Path]:
    """SQL scripts in numeric prefix order, excluding given prefixes.

    Args:
        sql_dir: Directory of NN_name.sql files.
        skip: Two-digit prefixes to skip (e.g. ("00", "08")).

    Returns:
        Ordered paths.

    Raises:
        BQError: No scripts found.

    Author: Leif Naess
    """
    found = []
    for p in sql_dir.iterdir():
        m = _ORDER.match(p.name)
        if m and m.group(1) not in skip:
            found.append((int(m.group(1)), p))
    if not found:
        raise BQError(f"no NN_*.sql scripts in {sql_dir}")
    return [p for _, p in sorted(found)]


def run_scripts(client: Any, files: list[Path]) -> None:
    """Execute each script as one multi-statement job, in order.

    Args:
        client: google.cloud.bigquery.Client.
        files: Ordered script paths.

    Raises:
        BQError: A job fails; execution stops at the first failure.

    Author: Leif Naess
    """
    for f in files:
        logger.info("running %s", f.name)
        try:
            client.query(f.read_text()).result()
        except Exception as exc:  # google.api_core exceptions vary by cause
            raise BQError(f"{f.name} failed: {exc}") from exc


def fetch(client: Any, sql: str) -> pd.DataFrame:
    """Run a query and return a non-empty DataFrame.

    Raises:
        BQError: Zero rows, which is never a valid selection result.

    Author: Leif Naess
    """
    df = client.query(sql).result().to_dataframe()
    if df.empty:
        raise BQError(f"query returned no rows: {sql[:80]}")
    return df


def load_table(client: Any, df: pd.DataFrame, table: str) -> int:
    """Replace a table with a DataFrame.

    Args:
        client: BigQuery client.
        df: Rows to load.
        table: dataset.table name.

    Returns:
        Row count after load.

    Author: Leif Naess
    """
    from google.cloud import bigquery

    if df.empty:
        raise BQError(f"refusing to load an empty frame into {table}")
    # WRITE_TRUNCATE ignores the existing schema unless given explicitly, and
    # dtype inference would turn a DATE partition column into TIMESTAMP.
    schema = client.get_table(table).schema
    cfg = bigquery.LoadJobConfig(write_disposition="WRITE_TRUNCATE", schema=schema)
    client.load_table_from_dataframe(df, table, job_config=cfg).result()
    n = client.get_table(table).num_rows
    if n != len(df):
        raise BQError(f"{table} has {n} rows, expected {len(df)}")
    return int(n)
