# log-opt

Cover log-optimal (growth-optimal) portfolio: BigQuery ticker selection, Python
weights and order list, walk-forward backtest notebook. Theory notes in `log-opt-rsrch.md`.

## Pipeline

1. **Load S&P 500 prices to BigQuery** (once). Needs a GCP project and application-default
   credentials (`gcloud auth application-default login` in your own terminal).

       export LOGOPT_BQ_PROJECT=<project-id>
       uv run --frozen python scripts/load_sp500_prices.py --start 2012-01-01

   Writes `data/sp500_prices.parquet` and table `logopt.raw_prices`. Current constituents
   only (survivorship bias accepted for the screen). `--from-parquet` re-uploads the
   existing file without downloading.

2. **Select ten tickers in BigQuery**.

       uv run --frozen python scripts/run_sql.py [--as-of 2017-01-01]

   `--as-of` sets a selection cutoff; rows after it are invisible to every step, so a
   historical cutoff gives a look-ahead-free selection to test on later data. Runs
   `sql/01`..`08` in order: universe filter (10 y history, > $50M ADV, < 1 % gaps, no
   20-day loss worse than -39 %), monthly log returns, standardised pivot, BQML k-means into
   10 return drivers, per-ticker growth `mu - sigma^2/2`, one ticker per cluster by growth,
   pairwise correlation check, equal-weight sanity backtest. Result printed and written to
   `docs/selected_tickers_<as-of>.md`. The SQL files can also be pasted into the BigQuery console.

3. **Download the ten via IBKR** (external) to a parquet with columns `date, ticker, close`
   (long) or one column per ticker (wide). Column names are matched case-insensitively.

4. **Backtest**: set `PARQUET_PATH` in `notebooks/backtest.ipynb` and run it, or

       uv run --frozen jupyter nbconvert --to notebook --execute notebooks/backtest.ipynb

   Compares buy-and-hold, equal-weight, rolling log-optimal (half-Kelly, cap 0.3, 5 y
   window, monthly refit, 5 % drift threshold, 10 bp cost) and Cover's universal portfolio,
   with a sensitivity grid and a greedy-selection cross-check.

5. **Trade**: target weights and whole-share order list, no broker connection.

       uv run --frozen python trade.py --prices data/ibkr.parquet \
           --holdings holdings.csv --nav 1000000 --out orders.csv

   `holdings.csv` has `ticker,shares`; omit it for an all-cash start.

## Development

    uv sync
    uv run --frozen pytest
    uv run --frozen ruff check . && uv run --frozen ruff format --check .
    uv run --frozen pyright
    uv run --frozen python tests/fixtures/make_fixture.py data/synthetic.parquet
    uv run --frozen python scripts/build_notebook.py   # regenerates the notebook from source
