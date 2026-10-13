@~/.claude/house/python.md
@~/.claude/house/git.md
@~/.claude/house/sdd.md           sprint specs
@~/.claude/house/enforcement.md   the hooks behind .claude/guard.toml
@~/.claude/house/ci.md            the gate contract

# log-opt

Cover log-optimal portfolio pipeline. Research transcript: `log-opt-rsrch.md`.

- `sql/` — BigQuery selection of 10 S&P 500 tickers, run in order by `scripts/run_sql.py`.
  Needs `LOGOPT_BQ_PROJECT` and application-default credentials. Dataset `logopt`.
- `scripts/load_sp500_prices.py` — one-off bulk load of S&P 500 daily closes to `logopt.raw_prices`.
- `logopt/` — estimation, exact log-optimal optimizer (cvxpy), Cover universal portfolio,
  rebalancing, walk-forward backtest, greedy selection.
- `trade.py` — target weights and order list from an IBKR parquet + holdings CSV. No broker link.
- `notebooks/backtest.ipynb` — backtest on `data/*.parquet`; runs on the synthetic fixture too.

Fixed parameters (from the research): half-Kelly 0.5, cap 0.3 per asset, long-only, 5 y rolling
window, monthly refit, 5 % drift threshold, 10 bp round-trip cost.
