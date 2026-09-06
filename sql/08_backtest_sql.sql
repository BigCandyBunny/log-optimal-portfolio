-- 08: optional in-BigQuery backtest of an equal-weight constant-rebalanced
-- portfolio of the ten (daily rebalance, no costs). A quick sanity figure;
-- the real walk-forward backtest with log-optimal weights is in Python.
IF (SELECT COUNT(*) FROM logopt.selected_tickers) <> 10 THEN
  RAISE USING MESSAGE = 'backtest_ew: selected_tickers must hold exactly 10 rows';
END IF;

CREATE OR REPLACE TABLE logopt.backtest_ew AS
WITH w AS (
  SELECT ticker, 0.1 AS w FROM logopt.selected_tickers
),
p AS (
  SELECT r.date, SUM(w.w * (EXP(r.r) - 1)) AS port_ret
  FROM logopt.log_returns r
  JOIN w USING (ticker)
  GROUP BY r.date
  HAVING COUNT(*) = 10
),
g AS (
  SELECT date, port_ret,
         SUM(LN(1 + port_ret)) OVER (ORDER BY date) AS cum_log_growth
  FROM p
)
SELECT date, port_ret, cum_log_growth,
       EXP(cum_log_growth) / MAX(EXP(cum_log_growth)) OVER (ORDER BY date) - 1 AS drawdown
FROM g;
