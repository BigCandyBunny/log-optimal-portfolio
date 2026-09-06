-- 01: universe filter (research step 1) as of logopt.params.as_of (written by
-- scripts/run_sql.py --as-of; rows after that date are invisible to every
-- step so a historical cutoff gives a selection free of look-ahead):
-- >= 10 y history, > $50M average
-- dollar volume, >= 99 % of trading days present, and no ruin-like tail
-- (worst 20-trading-day log return > -0.5, i.e. never lost ~39 % in a month).
-- Gaps are ABSENT ROWS (the loader drops NaN closes), so completeness is
-- measured against the calendar of dates on which any ticker traded.
CREATE OR REPLACE TABLE logopt.universe AS
WITH calendar AS (
  SELECT DISTINCT date FROM logopt.raw_prices
  WHERE date <= (SELECT as_of FROM logopt.params)
),
daily AS (
  SELECT ticker, date, close, dollar_volume,
         LN(close / LAG(close, 20) OVER (PARTITION BY ticker ORDER BY date)) AS r20
  FROM logopt.raw_prices
  WHERE close IS NOT NULL
    AND date <= (SELECT as_of FROM logopt.params)
),
stats AS (
  SELECT ticker,
         MIN(date)                              AS first_date,
         MAX(date)                              AS last_date,
         COUNT(*)                               AS n_rows,
         AVG(dollar_volume)                     AS avg_dollar_volume,
         MIN(r20)                               AS worst_r20
  FROM daily
  GROUP BY ticker
),
coverage AS (
  SELECT s.ticker,
         s.n_rows / (SELECT COUNT(*) FROM calendar c
                     WHERE c.date BETWEEN s.first_date AND s.last_date) AS coverage
  FROM stats s
)
SELECT s.ticker, s.first_date, s.last_date, s.avg_dollar_volume, c.coverage, s.worst_r20
FROM stats s
JOIN coverage c USING (ticker)
WHERE s.first_date <= DATE_SUB((SELECT as_of FROM logopt.params), INTERVAL 10 YEAR)
  AND s.last_date >= DATE_SUB((SELECT as_of FROM logopt.params), INTERVAL 14 DAY)
  AND s.avg_dollar_volume > 5e7
  AND c.coverage >= 0.99
  AND s.worst_r20 > -0.5;
