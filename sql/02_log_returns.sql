-- 02: daily and monthly log returns for the universe.
CREATE OR REPLACE TABLE logopt.log_returns AS
SELECT ticker, date,
       LN(close / LAG(close) OVER (PARTITION BY ticker ORDER BY date)) AS r
FROM logopt.raw_prices
WHERE ticker IN (SELECT ticker FROM logopt.universe)
  AND close IS NOT NULL
  AND date <= (SELECT as_of FROM logopt.params)
QUALIFY r IS NOT NULL;

-- Monthly log return = sum of daily log returns within the month, restricted
-- to whole calendar months: the first full month after the 10-year mark up to
-- (excluding) the current month. 03, 05 and 07 all work on this table.
CREATE OR REPLACE TABLE logopt.monthly_returns AS
SELECT ticker, DATE_TRUNC(date, MONTH) AS month, SUM(r) AS r, COUNT(*) AS n_days
FROM logopt.log_returns
WHERE date >= DATE_ADD(DATE_TRUNC(DATE_SUB((SELECT as_of FROM logopt.params), INTERVAL 10 YEAR), MONTH),
                       INTERVAL 1 MONTH)
  AND date < DATE_TRUNC((SELECT as_of FROM logopt.params), MONTH)
GROUP BY ticker, month;
