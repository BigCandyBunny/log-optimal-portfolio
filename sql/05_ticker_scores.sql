-- 05: per-ticker growth statistics on whole-month log returns in the window.
-- growth = mu - sigma^2/2 is the log-growth rate of holding the single asset
-- (Cover / Kelly); it is the selection score, not the arithmetic mean.
CREATE OR REPLACE TABLE logopt.ticker_scores AS
WITH agg AS (
  SELECT ticker,
         COUNT(*)            AS n_months,
         AVG(r)              AS mu_m,
         VARIANCE(r)         AS var_m,
         MIN(r)              AS worst_month,
         -- skew proxy: (mean - median) / std, negative = fat left tail
         SAFE_DIVIDE(AVG(r) - APPROX_QUANTILES(r, 2)[OFFSET(1)], STDDEV(r)) AS skew_proxy
  FROM logopt.monthly_returns
  GROUP BY ticker
)
SELECT a.ticker,
       a.n_months,
       a.mu_m * 12                         AS mu_annual,
       SQRT(a.var_m * 12)                  AS sigma_annual,
       (a.mu_m - a.var_m / 2) * 12         AS growth_annual,
       a.worst_month,
       a.skew_proxy,
       u.avg_dollar_volume,
       u.worst_r20
FROM agg a
JOIN logopt.universe u USING (ticker)
WHERE a.n_months >= 100;
