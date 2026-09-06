-- 07: sanity check: pairwise correlation of the selected ten on whole-month
-- returns. The rebalancing premium scales with variance * (1 - rho), so a
-- high max rho means two clusters collapsed onto the same driver.
CREATE OR REPLACE TABLE logopt.selected_corr AS
SELECT a.ticker AS t1, b.ticker AS t2, CORR(a.r, b.r) AS rho
FROM logopt.monthly_returns a
JOIN logopt.monthly_returns b USING (month)
WHERE a.ticker < b.ticker
  AND a.ticker IN (SELECT ticker FROM logopt.selected_tickers)
  AND b.ticker IN (SELECT ticker FROM logopt.selected_tickers)
GROUP BY t1, t2;
