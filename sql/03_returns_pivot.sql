-- 03: one row per ticker, one column per month (whole months in the window),
-- standardised per ticker so k-means groups on co-movement, not on level.
-- Dynamic pivot because the column list is data-dependent. Months are keyed
-- as strings (m_2016_01) so PIVOT emits valid column names.
DECLARE month_cols STRING;
DECLARE n_tickers INT64;
DECLARE n_universe INT64;

SET month_cols = (
  SELECT STRING_AGG(FORMAT("'%s'", FORMAT_DATE('m_%Y_%m', month)), ", " ORDER BY month)
  FROM (SELECT DISTINCT month FROM logopt.monthly_returns)
);

IF month_cols IS NULL THEN
  RAISE USING MESSAGE = 'returns_pivot: monthly_returns is empty; run 02 first';
END IF;

EXECUTE IMMEDIATE FORMAT("""
CREATE OR REPLACE TABLE logopt.returns_pivot AS
WITH zs AS (
  SELECT ticker, FORMAT_DATE('m_%%Y_%%m', month) AS mkey,
         (r - AVG(r) OVER (PARTITION BY ticker))
           / NULLIF(STDDEV(r) OVER (PARTITION BY ticker), 0) AS zscore
  FROM logopt.monthly_returns
),
complete AS (
  SELECT ticker FROM zs GROUP BY ticker
  HAVING COUNT(*) = (SELECT COUNT(DISTINCT mkey) FROM zs)
)
SELECT * FROM (
  SELECT ticker, mkey, zscore FROM zs WHERE ticker IN (SELECT ticker FROM complete)
)
PIVOT (ANY_VALUE(zscore) FOR mkey IN (%s))
""", month_cols);

-- k-means with 10 clusters needs a comfortable number of complete tickers.
SET n_tickers = (SELECT COUNT(*) FROM logopt.returns_pivot);
SET n_universe = (SELECT COUNT(*) FROM logopt.universe);
IF n_tickers < 50 THEN
  RAISE USING MESSAGE = FORMAT(
    'returns_pivot: only %d of %d universe tickers have every month; check 01/02',
    n_tickers, n_universe);
END IF;
SELECT FORMAT('returns_pivot: %d of %d universe tickers complete', n_tickers, n_universe)
  AS info;
