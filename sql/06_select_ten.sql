-- 06: assign each ticker to its return-driver cluster and pick, per cluster,
-- the name with the highest single-asset log growth (liquidity as tie-break).
-- Result: exactly one ticker per cluster = 10 distinct variance sources.
-- Also keeps a 2-per-cluster shortlist (20 names) for a manual greedy
-- forward-selection cross-check with logopt.selection.greedy_forward_select.
CREATE OR REPLACE TABLE logopt.cluster_assignments AS
SELECT CENTROID_ID AS centroid_id, ticker
FROM ML.PREDICT(MODEL logopt.driver_clusters, TABLE logopt.returns_pivot);

IF (SELECT COUNT(DISTINCT centroid_id) FROM logopt.cluster_assignments) <> 10 THEN
  RAISE USING MESSAGE = 'select_ten: k-means did not populate 10 clusters; retrain 04';
END IF;

CREATE OR REPLACE TABLE logopt.shortlist AS
SELECT c.centroid_id, s.*,
       ROW_NUMBER() OVER (PARTITION BY c.centroid_id
                          ORDER BY s.growth_annual DESC, s.avg_dollar_volume DESC) AS rank_in_cluster
FROM logopt.cluster_assignments c
JOIN logopt.ticker_scores s USING (ticker)
QUALIFY rank_in_cluster <= 2;

CREATE OR REPLACE TABLE logopt.selected_tickers AS
SELECT centroid_id, ticker, mu_annual, sigma_annual, growth_annual,
       worst_month, skew_proxy, avg_dollar_volume
FROM logopt.shortlist
WHERE rank_in_cluster = 1
ORDER BY centroid_id;

IF (SELECT COUNT(*) FROM logopt.selected_tickers) <> 10 THEN
  RAISE USING MESSAGE = 'select_ten: expected 10 selected tickers';
END IF;
