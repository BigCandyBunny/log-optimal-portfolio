-- 04: BigQuery ML k-means on the standardised monthly return vectors.
-- k = 10 return drivers (research step 2). Features are already z-scored
-- per ticker, so standardize_features is off.
CREATE OR REPLACE MODEL logopt.driver_clusters
OPTIONS (
  model_type = 'KMEANS',
  num_clusters = 10,
  kmeans_init_method = 'KMEANS++',
  standardize_features = FALSE,
  distance_type = 'EUCLIDEAN'
) AS
SELECT * EXCEPT (ticker) FROM logopt.returns_pivot;
