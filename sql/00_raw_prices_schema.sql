-- 00: raw price table. Loaded by scripts/load_sp500_prices.py.
-- Survivorship note: the loader uses CURRENT S&P 500 constituents, so names that
-- left the index (bankruptcies, acquisitions) are absent. Selection is therefore
-- biased toward survivors; accepted for an initial screen.
CREATE SCHEMA IF NOT EXISTS logopt;

CREATE TABLE IF NOT EXISTS logopt.raw_prices (
  ticker        STRING  NOT NULL,
  date          DATE    NOT NULL,
  close         FLOAT64,          -- split/dividend adjusted close
  volume        FLOAT64,
  dollar_volume FLOAT64           -- close * volume
)
PARTITION BY date
CLUSTER BY ticker;
