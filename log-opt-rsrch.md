Nothing turns up for a "Thomas Clover," so I'll assume you mean Thomas M. Cover, the Stanford information theorist whose work on log-optimal (growth-optimal) portfolios is exactly about maximizing the expected log of returns. If you meant someone else, tell me.

**The core result.** If you reinvest repeatedly, wealth compounds multiplicatively, so long-run growth rate equals E[log(return per period)], not E[return]. Cover (building on Kelly and Breiman) showed the portfolio that maximizes expected log return grows faster than any other strategy almost surely, and the time to overtake any competitor is finite with probability one.

**Key implications:**

- **Arithmetic mean is the wrong target.** A bet with positive expected return but high variance can still have negative expected log return, meaning near-certain ruin under repeated reinvestment. Volatility is a direct drag on growth (roughly μ − σ²/2 for lognormal returns).
- **Optimal leverage is bounded.** Over-betting beyond the log-optimal fraction reduces growth even when each bet has positive edge; twice the Kelly fraction gives zero growth.
- **Rebalancing generates return.** Cover's "volatility pumping": a constantly rebalanced portfolio of volatile, uncorrelated assets can outgrow every one of its components.
- **Universal portfolios (1991).** Cover showed you can achieve the growth rate of the best constant-rebalanced portfolio in hindsight, without knowing the return distribution in advance, with the gap shrinking to zero per period. This links portfolio theory directly to data compression and universal coding.
- **Caveats.** Log-optimality assumes long horizons and reinvestment; it ignores risk preferences (many investors rationally use fractional Kelly), estimation error in inputs, and transaction costs, which erode the rebalancing gains.

If this is for a process-simulation or decision-analysis angle rather than pure finance, the same logic applies anywhere outcomes compound multiplicatively.

Practical consequences, grouped by the three activities:

**Portfolio building**

- Optimize geometric (log) growth, not arithmetic return. The approximate objective is μ − σ²/2, so variance is a cost you pay in growth, not just a "risk preference" item.
- Sizing follows from edge and variance: the Kelly fraction f ≈ (μ − r)/σ². Most practitioners run half-Kelly or less, giving up a little growth for a large reduction in drawdowns.
- Diversification is a growth engine, not just a safety measure. Uncorrelated volatile assets, held at constant weights, produce a rebalancing premium above their individual growth rates.
- Avoid ruin at all costs. Any allocation with a nonzero probability of total loss has expected log return of minus infinity — that's why log-optimal portfolios never fully concentrate.

**Asset selection**

- Judge assets by their contribution to portfolio log growth, not standalone expected return. A low-return, low-correlation asset can raise the portfolio's growth rate.
- Prefer assets whose return distribution has manageable left tails; skew and kurtosis hurt log growth more than the mean-variance approximation suggests.
- Because the framework is horizon-sensitive, the relevant statistics are per-rebalancing-period, and estimation error in μ dominates — small edges are not worth betting heavily on.

**Active management**

- Rebalance systematically back to target weights; this is where the volatility-pumping gain comes from. Let costs and the size of the drift set the frequency.
- Cover's universal portfolio says you don't need a forecast: track the best constant-rebalanced portfolio in hindsight adaptively, and you asymptotically match it. In practice this argues for adaptive, rules-based weight updates over discretionary calls.
- Leverage discipline: if realized volatility rises, the log-optimal exposure falls. Volatility targeting is essentially Kelly applied dynamically.
- Measure performance by realized compound growth and drawdown, not average period return.

The main limits: inputs are estimated with error, growth-optimality only wins over long horizons, and transaction costs and taxes can eat much of the rebalancing benefit. Half-Kelly plus disciplined rebalancing is the typical compromise.

Here's the skeleton, pseudocode-level, in three parts: estimate, size (Kelly), and manage (rebalance + universal-portfolio adaptation).

# ---------- 1. Estimation ----------

function estimate(returns_window):

mu    = mean(log(1 + returns_window))       # per-period log returns

Sigma = cov(log(1 + returns_window))

Sigma = shrink(Sigma, target=diag(Sigma))   # Ledoit-Wolf style, tames estimation error

return mu, Sigma

# ---------- 2. Log-optimal (Kelly) weights ----------

function kelly_weights(mu, Sigma, r_f, fraction=0.5, w_max, lev_max):

# continuous-time approximation: f* = Sigma^-1 (mu - r_f)

f = solve(Sigma, mu - r_f)

f = fraction * f                            # fractional Kelly

f = clip(f, 0, w_max)                       # no shorts, cap per asset

if sum(f) > lev_max: f = f * lev_max / sum(f)

return f

# Exact version (no normal assumption): maximize E[log(1 + w·R)]

function log_optimal_exact(sample_returns):

return argmax_w  mean( log(1 + w · R) for R in sample_returns )

subject to sum(w) = 1, w >= 0

# concave problem; solve with any convex optimizer

# ---------- 3. Universal portfolio (Cover 1991) ----------

function universal_update(history):

# weight each constant-rebalanced portfolio (CRP) by its past wealth

candidates = grid_of_simplex_points(n_assets)

wealth_b   = [ product(1 + b · R_t for R_t in history) for b in candidates ]

w_next     = sum(b * wealth_b[b]) / sum(wealth_b)

return w_next

# ---------- 4. Management loop ----------

for each period t:

mu, Sigma = estimate(returns[t-L : t])

w_target  = kelly_weights(mu, Sigma, r_f)          # or universal_update(returns[:t])

w_target  = w_target * (sigma_target / realized_vol(w_target, Sigma))  # vol targeting

drift     = abs(w_current - w_target)

if max(drift) > threshold:                          # cost-aware rebalancing

trades = w_target - w_current

execute(trades)

w_current = w_target

log_growth += log(1 + w_current · returns[t])

track(realized_growth = log_growth / t, drawdown, turnover)

A few design notes:

- fraction=0.5 is the half-Kelly compromise; raise it only if you trust mu.
- The exact log_optimal_exact is preferable when returns are fat-tailed; the closed-form Kelly step is a fast first approximation.
- universal_update needs no mu estimate at all; for many assets, replace the grid with Monte Carlo sampling of the simplex.
- The rebalancing threshold is where transaction costs enter; tune it so the volatility-pumping gain exceeds cost.

I can turn this into runnable Python (numpy + cvxpy) with a backtest harness if you want to try it on real data.

The honest answer: not by ranking assets on expected return. The log-growth framework rewards the *combination*, so selection is a portfolio-level search, done in stages to tame estimation error.

**1. Filter the universe on things you can actually estimate**

- Liquidity and cost: rebalancing gains die if spreads and impact eat them.
- Long, clean return history at your rebalancing frequency.
- Exclude assets with plausible ruin paths (single-name defaults, illiquid structures) — log utility punishes total loss infinitely.

**2. Reduce to distinct return drivers**

- Cluster the survivors by correlation (hierarchical clustering on the correlation matrix, or PCA). You want ten *sources of variance*, not ten tickers: e.g. global equity, small/value tilt, duration, inflation-linked, credit, commodities, gold, managed futures, FX carry, real estate.
- Pick one or two representatives per cluster. Low pairwise correlation is worth more than higher individual mean; the rebalancing premium scales roughly with variance × (1 − correlation).

**3. Select the subset by portfolio growth, not asset return**

- For each candidate subset, solve the log-optimal weights on a training window and score by *out-of-sample* realized growth and drawdown on a later window. Greedy forward selection works: start with the best pair, add the asset that most increases cross-validated log growth, stop at ten or when the gain flattens.
- Penalize concentration and turnover in the score, or the optimizer will chase noise.

**4. Stress the choice**

- Bootstrap the returns and re-run selection; keep assets that survive most resamples. An asset selected only in some samples is a noise artifact.
- Check that weights don't flip wildly with small changes in the estimation window.

**5. Then manage as before**

- Half-Kelly sizing, volatility targeting, threshold rebalancing, periodic (say annual) re-check of the cluster structure rather than the ten names.

The practical upshot: the ten will usually look like a diversified multi-asset mix with deliberately volatile, uncorrelated components rather than a "top ten stocks" list. Empirically, the selection step contributes less than getting the sizing and the rebalancing discipline right.

BigQuery handles the data-heavy stages (filtering, log returns, correlations, clustering, backtesting) well; the convex optimization step is best done in Python via BigQuery DataFrames or a Colab notebook that reads and writes tables. Here's the skeleton.

- - 1. Universe filter

CREATE OR REPLACE TABLE ws.universe AS

SELECT ticker

FROM raw.prices

GROUP BY ticker

HAVING MIN(date) <= DATE_SUB(CURRENT_DATE(), INTERVAL 10 YEAR)

AND AVG(dollar_volume) > 5e7

AND COUNTIF(price IS NULL) / COUNT(*) < 0.01;

- - 2. Periodic log returns

CREATE OR REPLACE TABLE ws.log_returns AS

SELECT ticker, date,

LN(price / LAG(price) OVER (PARTITION BY ticker ORDER BY date)) AS r

FROM raw.prices

WHERE ticker IN (SELECT ticker FROM ws.universe);

- - 3. Pairwise correlation matrix (long form)

CREATE OR REPLACE TABLE ws.corr AS

SELECT a.ticker AS t1, b.ticker AS t2, CORR(a.r, b.r) AS rho

FROM ws.log_returns a JOIN ws.log_returns b USING (date)

WHERE a.ticker < b.ticker

GROUP BY t1, t2;

- - 4. Cluster into return drivers (BigQuery ML k-means on a
- - pivoted return matrix, or PCA loadings)

CREATE OR REPLACE MODEL ws.driver_clusters

OPTIONS(model_type='KMEANS', num_clusters=10) AS

SELECT * FROM ws.returns_pivot;      -- one row per ticker, columns = dates

- - 5. Pick representative per cluster (highest liquidity)

CREATE OR REPLACE TABLE ws.candidates AS

SELECT centroid_id, ticker

FROM ML.PREDICT(MODEL ws.driver_clusters, TABLE ws.returns_pivot)

QUALIFY ROW_NUMBER() OVER (PARTITION BY centroid_id

ORDER BY avg_dollar_volume DESC) <= 2;

# 6. Optimization + selection (BigQuery DataFrames / Colab)

import bigframes.pandas as bpd, numpy as np, cvxpy as cp

R = bpd.read_gbq("ws.log_returns").to_pandas().pivot(index="date", columns="ticker", values="r")

def log_opt(R):                             # exact log-optimal weights

w = cp.Variable(R.shape[1])

prob = cp.Problem(cp.Maximize(cp.sum(cp.log(1 + R.values @ w)) / len(R)),

[cp.sum(w) == 1, w >= 0, w <= 0.3])

prob.solve(); return w.value

# greedy forward selection with walk-forward CV

chosen = []

for _ in range(10):

best = max(remaining, key=lambda a: oos_growth(log_opt, R[chosen + [a]]))

chosen.append(best)

weights = 0.5 * log_opt(R[chosen])          # half-Kelly

bpd.DataFrame({"ticker": chosen, "w": weights}).to_gbq("ws.target_weights")

- - 7. Backtest with threshold rebalancing (SQL, vectorized by date)

CREATE OR REPLACE TABLE ws.backtest AS

WITH p AS (

SELECT r.date, SUM(w.w * (EXP(r.r) - 1)) AS port_ret

FROM ws.log_returns r JOIN ws.target_weights w USING (ticker)

GROUP BY r.date)

SELECT date,

SUM(LN(1 + port_ret)) OVER (ORDER BY date) AS cum_log_growth,

EXP(SUM(LN(1+port_ret)) OVER (ORDER BY date))

/ MAX(EXP(SUM(LN(1+port_ret)) OVER (ORDER BY date))) OVER (ORDER BY date) - 1

AS drawdown

FROM p;

- - 8. Schedule: BigQuery scheduled queries for steps 2–3 and 7;
- - Cloud Run / Colab Enterprise job for step 6 on a monthly trigger.

Notes:

- Steps 1–5 and 7 are pure BigQuery; a Python UDF or Remote Function can wrap step 6 if you want everything inside BigQuery, but a notebook is simpler.
- For drift-triggered rebalancing, add a table of current holdings and compare to ws.target_weights in the scheduled query.
- Use a rolling window in step 6 (e.g. R.last('5Y')) and re-run the cluster model annually, the weights monthly.

The strategy itself is scale-free — log growth doesn't care whether you invest 100 k or 100 M. What does scale is the cost base, and that sets a practical floor.

**Fixed costs that need covering**

- Market data with clean history: roughly free (ETF-level daily) to tens of thousands per year (institutional-grade).
- BigQuery: negligible at this data volume, low hundreds of NOK a month.
- Your time for monitoring and re-estimation.
- If any of this is outsourced or you use a broker with platform fees, add those.

**Variable costs that scale with rebalancing**

- Spreads and commissions on each rebalance. With ten liquid ETFs and monthly threshold rebalancing, turnover of 20–50 % per year at 5–10 bp round-trip is 1–5 bp of drag — trivial.
- Tax on realized gains from rebalancing, which in Norway can matter more than trading costs unless the assets sit in a wrapper (ASK, IPS, or a company structure). This is often the largest leak.

**Rough thresholds**

- Below ~500 k NOK: the rebalancing premium (typically 0.3–1 % per year for a diversified mix) is small in kroner terms; fixed costs and minimum trade sizes dominate. A simple static allocation captures most of the value.
- ~1–10 M NOK: the strategy works as designed with ETFs and a low-cost broker; cost drag is well below the expected gain.
- Above ~50–100 M NOK: market impact becomes a consideration in less liquid components (commodities, small-cap, some managed-futures vehicles), and execution algorithms or slower rebalancing help.

**Two other size-related points**

- Kelly sizing assumes you can adjust exposure finely; small portfolios with lumpy instruments can't hit target weights closely, which erodes the theoretical benefit.
- Leverage above 1× requires margin access, and financing costs directly subtract from μ − r in the Kelly fraction. That's where scale genuinely buys better terms.

I'm not a financial advisor, so treat these as orders of magnitude to frame your own analysis rather than recommendations.
