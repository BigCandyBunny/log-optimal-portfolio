"""Generate notebooks/backtest.ipynb from code cells (kept in git as source).

Usage:
    uv run --frozen python scripts/build_notebook.py

Author: Leif Naess
"""

from __future__ import annotations

from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]

CELLS: list[tuple[str, str]] = [
    (
        "markdown",
        """# Log-optimal portfolio backtest

Cover / Kelly growth-optimal portfolio on the ten tickers selected in BigQuery
(`sql/06_select_ten.sql`). Set `PARQUET_PATH` to the IBKR export; the default is
the synthetic fixture so the notebook runs before the download exists.

Strategies compared: buy-and-hold, equal-weight CRP, rolling exact log-optimal
(half-Kelly, cap 0.3, 5 y window, monthly refit, 5 % drift threshold), and Cover's
universal portfolio. Costs: 10 bp of traded notional.""",
    ),
    (
        "code",
        """import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path.cwd().resolve()
if not (ROOT / "logopt").exists():
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT))

from logopt.backtest import compare, run_backtest
from logopt.data import load_prices
from logopt.estimate import log_returns
from logopt.optimize import log_optimal_exact
from logopt.selection import greedy_forward_select

# yfinance slice of the ten selected as of 2017-01-01; swap for the IBKR export
PARQUET_PATH = ROOT / "data" / "selected_2017.parquet"
WINDOW_YEARS, FRACTION, W_MAX, THRESHOLD, COST_BP = 5, 0.5, 0.3, 0.05, 10.0
plt.rcParams["figure.figsize"] = (11, 4)""",
    ),
    ("markdown", "## 1. Load and validate prices"),
    (
        "code",
        """prices = load_prices(PARQUET_PATH)
print(prices.shape, prices.index[0].date(), "to", prices.index[-1].date())
prices.tail(3)""",
    ),
    ("markdown", "## 2. Per-asset growth statistics and correlation"),
    (
        "code",
        """lr = log_returns(prices)
stats = pd.DataFrame(
    {
        "mu_annual": lr.mean() * 252,
        "sigma_annual": lr.std() * np.sqrt(252),
    }
)
stats["growth_annual"] = stats["mu_annual"] - stats["sigma_annual"] ** 2 / 2
stats.round(4).sort_values("growth_annual", ascending=False)""",
    ),
    (
        "code",
        """corr = lr.corr()
fig, ax = plt.subplots(figsize=(7, 6))
im = ax.imshow(corr, vmin=-1, vmax=1, cmap="RdBu_r")
ax.set_xticks(range(len(corr)), corr.columns, rotation=90)
ax.set_yticks(range(len(corr)), corr.index)
fig.colorbar(im)
max_rho = np.abs(corr.values - np.eye(len(corr))).max()
ax.set_title(f"daily log-return correlation (max off-diagonal {max_rho:.2f})")
plt.show()""",
    ),
    ("markdown", "## 3. Full-sample log-optimal weights (in-sample reference only)"),
    (
        "code",
        """w_full = log_optimal_exact(prices.pct_change().dropna(), w_max=W_MAX)
w_full.round(3).sort_values(ascending=False)""",
    ),
    ("markdown", "## 4. Walk-forward backtest"),
    (
        "code",
        """results, table = compare(
    prices,
    window_years=WINDOW_YEARS,
    fraction=FRACTION,
    w_max=W_MAX,
    threshold=THRESHOLD,
    cost_bp=COST_BP,
    n_samples=5000,
)
table.round(4)""",
    ),
    (
        "code",
        """start = results["log_optimal"].weights.dropna(how="all").index[0]
fig, (a1, a2) = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
for name, res in results.items():
    w = res.wealth.loc[start:]
    w = w / w.iloc[0]
    a1.plot(w, label=name)
    a2.plot(w / w.cummax() - 1, label=name)
a1.set_yscale("log")
a1.set_title(f"wealth from {start.date()} (log scale)")
a1.legend()
a2.set_title("drawdown")
plt.tight_layout(); plt.show()""",
    ),
    (
        "code",
        """wts = results["log_optimal"].weights.dropna(how="all")
ax = wts.plot.area(stacked=True, linewidth=0, title="log-optimal applied weights")
ax.set_ylim(0, 1); ax.legend(loc="upper left", ncol=4, fontsize=8)
plt.show()""",
    ),
    ("markdown", "## 5. Sensitivity: Kelly fraction, threshold, cost"),
    (
        "code",
        """rows = []
for frac in (0.25, 0.5, 1.0):
    for thr in (0.02, 0.05, 0.10):
        for cost in (5.0, 10.0, 20.0):
            m = run_backtest(
                prices, "log_optimal", window_years=WINDOW_YEARS, fraction=frac,
                w_max=W_MAX, threshold=thr, cost_bp=cost,
            ).metrics
            rows.append({"fraction": frac, "threshold": thr, "cost_bp": cost, **m})
sens = pd.DataFrame(rows)
sens.pivot_table(index=["fraction", "threshold"], columns="cost_bp",
                 values="log_growth_annual").round(4)""",
    ),
    (
        "code",
        """sens.pivot_table(index=["fraction", "threshold"], columns="cost_bp",
                 values="max_drawdown").round(3)""",
    ),
    ("markdown", "## 6. Greedy forward selection check (research step 3)"),
    (
        "code",
        """R = prices.pct_change().dropna()
order = greedy_forward_select(R, n_select=min(10, R.shape[1]), n_folds=3, w_max=W_MAX)
pd.Series(range(1, len(order) + 1), index=order, name="pick_order")""",
    ),
]


def main() -> None:
    """Write the notebook file.

    Author: Leif Naess
    """
    nb = nbf.v4.new_notebook()
    nb["cells"] = [
        nbf.v4.new_markdown_cell(src)
        if kind == "markdown"
        else nbf.v4.new_code_cell(src)
        for kind, src in CELLS
    ]
    nb["metadata"]["kernelspec"] = {
        "name": "log-opt",
        "display_name": "log-opt (uv)",
        "language": "python",
    }
    out = ROOT / "notebooks" / "backtest.ipynb"
    nbf.write(nb, out)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
