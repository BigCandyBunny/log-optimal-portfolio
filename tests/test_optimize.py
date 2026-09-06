"""Tests for logopt.optimize.

Author: Leif Naess
"""

import warnings

import numpy as np
import pandas as pd
import pytest

from logopt.optimize import (
    OptimizationError,
    fractional_kelly,
    kelly_closed_form,
    log_optimal_exact,
)


def test_log_optimal_prefers_dominant_asset_up_to_cap() -> None:
    rng = np.random.default_rng(1)
    good = rng.normal(0.002, 0.01, 2000)
    bad = rng.normal(-0.002, 0.01, 2000)
    rets = pd.DataFrame({"good": good, "bad": bad})
    w = log_optimal_exact(rets, w_max=1.0)
    assert w["good"] > 0.95
    assert w.sum() == pytest.approx(1.0, abs=1e-6)


def test_log_optimal_respects_cap() -> None:
    rng = np.random.default_rng(2)
    rets = pd.DataFrame(
        {
            "a": rng.normal(0.003, 0.01, 1000),
            "b": rng.normal(0.0, 0.01, 1000),
            "c": rng.normal(0.0, 0.01, 1000),
            "d": rng.normal(0.0, 0.01, 1000),
        }
    )
    w = log_optimal_exact(rets, w_max=0.3)
    assert w.max() <= 0.3 + 1e-6
    assert w.min() >= -1e-8
    assert w.sum() == pytest.approx(1.0, abs=1e-6)


def test_log_optimal_beats_equal_weight_in_sample() -> None:
    rng = np.random.default_rng(3)
    rets = pd.DataFrame(rng.normal([0.002, 0.0, -0.001], 0.01, size=(1500, 3)))
    w = log_optimal_exact(rets, w_max=1.0)
    ew = np.full(3, 1 / 3)
    g_opt = np.mean(np.log1p(rets.values @ w.values))
    g_ew = np.mean(np.log1p(rets.values @ ew))
    assert g_opt > g_ew


def test_log_optimal_rejects_infeasible_cap() -> None:
    rets = pd.DataFrame(np.zeros((10, 3)))
    with pytest.raises(OptimizationError):
        log_optimal_exact(rets, w_max=0.2)  # 3 * 0.2 < 1


def test_log_optimal_rejects_ruin_returns() -> None:
    rets = pd.DataFrame({"a": [0.01, -1.0, 0.02], "b": [0.0, 0.0, 0.0]})
    with pytest.raises(OptimizationError):
        log_optimal_exact(rets, w_max=1.0)


def test_fractional_kelly_blends_with_cash() -> None:
    w = pd.Series({"a": 0.6, "b": 0.4})
    half = fractional_kelly(w, fraction=0.5)
    assert half["a"] == pytest.approx(0.3)
    assert half["b"] == pytest.approx(0.2)
    assert half["CASH"] == pytest.approx(0.5)


def test_kelly_closed_form_matches_sigma_inverse() -> None:
    mu = np.array([0.001, 0.0005])
    sigma = np.diag([0.0001, 0.0004])
    f = kelly_closed_form(mu, sigma, r_f=0.0, fraction=1.0, w_max=100.0, lev_max=100.0)
    assert f == pytest.approx([10.0, 1.25])


def test_kelly_closed_form_caps_leverage() -> None:
    mu = np.array([0.001, 0.0005])
    sigma = np.diag([0.0001, 0.0004])
    f = kelly_closed_form(mu, sigma, r_f=0.0, fraction=1.0, w_max=100.0, lev_max=1.0)
    assert f.sum() == pytest.approx(1.0)


def test_log_optimal_solves_flat_objective_without_warning() -> None:
    # Ten assets, five years of daily returns with realistic scale: the case
    # that tripped OPTIMAL_INACCURATE at default Clarabel tolerances.
    rng = np.random.default_rng(7)
    n, t = 10, 1256
    market = rng.normal(0, 1, t)
    z = 0.5 * market[:, None] + np.sqrt(0.75) * rng.normal(0, 1, (t, n))
    rets = pd.DataFrame(
        rng.uniform(0.0002, 0.0012, n) + rng.uniform(0.012, 0.03, n) * z
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        w = log_optimal_exact(rets, w_max=0.3)
    assert w.sum() == pytest.approx(1.0, abs=1e-6)
