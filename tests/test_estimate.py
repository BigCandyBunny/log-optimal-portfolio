"""Tests for logopt.estimate.

Author: Leif Naess
"""

import numpy as np
import pandas as pd
import pytest

from logopt.estimate import EstimationError, estimate, log_returns, shrink_covariance


def test_log_returns_matches_ln_ratio(prices: pd.DataFrame) -> None:
    r = log_returns(prices)
    expected = np.log(prices["A"].iloc[1] / prices["A"].iloc[0])
    assert r["A"].iloc[0] == pytest.approx(expected)
    assert len(r) == len(prices) - 1


def test_shrink_pulls_off_diagonal_toward_zero() -> None:
    sigma = np.array([[1.0, 0.8], [0.8, 1.0]])
    shrunk = shrink_covariance(sigma, n_obs=10)
    assert 0.0 < shrunk[0, 1] < 0.8
    assert shrunk[0, 0] == pytest.approx(1.0)


def test_shrink_intensity_falls_with_more_observations() -> None:
    sigma = np.array([[1.0, 0.8], [0.8, 1.0]])
    few = shrink_covariance(sigma, n_obs=10)[0, 1]
    many = shrink_covariance(sigma, n_obs=10_000)[0, 1]
    assert many > few


def test_estimate_returns_mu_and_psd_sigma(simple_returns: pd.DataFrame) -> None:
    mu, sigma = estimate(simple_returns)
    assert mu.shape == (4,)
    assert sigma.shape == (4, 4)
    assert np.all(np.linalg.eigvalsh(sigma) > 0)


def test_estimate_rejects_too_short_window() -> None:
    r = pd.DataFrame(np.zeros((3, 4)))
    with pytest.raises(EstimationError):
        estimate(r)
