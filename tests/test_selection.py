"""Tests for logopt.selection (greedy forward selection).

Author: Leif Naess
"""

import numpy as np
import pandas as pd
import pytest

from logopt.selection import SelectionError, greedy_forward_select, walk_forward_growth


def test_greedy_picks_best_assets_first() -> None:
    rng = np.random.default_rng(0)
    n = 4000
    rets = pd.DataFrame(
        {
            "strong": rng.normal(0.0006, 0.02, n),
            "medium": rng.normal(0.0005, 0.02, n),
            "noise": rng.normal(-0.0002, 0.02, n),
            "bad": rng.normal(-0.001, 0.02, n),
        }
    )
    chosen = greedy_forward_select(rets, n_select=2, n_folds=3, w_max=1.0)
    assert set(chosen) == {"strong", "medium"}


def test_walk_forward_growth_is_finite(simple_returns: pd.DataFrame) -> None:
    g = walk_forward_growth(simple_returns, n_folds=3, w_max=0.5)
    assert np.isfinite(g)


def test_greedy_rejects_too_many() -> None:
    rets = pd.DataFrame(np.zeros((100, 2)))
    with pytest.raises(SelectionError):
        greedy_forward_select(rets, n_select=3, n_folds=2, w_max=1.0)
