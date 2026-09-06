"""Tests for logopt.universal (Cover 1991).

Author: Leif Naess
"""

import numpy as np
import pandas as pd
import pytest

from logopt.universal import UniversalError, cover_universal, universal_weights_path


def test_first_weight_is_uniform_prior() -> None:
    rets = pd.DataFrame(np.zeros((0, 3)), columns=["a", "b", "c"])
    w = cover_universal(rets, n_samples=500, seed=0)
    assert np.allclose(w.to_numpy(), 1 / 3, atol=0.05)


def test_universal_tilts_toward_winner() -> None:
    rng = np.random.default_rng(0)
    rets = pd.DataFrame(
        {"win": rng.normal(0.01, 0.01, 300), "lose": rng.normal(-0.01, 0.01, 300)}
    )
    w = cover_universal(rets, n_samples=2000, seed=0)
    assert w["win"] > 0.75
    assert w.sum() == pytest.approx(1.0)


def test_weights_path_has_one_row_per_period() -> None:
    rng = np.random.default_rng(0)
    rets = pd.DataFrame(rng.normal(0, 0.01, size=(50, 3)))
    path = universal_weights_path(rets, n_samples=300, seed=1)
    assert path.shape == (50, 3)
    assert np.allclose(path.sum(axis=1), 1.0)


def test_universal_rejects_ruin() -> None:
    rets = pd.DataFrame({"a": [0.0, -1.0], "b": [0.0, 0.0]})
    with pytest.raises(UniversalError):
        cover_universal(rets, n_samples=100, seed=0)
