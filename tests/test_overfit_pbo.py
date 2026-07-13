import numpy as np
import pytest

from honest_backtest.overfit import pbo


def test_pbo_noise_averages_near_half():
    # Pure-noise PBO is UNBIASED at 0.5, but a single draw is high-variance (sd~0.25 at N=8,
    # range can span [0.1, 0.95]). The honest calibration tests the estimator property — the
    # mean PBO over many noise draws ~ 0.5 — not one seed (which would be fragile / seed-picked).
    outs = [pbo(np.random.default_rng(s).normal(0, 1, (600, 8)), n_splits=10) for s in range(40)]
    assert set(outs[0]) == {"pbo", "logits", "n_combinations", "n_strategies", "n_splits"}
    assert 0.42 <= float(np.mean([o["pbo"] for o in outs])) <= 0.58


def test_pbo_dominant_edge_is_low():
    rng = np.random.default_rng(2)
    M = rng.normal(0, 1, (600, 8))
    M[:, 0] += 0.6  # persistent real edge in column 0
    out = pbo(M, n_splits=10)
    assert out["pbo"] < 0.25


def test_pbo_anti_persistent_is_high():
    rng = np.random.default_rng(3)
    n, N = 600, 8
    half = n // 2
    means = 0.05 * np.arange(N)
    first = rng.normal(means, 0.1, (half, N))
    second = rng.normal(-means, 0.1, (half, N))
    M = np.vstack([first, second])
    out = pbo(M, n_splits=10)
    assert out["pbo"] > 0.55


def test_pbo_deterministic():
    M = np.random.default_rng(4).normal(0, 1, (400, 6))
    assert np.array_equal(pbo(M, n_splits=8)["logits"], pbo(M, n_splits=8)["logits"])


def test_pbo_guards():
    M = np.random.default_rng(5).normal(0, 1, (400, 6))
    with pytest.raises(ValueError):
        pbo(M, n_splits=7)  # odd
    with pytest.raises(ValueError):
        pbo(M[:, :1], n_splits=8)  # < 2 strategies
    with pytest.raises(ValueError):
        pbo(M[:4], n_splits=8)  # T < n_splits
