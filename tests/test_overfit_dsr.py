import numpy as np
import pytest

from honest_backtest.overfit import (
    deflated_sharpe_ratio,
    expected_max_sharpe,
    probabilistic_sharpe_ratio,
)


def _normal(n=1500, mu=0.02, sd=0.1, seed=0):
    return np.random.default_rng(seed).normal(mu, sd, n)


def test_psr_at_benchmark_equals_observed_is_half():
    r = _normal()
    sr = r.mean() / r.std(ddof=1)
    assert probabilistic_sharpe_ratio(r, sr_benchmark=sr) == pytest.approx(0.5, abs=1e-9)


def test_psr_monotone_decreasing_in_benchmark():
    r = _normal()
    sr = r.mean() / r.std(ddof=1)
    assert probabilistic_sharpe_ratio(r, 0.0) > probabilistic_sharpe_ratio(r, sr) > \
        probabilistic_sharpe_ratio(r, 2 * sr)


def test_psr_negative_skew_lowers_it_at_matched_moments():
    rng = np.random.default_rng(1)
    n = 4000
    sym = rng.normal(0, 1, n)
    left = -np.abs(rng.normal(0, 1, n)) + rng.normal(0, 0.3, n)  # left-skewed
    def _std(x):
        return (x - x.mean()) / x.std(ddof=1) * 0.1 + 0.005
    p_sym = probabilistic_sharpe_ratio(_std(sym), 0.0)
    p_left = probabilistic_sharpe_ratio(_std(left), 0.0)
    assert p_left < p_sym


def test_expected_max_sharpe_monotone_in_trials_and_zero_variance():
    assert expected_max_sharpe(2, 0.0) == 0.0
    assert expected_max_sharpe(1, 0.25) == 0.0  # <2 trials -> no haircut
    e10 = expected_max_sharpe(10, 0.04)
    e100 = expected_max_sharpe(100, 0.04)
    assert 0.0 < e10 < e100


def test_deflated_sharpe_drops_with_more_trials():
    r = _normal(mu=0.03, sd=0.1)
    d2 = deflated_sharpe_ratio(r, n_trials=2, sr_variance=0.04)
    d200 = deflated_sharpe_ratio(r, n_trials=200, sr_variance=0.04)
    assert set(d2) == {"dsr", "sr_observed", "sr0", "n_trials", "T", "skew", "kurtosis"}
    assert d200["sr0"] > d2["sr0"]
    assert d200["dsr"] < d2["dsr"]
