import numpy as np
import pytest

from honest_backtest.forecast_eval import diebold_mariano, qlike


def test_qlike_zero_at_perfect_forecast():
    rv = np.array([0.5, 1.0, 2.0])
    assert np.allclose(qlike(rv, rv), 0.0)  # rv/rv - log(1) - 1 = 0


def test_qlike_positive_when_wrong():
    loss = qlike(np.array([1.0]), np.array([2.0]))
    assert loss[0] > 0.0  # 0.5 - log(0.5) - 1 = 0.5 + 0.693 - 1 > 0


def test_dm_detects_a_much_better():
    rng = np.random.default_rng(0)
    loss_b = np.abs(rng.normal(2.0, 0.2, 400))  # b large loss
    loss_a = np.abs(rng.normal(0.5, 0.2, 400))  # a small loss -> a better
    out = diebold_mariano(loss_a, loss_b, h=1)
    assert out["mean_diff"] < 0            # d = a - b < 0
    assert out["p_value_a_better"] < 0.01  # a significantly better
    assert out["dm_stat"] < 0


def test_dm_no_difference_when_identical():
    rng = np.random.default_rng(1)
    loss = np.abs(rng.normal(1.0, 0.3, 300))
    out = diebold_mariano(loss, loss.copy(), h=1)
    assert out["mean_diff"] == pytest.approx(0.0, abs=1e-12)
    assert out["p_value_two_sided"] == pytest.approx(1.0, abs=1e-6)
