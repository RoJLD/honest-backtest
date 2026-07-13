import numpy as np
import pandas as pd
import pytest

from honest_backtest.overfit import build_return_matrix, deflated_sharpe_ratio, gaussian_dsr


def test_build_return_matrix_aligns_on_common_index():
    idx = pd.date_range("2020-01-01", periods=5, freq="D")
    books = {
        "a": pd.Series([0.1, 0.2, 0.3, 0.4, 0.5], index=idx),
        "b": pd.Series([0.0, 0.1, 0.2], index=idx[1:4]),  # shorter
        "c": pd.Series([0.5, 0.4, 0.3, 0.2, 0.1], index=idx),
    }
    m = build_return_matrix(books)
    assert list(m.columns) == ["a", "b", "c"]
    assert len(m) == 3
    assert not m.isna().any().any()


def test_build_return_matrix_guards():
    idx = pd.date_range("2020-01-01", periods=5, freq="D")
    with pytest.raises(ValueError):
        build_return_matrix({"only": pd.Series([1.0, 2.0], index=idx[:2])})
    with pytest.raises(ValueError):
        build_return_matrix(
            {"a": pd.Series([1.0], index=idx[:1]), "b": pd.Series([1.0], index=idx[1:2])}
        )


def _restandardize(x, mu, sd):
    z = (x - x.mean()) / x.std(ddof=1)
    return z * sd + mu


def test_gaussian_dsr_ignores_tails_while_real_dsr_does_not():
    rng = np.random.default_rng(0)
    T, mu, sd = 500, 0.02, 0.1
    a = _restandardize(rng.normal(0.0, 1.0, T), mu, sd)
    b = _restandardize(rng.standard_t(3, T), mu, sd)
    assert abs(gaussian_dsr(a, 10, 0.01) - gaussian_dsr(b, 10, 0.01)) < 1e-9
    assert abs(deflated_sharpe_ratio(a, 10, 0.01)["dsr"] - deflated_sharpe_ratio(b, 10, 0.01)["dsr"]) > 1e-4


def test_gaussian_dsr_decreases_with_more_trials_and_variance():
    rng = np.random.default_rng(1)
    r = _restandardize(rng.normal(0.0, 1.0, 400), 0.03, 0.1)
    assert gaussian_dsr(r, 4, 0.001) > gaussian_dsr(r, 100, 0.001)
    assert gaussian_dsr(r, 4, 0.001) > gaussian_dsr(r, 4, 0.02)


def test_gaussian_dsr_guards():
    with pytest.raises(ValueError):
        gaussian_dsr(np.zeros(500), 10, 0.001)
