from __future__ import annotations

import numpy as np
import pandas as pd

from honest_backtest.engine import run_backtest
from honest_backtest.metrics import ann_return, max_drawdown, sharpe, sortino, summary


def test_sharpe_known_value_weekly():
    r = pd.Series([0.01] * 10)  # zero variance -> NaN
    assert np.isnan(sharpe(r, freq="W"))
    r2 = pd.Series([0.02, -0.01, 0.03, -0.02, 0.01, 0.00])
    expected = r2.mean() / r2.std(ddof=1) * np.sqrt(52)
    assert np.isclose(sharpe(r2, freq="W"), expected)


def test_max_drawdown_simple():
    equity = pd.Series([1.0, 1.2, 0.9, 1.0])  # 0.9/1.2 - 1 = -0.25
    assert np.isclose(max_drawdown(equity), -0.25)


def test_summary_keys_and_hit_rate():
    idx = pd.date_range("2020-01-03", periods=4, freq="W-FRI")
    w = pd.DataFrame({"a": [1.0, 1.0, 1.0, 1.0]}, index=idx)
    r = pd.DataFrame({"a": [0.0, 0.1, -0.05, 0.2]}, index=idx)
    res = run_backtest(w, r)
    s = summary(res)
    for k in ("ann_return", "ann_vol", "sharpe", "sortino", "max_drawdown", "calmar",
              "turnover_mean", "gross_exposure_mean", "net_exposure_mean", "hit_rate", "n_periods"):
        assert k in s
    assert s["n_periods"] == 4
    assert np.isclose(s["hit_rate"], 0.5)  # returns [0, 0.1, -0.05, 0.2] -> 2 of 4 > 0


def test_sortino_known_value_weekly():
    r = pd.Series([0.02, -0.01, 0.03, -0.02, 0.01])
    downside = r[r < 0]
    expected = r.mean() / downside.std(ddof=1) * np.sqrt(52)
    assert np.isclose(sortino(r, freq="W"), expected)
    # no negative returns -> downside std undefined -> NaN
    assert np.isnan(sortino(pd.Series([0.01, 0.02, 0.03]), freq="W"))


def test_ann_return_geometric_known_value():
    # two +10% weekly periods -> (1.1*1.1)^(52/2) - 1
    r = pd.Series([0.1, 0.1])
    assert np.isclose(ann_return(r, freq="W"), (1.1 * 1.1) ** (52 / 2) - 1.0)
    # a -100% return -> cumulative product 0 -> NaN (not a real annualisation)
    assert np.isnan(ann_return(pd.Series([-1.0, 0.5]), freq="W"))
