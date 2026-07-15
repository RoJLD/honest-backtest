from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from honest_backtest.engine import BacktestResult, run_backtest


def _idx(n):
    return pd.date_range("2020-01-03", periods=n, freq="W-FRI")


def test_constant_weight_constant_return_compounds_exactly():
    idx = _idx(4)
    w = pd.DataFrame({"a": [1.0, 1.0, 1.0, 1.0]}, index=idx)
    r = pd.DataFrame({"a": [0.10, 0.10, 0.10, 0.10]}, index=idx)
    res = run_backtest(w, r)
    assert res.returns.iloc[0] == 0.0
    assert np.allclose(res.returns.iloc[1:], 0.10)
    assert np.isclose(res.equity.iloc[-1], 1.10**3)


def test_anti_lookahead_pulse_earns_next_period():
    idx = _idx(4)
    w = pd.DataFrame({"a": [0.0, 1.0, 0.0, 0.0]}, index=idx)
    r = pd.DataFrame({"a": [0.0, 0.5, 0.7, 0.9]}, index=idx)
    res = run_backtest(w, r)
    assert res.returns.iloc[1] == 0.0
    assert np.isclose(res.returns.iloc[2], 0.7)


def test_transaction_cost_on_turnover():
    idx = _idx(3)
    w = pd.DataFrame({"a": [1.0, 1.0, 1.0]}, index=idx)
    r = pd.DataFrame({"a": [0.0, 0.0, 0.0]}, index=idx)
    res = run_backtest(w, r, cost_bps=10.0)
    assert np.isclose(res.turnover.iloc[0], 1.0)
    assert np.isclose(res.returns.iloc[0], -10.0 / 1e4)


def test_funding_drag_on_held_perp():
    idx = _idx(3)
    w = pd.DataFrame({"a": [1.0, 1.0, 1.0]}, index=idx)
    r = pd.DataFrame({"a": [0.0, 0.0, 0.0]}, index=idx)
    f = pd.DataFrame({"a": [0.01, 0.01, 0.01]}, index=idx)
    res = run_backtest(w, r, funding=f)
    assert np.isclose(res.returns.iloc[1], -0.01)


def test_long_short_net_zero_is_the_spread():
    idx = _idx(3)
    w = pd.DataFrame({"a": [1.0, 1.0, 1.0], "b": [-1.0, -1.0, -1.0]}, index=idx)
    r = pd.DataFrame({"a": [0.0, 0.20, 0.0], "b": [0.0, 0.05, 0.0]}, index=idx)
    res = run_backtest(w, r)
    assert np.isclose(res.net_exposure.iloc[1], 0.0)
    assert np.isclose(res.gross_exposure.iloc[1], 2.0)
    assert np.isclose(res.returns.iloc[1], 0.20 - 0.05)


def test_result_type_and_alignment():
    idx = _idx(3)
    w = pd.DataFrame({"a": [1.0, 1.0, 1.0]}, index=idx)
    r = pd.DataFrame({"a": [0.1, 0.1, 0.1], "b": [9.9, 9.9, 9.9]}, index=idx)
    res = run_backtest(w, r)
    assert isinstance(res, BacktestResult)
    assert list(res.contrib.columns) == ["a"]
    assert len(res.equity) == 3


def test_warns_on_nan_return_for_held_position():
    # a NaN return on a HELD asset is silently summed as 0 PnL (pandas .sum skips NaN) -> warn.
    idx = _idx(3)
    w = pd.DataFrame({"a": [1.0, 1.0, 1.0]}, index=idx)
    r = pd.DataFrame({"a": [0.0, np.nan, 0.0]}, index=idx)  # held over period 1, return is NaN
    with pytest.warns(RuntimeWarning, match="NaN return"):
        run_backtest(w, r)


def test_holding_cost_charged_on_gross_exposure():
    idx = pd.date_range("2020-01-03", periods=4, freq="W-FRI")
    w = pd.DataFrame({"a": [1.0, 1.0, 1.0, 1.0]}, index=idx)
    r = pd.DataFrame({"a": [0.0, 0.0, 0.0, 0.0]}, index=idx)
    res = run_backtest(w, r, cost_bps=0.0, holding_cost_bps=10.0, freq="W")
    # held = w.shift(1): nothing held week 1; from week 2 held |a|=1 -> holding = 10/1e4 * 1 = 0.001
    assert res.returns.iloc[0] == 0.0
    assert np.allclose(res.returns.iloc[1:], -0.001)  # recurring: every held bar pays -0.001 per period


def test_holding_cost_default_zero_is_unchanged():
    idx = pd.date_range("2020-01-03", periods=3, freq="W-FRI")
    w = pd.DataFrame({"a": [1.0, 1.0, 1.0]}, index=idx)
    r = pd.DataFrame({"a": [0.0, 0.1, 0.2]}, index=idx)
    a = run_backtest(w, r, cost_bps=0.0, freq="W")                       # no holding_cost_bps -> default 0
    b = run_backtest(w, r, cost_bps=0.0, holding_cost_bps=0.0, freq="W")
    pd.testing.assert_series_equal(a.returns, b.returns)                 # default 0 = byte-identical
