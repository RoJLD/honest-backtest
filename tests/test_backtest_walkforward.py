from __future__ import annotations

import numpy as np
import pandas as pd

from honest_backtest.walkforward import run_walk_forward, walk_forward_splits


def _idx(n):
    return pd.date_range("2020-01-03", periods=n, freq="W-FRI")


def test_expanding_splits_grow_train_and_tile_test():
    idx = _idx(10)
    splits = walk_forward_splits(idx, train=4, test=2, mode="expanding")
    assert len(splits) == 3
    assert list(splits[0][0]) == list(idx[0:4]) and list(splits[0][1]) == list(idx[4:6])
    assert list(splits[1][0]) == list(idx[0:6])
    assert list(splits[2][1]) == list(idx[8:10])
    test_dates = [d for _, te in splits for d in te]
    assert test_dates == list(idx[4:10])  # contiguous, non-overlapping test windows


def test_rolling_splits_fixed_train_window():
    idx = _idx(10)
    splits = walk_forward_splits(idx, train=4, test=2, mode="rolling")
    assert all(len(tr) == 4 for tr, _ in splits)
    assert list(splits[1][0]) == list(idx[2:6])  # train window slid by step=test=2


def test_run_walk_forward_stitches_oos():
    idx = _idx(8)
    returns = pd.DataFrame({"a": [0.0, 0.0, 0.0, 0.0, 0.1, 0.1, 0.1, 0.1]}, index=idx)

    def make_weights(returns_train, test_index):  # parameter-free demo: always long a over the test
        return pd.DataFrame({"a": 1.0}, index=test_index)

    splits, results = run_walk_forward(make_weights, returns, train=4, test=2, mode="expanding")
    assert len(splits) == len(results) == 2
    assert all(hasattr(r, "equity") for r in results)
    # OOS PnL must actually flow (regression guard: weights must NOT be silently zeroed on test).
    # fold 0 test = idx[4:6] with returns [0.1, 0.1]; held = w.shift -> [0, 0.1] -> last bar earns 0.1.
    assert np.isclose(results[0].returns.iloc[-1], 0.1)
    assert results[0].returns.abs().sum() > 0


def test_run_walk_forward_forwards_holding_cost_bps():
    idx = pd.date_range("2020-01-03", periods=12, freq="W-FRI")
    returns = pd.DataFrame({"a": [0.0] * 12}, index=idx)

    def make(returns_train, test_index):
        return pd.DataFrame({"a": 1.0}, index=test_index)

    _, res0 = run_walk_forward(make, returns, train=4, test=2, holding_cost_bps=0.0)
    _, res1 = run_walk_forward(make, returns, train=4, test=2, holding_cost_bps=100.0)
    # holding_cost_bps reaches the per-fold run_backtest via **bt_kwargs -> fold returns lower with cost
    assert res1[0].returns.sum() < res0[0].returns.sum()
