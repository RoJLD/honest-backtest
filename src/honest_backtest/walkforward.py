"""Walk-forward / out-of-sample splitting for the backtest engine — the anti-overfit machinery.

``walk_forward_splits`` yields (train_index, test_index) pairs over a date index; ``run_walk_forward``
calls a weights-builder on each train window and evaluates ``run_backtest`` on each test window,
returning the stitched out-of-sample results.
"""

from __future__ import annotations

from typing import Callable

import pandas as pd

from honest_backtest.engine import BacktestResult, run_backtest


def walk_forward_splits(
    index: pd.Index,
    train: int,
    test: int,
    step: int | None = None,
    mode: str = "expanding",
) -> list[tuple[pd.Index, pd.Index]]:
    """(train_idx, test_idx) pairs. ``train``/``test`` = period counts; ``step`` = fold advance
    (default = ``test``, giving contiguous non-overlapping test windows). ``mode`` = 'expanding'
    (train grows from the start) or 'rolling' (fixed-length train window)."""
    n = len(index)
    step = step or test
    splits: list[tuple[pd.Index, pd.Index]] = []
    start = 0
    while start + train + test <= n:
        tr = index[start : start + train] if mode == "rolling" else index[0 : start + train]
        te = index[start + train : start + train + test]
        splits.append((tr, te))
        start += step
    return splits


def run_walk_forward(
    make_weights: Callable[[pd.DataFrame, pd.Index], pd.DataFrame],
    returns: pd.DataFrame,
    funding: pd.DataFrame | None = None,
    *,
    train: int,
    test: int,
    step: int | None = None,
    mode: str = "expanding",
    **bt_kwargs,
) -> tuple[list[tuple[pd.Index, pd.Index]], list[BacktestResult]]:
    """For each fold: fit/build weights from the TRAIN-window returns, evaluate ``run_backtest`` on the
    TEST window. The strategy callback is ``make_weights(returns_train, test_index) -> weights`` and
    MUST return weights indexed on ``test_index`` (it fits on the train returns and emits the
    out-of-sample weights for the test dates; a parameter-free strategy ignores the train window). The
    callback never sees the test returns, so it cannot leak look-ahead. Returns (splits, per-fold test
    results)."""
    splits = walk_forward_splits(returns.index, train, test, step, mode)
    results: list[BacktestResult] = []
    for tr, te in splits:
        w_te = make_weights(returns.loc[tr], te).reindex(index=te).fillna(0.0)
        r_te = returns.loc[te]
        f_te = funding.loc[te] if funding is not None else None
        results.append(run_backtest(w_te, r_te, f_te, **bt_kwargs))
    return splits, results
