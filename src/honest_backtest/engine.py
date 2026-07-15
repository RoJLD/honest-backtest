"""Thin vectorized target-weights portfolio backtest engine.

A strategy supplies a target-weights DataFrame ``W[date x asset]`` (weight = fraction of capital;
negative = short). The engine applies the convention: ``W[t]`` is decided at the close of period t
and HELD over period t+1, so it earns ``R[t+1]`` (the anti-look-ahead invariant = ``W.shift(1)``);
transaction cost is charged on the turnover into ``W[t]`` at the rebalance bar; perp funding is paid
over the held period; a recurring ``holding_cost_bps`` is charged on the held gross exposure each
period. Pure numpy/pandas, no external dependency.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import pandas as pd


@dataclass
class BacktestResult:
    returns: pd.Series
    equity: pd.Series
    turnover: pd.Series
    gross_exposure: pd.Series
    net_exposure: pd.Series
    contrib: pd.DataFrame
    freq: str


def run_backtest(
    weights: pd.DataFrame,
    returns: pd.DataFrame,
    funding: pd.DataFrame | None = None,
    cost_bps: float = 0.0,
    slippage_bps: float = 0.0,
    holding_cost_bps: float = 0.0,
    freq: str = "W",
) -> BacktestResult:
    """Backtest target weights against asset returns with costs + perp funding (see module docstring
    for the accounting convention)."""
    assets = [c for c in weights.columns if c in returns.columns]
    idx = weights.index.intersection(returns.index).sort_values()
    W = weights.reindex(index=idx, columns=assets).fillna(0.0)
    R = returns.reindex(index=idx, columns=assets)
    F = (
        funding.reindex(index=idx, columns=assets).fillna(0.0)
        if funding is not None
        else pd.DataFrame(0.0, index=idx, columns=assets)
    )

    held = W.shift(1).fillna(0.0)
    nan_on_held = R.isna() & (held != 0.0)
    if bool(nan_on_held.to_numpy().any()):
        warnings.warn(
            f"backtest: {int(nan_on_held.to_numpy().sum())} NaN return(s) on held position(s) "
            "treated as zero PnL — check the return data for gaps on held assets.",
            RuntimeWarning,
            stacklevel=2,
        )
    contrib = held * R
    gross = contrib.sum(axis=1)
    fund = (held * F).sum(axis=1)
    turnover = (W - W.shift(1).fillna(0.0)).abs().sum(axis=1)
    cost = (cost_bps + slippage_bps) / 1e4 * turnover
    holding = holding_cost_bps / 1e4 * held.abs().sum(axis=1)  # recurring cost on held gross exposure
    ret = (gross - fund - cost - holding).fillna(0.0)
    equity = (1.0 + ret).cumprod()
    return BacktestResult(
        returns=ret,
        equity=equity,
        turnover=turnover,
        gross_exposure=held.abs().sum(axis=1),
        net_exposure=held.sum(axis=1),
        contrib=contrib,
        freq=freq,
    )
