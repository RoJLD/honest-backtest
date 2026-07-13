"""Forecast-evaluation primitives for the prediction layer (L-D): QLIKE loss + Diebold-Mariano test.

QLIKE is the robust volatility-forecast loss; Diebold-Mariano (1995) is the canonical test that one
forecast's expected loss is lower than another's, HAC-corrected for the h-step overlap. These gate a
2-model forecast comparison (PBO/DSR are for many-strategy Sharpe selection, not this). numpy/scipy-pure,
NO network. Kept in backtest/ (prediction layer), separate from analysis/ (inference).
"""

from __future__ import annotations

import numpy as np
from scipy.stats import norm


def qlike(rv_true, rv_pred) -> np.ndarray:
    """Per-period QLIKE loss on VARIANCE: rv_true/rv_pred - log(rv_true/rv_pred) - 1 (>=0, min at equality).
    Inputs must be strictly positive variances."""
    t = np.asarray(rv_true, dtype=float)
    p = np.asarray(rv_pred, dtype=float)
    if np.any(t <= 0) or np.any(p <= 0):
        raise ValueError("qlike requires strictly-positive variances")
    ratio = t / p
    return ratio - np.log(ratio) - 1.0


def diebold_mariano(loss_a, loss_b, *, h: int = 1) -> dict:
    """Diebold-Mariano test on the loss differential d = loss_a - loss_b (a better <=> d < 0).
    HAC (Newey-West, lag h-1) variance of mean(d). Returns dm_stat (~N(0,1) under H0 of equal loss),
    two-sided p, one-sided p that A is better (lower loss), and mean_diff."""
    a = np.asarray(loss_a, dtype=float)
    b = np.asarray(loss_b, dtype=float)
    d = a - b
    d = d[~np.isnan(d)]
    n = d.size
    if n < 3:
        raise ValueError(f"need >=3 paired losses, got {n}")
    dbar = float(d.mean())
    if dbar == 0.0 and np.allclose(d, 0.0):
        return {"dm_stat": 0.0, "p_value_two_sided": 1.0, "p_value_a_better": 0.5,
                "mean_diff": 0.0, "n": int(n)}
    dc = d - dbar
    gamma0 = float(dc @ dc) / n
    lag = max(0, h - 1)
    var = gamma0
    for ell in range(1, lag + 1):
        w = 1.0 - ell / (lag + 1.0)
        g = float(dc[ell:] @ dc[:-ell]) / n
        var += 2.0 * w * g
    se = np.sqrt(var / n) if var > 0 else np.nan
    dm = dbar / se if se and not np.isnan(se) else np.nan
    p_two = 2.0 * (1.0 - norm.cdf(abs(dm))) if not np.isnan(dm) else np.nan
    p_a_better = norm.cdf(dm) if not np.isnan(dm) else np.nan  # P(d<0) large when dm very negative
    return {"dm_stat": float(dm), "p_value_two_sided": float(p_two),
            "p_value_a_better": float(p_a_better), "mean_diff": dbar, "n": int(n)}
