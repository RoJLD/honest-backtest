"""Multiple-testing / anti-data-snooping: Romano-Wolf stepdown + White Reality Check + Benjamini-Hochberg.

Benjamini-Hochberg controls the FDR but is sub-optimal under *dependence* and does not cover
*data-snooping* (picking the best of K strategies vs a benchmark). Romano-Wolf (2005) controls the FWER
under arbitrary dependence via a stepdown bootstrap; White's Reality Check (2000) tests whether the
*best* of K strategies beats the benchmark, snooping-aware. Pure numpy/scipy.
"""

from __future__ import annotations

import numpy as np

from honest_backtest.resample import block_resample_idx


def romano_wolf(
    stats: np.ndarray, boot_stats: np.ndarray, alpha: float = 0.05
) -> dict[str, np.ndarray]:
    """Romano-Wolf stepdown FWER-adjusted p-values (two-sided) under arbitrary dependence.

    ``stats`` (K,) = observed test statistics; ``boot_stats`` (B, K) = centred bootstrap draws of
    those statistics under the null. Returns ``{adj_p, reject}``. At each step the adjusted p of the
    largest remaining statistic is ``P(max_remaining |boot| >= |stat|)`` (monotone), rejected if
    <= alpha; the max is recomputed over the shrinking remaining set; stop at the first non-rejection.
    """
    s = np.abs(np.asarray(stats, dtype=float))
    boot = np.abs(np.asarray(boot_stats, dtype=float))
    B, K = boot.shape
    adj_p = np.ones(K)
    reject = np.zeros(K, dtype=bool)
    remaining = list(np.argsort(-s))
    prev = 0.0
    while remaining:
        maxd = boot[:, remaining].max(axis=1)
        h = remaining[0]  # largest observed |stat| among remaining
        p = max(prev, (int(np.sum(maxd >= s[h])) + 1) / (B + 1))
        adj_p[h] = p
        prev = p
        if p <= alpha:
            reject[h] = True
            remaining.pop(0)
        else:
            for hh in remaining:
                adj_p[hh] = max(prev, (int(np.sum(maxd >= s[hh])) + 1) / (B + 1))
            break
    return {"adj_p": adj_p, "reject": reject}


def reality_check(
    d: np.ndarray, n_boot: int = 1000, block_len: int | None = None, seed: int = 0
) -> dict[str, object]:
    """White (2000) Reality Check: does the best of K strategies beat the benchmark, snooping-aware?

    ``d`` (T, K) = performance differentials ``perf(strategy_k) - perf(benchmark)`` (higher = better).
    Statistic ``V = sqrt(T) * max_k mean(d_k)``; the null distribution is a moving-block bootstrap of
    ``sqrt(T) * max_k (mean(d*_k) - mean(d_k))``. Returns ``{stat, p_value, best}``.
    """
    d = np.asarray(d, dtype=float)
    T, _ = d.shape
    dbar = d.mean(axis=0)
    V = np.sqrt(T) * dbar.max()
    bl = block_len if block_len is not None else max(1, round(T ** (1.0 / 3.0)))
    rng = np.random.default_rng(seed)
    boot = np.empty(n_boot)
    for b in range(n_boot):
        idx = block_resample_idx(T, bl, rng)
        boot[b] = np.sqrt(T) * (d[idx].mean(axis=0) - dbar).max()
    p = (int(np.sum(boot >= V)) + 1) / (n_boot + 1)
    return {"stat": float(V), "p_value": p, "best": int(dbar.argmax())}


def benjamini_hochberg(pvals: np.ndarray, alpha: float = 0.05) -> dict:
    """Benjamini-Hochberg FDR step-up. Returns {"reject": bool ndarray, "adj_p": float ndarray}
    aligned to the input order. adj_p is the monotone (cumulative-min from the largest) BH-adjusted
    p-value, clipped to [0, 1]. Less conservative than romano_wolf (FWER) — for small, pre-specified
    families."""
    p = np.asarray(pvals, dtype=float)
    n = p.size
    reject = np.zeros(n, dtype=bool)
    adj_p = np.ones(n)
    if n == 0:
        return {"reject": reject, "adj_p": adj_p}
    order = np.argsort(p)
    ranked = p[order]
    ranks = np.arange(1, n + 1)
    thresh = ranks / n * alpha
    below = ranked <= thresh
    if below.any():
        kmax = int(np.max(np.where(below)[0]))  # 0-based index of the largest passing rank
        rej_ranked = np.arange(n) <= kmax
    else:
        rej_ranked = np.zeros(n, dtype=bool)
    adj_ranked = ranked * n / ranks
    adj_ranked = np.minimum.accumulate(adj_ranked[::-1])[::-1]  # monotone from the largest
    adj_ranked = np.clip(adj_ranked, 0.0, 1.0)
    reject[order] = rej_ranked
    adj_p[order] = adj_ranked
    return {"reject": reject, "adj_p": adj_p}
