"""Anti-overfit gates — Deflated Sharpe Ratio + Probability of Backtest Overfitting (CSCV).

These cover *backtest* overfit — a Sharpe inflated by sample length/shape or by selecting the best of
N trials. (For multiple-testing of *inference* statistics, see ``multiple_testing``.) Pure numpy +
scipy.stats.

References: Bailey & Lopez de Prado (2014), "The Deflated Sharpe Ratio", J. Portfolio Management;
Bailey, Borwein, Lopez de Prado & Zhu (2015), "The Probability of Backtest Overfitting", J.
Computational Finance (CSCV).
"""

from __future__ import annotations

from itertools import combinations  # noqa: F401  (used by Task 2's pbo)

import numpy as np
import pandas as pd
from scipy.stats import kurtosis, norm, skew

_EULER_MASCHERONI = 0.5772156649015329


def _per_period_sharpe(r: np.ndarray) -> float:
    """Per-period (non-annualised) Sharpe = mean / std(ddof=1)."""
    sd = r.std(ddof=1)
    if sd == 0.0:
        return 0.0
    return float(r.mean() / sd)


def probabilistic_sharpe_ratio(returns, sr_benchmark: float = 0.0) -> float:
    """P(true Sharpe > ``sr_benchmark``), adjusting for skew/kurtosis and sample length T.

    PSR = Phi[ (SR - SR*) * sqrt(T-1) / sqrt(1 - g3*SR + ((g4-1)/4)*SR^2) ], SR the per-period
    observed Sharpe, g3 sample skew, g4 Pearson kurtosis (normal = 3). Bailey-Lopez de Prado (2014).
    """
    r = np.asarray(returns, dtype=float)
    r = r[~np.isnan(r)]
    T = r.size
    if T < 3 or r.std(ddof=1) == 0.0:
        raise ValueError(f"PSR needs >=3 obs with non-zero variance (got T={T})")
    sr = _per_period_sharpe(r)
    g3 = float(skew(r, bias=False))
    g4 = float(kurtosis(r, fisher=False, bias=False))  # Pearson: normal = 3
    denom = np.sqrt(1.0 - g3 * sr + ((g4 - 1.0) / 4.0) * sr**2)
    z = (sr - sr_benchmark) * np.sqrt(T - 1.0) / denom
    return float(norm.cdf(z))


def expected_max_sharpe(n_trials: int, sr_variance: float) -> float:
    """SR0 = expected maximum Sharpe from ``n_trials`` noise trials of Sharpe variance ``sr_variance``.

    SR0 = sqrt(V) * [ (1-gamma)*Z^-1(1 - 1/N) + gamma*Z^-1(1 - 1/(N e)) ], gamma = Euler-Mascheroni.
    The multiple-testing haircut. Returns 0.0 for N < 2 (no selection) or V == 0.
    """
    n = int(n_trials)
    if sr_variance < 0.0:
        raise ValueError("sr_variance must be >= 0")
    if n < 2 or sr_variance == 0.0:
        return 0.0
    g = _EULER_MASCHERONI
    z1 = norm.ppf(1.0 - 1.0 / n)
    z2 = norm.ppf(1.0 - 1.0 / (n * np.e))
    return float(np.sqrt(sr_variance) * ((1.0 - g) * z1 + g * z2))


def deflated_sharpe_ratio(returns, n_trials: int, sr_variance: float) -> dict:
    """Deflated Sharpe Ratio: PSR with the benchmark set to the multiple-testing haircut SR0.

    ``sr_variance`` = variance of the Sharpes across the ``n_trials`` trials (caller supplies it from
    its own sweep). Returns {dsr, sr_observed, sr0, n_trials, T, skew, kurtosis}.
    """
    r = np.asarray(returns, dtype=float)
    r = r[~np.isnan(r)]
    sr0 = expected_max_sharpe(n_trials, sr_variance)
    dsr = probabilistic_sharpe_ratio(r, sr_benchmark=sr0)
    return {
        "dsr": dsr,
        "sr_observed": _per_period_sharpe(r),
        "sr0": sr0,
        "n_trials": int(n_trials),
        "T": int(r.size),
        "skew": float(skew(r, bias=False)),
        "kurtosis": float(kurtosis(r, fisher=False, bias=False)),
    }


def _col_sharpe(m: np.ndarray) -> np.ndarray:
    """Per-period Sharpe of each column; columns with zero variance -> -inf (never selected best)."""
    mu = m.mean(axis=0)
    sd = m.std(axis=0, ddof=1)
    out = np.full(m.shape[1], -np.inf)
    nz = sd > 0.0
    out[nz] = mu[nz] / sd[nz]
    return out


def pbo(returns_matrix, n_splits: int = 16) -> dict:
    """Probability of Backtest Overfitting via CSCV (Bailey et al. 2015).

    ``returns_matrix`` is (T, N): per-period returns of N trial-strategies. Split T into ``n_splits``
    contiguous blocks (even, >=4); over every C(S, S/2) in-sample/out-of-sample partition, take the
    in-sample-best strategy and record its out-of-sample logit lambda = ln(w/(1-w)), w = OOS relative
    rank / (N+1). PBO = fraction of partitions with lambda <= 0 (IS-best is below the OOS median).
    Deterministic (enumerates all partitions). Returns {pbo, logits, n_combinations, n_strategies,
    n_splits}.
    """
    m = np.asarray(returns_matrix, dtype=float)
    if m.ndim != 2:
        raise ValueError("returns_matrix must be 2-D (T, N)")
    T, N = m.shape
    s = int(n_splits)
    if s < 4 or s % 2 != 0:
        raise ValueError(f"n_splits must be even and >= 4 (got {s})")
    if N < 2:
        raise ValueError(f"need >= 2 strategies (got N={N})")
    if T < s:
        raise ValueError(f"T must be >= n_splits (got T={T}, n_splits={s})")
    blocks = np.array_split(np.arange(T), s)
    all_blocks = range(s)
    logits: list[float] = []
    for is_blocks in combinations(all_blocks, s // 2):
        is_set = set(is_blocks)
        is_rows = np.concatenate([blocks[b] for b in all_blocks if b in is_set])
        oos_rows = np.concatenate([blocks[b] for b in all_blocks if b not in is_set])
        best = int(np.argmax(_col_sharpe(m[is_rows])))
        oos_sr = _col_sharpe(m[oos_rows])
        rank = int(np.sum(oos_sr <= oos_sr[best]))  # 1 = worst .. N = best
        w = rank / (N + 1.0)
        logits.append(float(np.log(w / (1.0 - w))))
    arr = np.asarray(logits)
    return {
        "pbo": float(np.mean(arr <= 0.0)),
        "logits": arr,
        "n_combinations": int(arr.size),
        "n_strategies": int(N),
        "n_splits": s,
    }


def build_return_matrix(books: dict[str, pd.Series]) -> pd.DataFrame:
    """Align per-config book-return series on their common index into a T×N matrix (columns keep
    insertion order). Raises ValueError if <2 configs or <2 aligned rows."""
    if len(books) < 2:
        raise ValueError(f"need >=2 configs for a PBO matrix, got {len(books)}")
    m = pd.DataFrame(books).dropna()
    if len(m) < 2:
        raise ValueError(f"matrix too short after alignment: {len(m)} common rows")
    return m


def gaussian_dsr(returns, n_trials: int, sr_variance: float) -> float:
    """Deflated Sharpe with normal moments forced (skew 0, kurtosis 3): isolates the Sharpe-magnitude
    haircut from the non-normality penalty. Phi[(SR - SR0)*sqrt(T-1)/sqrt(1 + 0.5*SR^2)]."""
    r = np.asarray(returns, dtype=float)
    r = r[~np.isnan(r)]
    T = r.size
    sd = r.std(ddof=1)
    if T < 3 or sd == 0.0:
        raise ValueError(f"gaussian_dsr needs >=3 obs with non-zero variance (got T={T})")
    sr = float(r.mean() / sd)
    sr0 = expected_max_sharpe(n_trials, sr_variance)
    denom = np.sqrt(1.0 + 0.5 * sr**2)  # normal moments: g3=0, g4=3
    z = (sr - sr0) * np.sqrt(T - 1.0) / denom
    return float(norm.cdf(z))
