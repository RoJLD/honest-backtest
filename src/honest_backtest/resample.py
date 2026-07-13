"""Moving-block bootstrap index resampling + a percentile confidence interval helper.

Both numpy-pure; used by multiple_testing.reality_check and available for block-bootstrap CIs.
"""

from __future__ import annotations

import numpy as np


def block_resample_idx(n: int, block_len: int, rng: np.random.Generator) -> np.ndarray:
    n_blocks = int(np.ceil(n / block_len))
    offsets = np.arange(block_len)
    starts = rng.integers(0, n - block_len + 1, size=n_blocks)
    return (starts[:, None] + offsets[None, :]).ravel()[:n]


def ci_from_bootstrap(boot: np.ndarray) -> tuple[float, float]:
    if np.all(np.isnan(boot)):
        return float("nan"), float("nan")
    return float(np.nanpercentile(boot, 2.5)), float(np.nanpercentile(boot, 97.5))
