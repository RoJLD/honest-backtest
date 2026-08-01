"""honest-backtest — honest-inference statistics for backtests.

Deflate a Sharpe for multiple testing (DSR), estimate the probability of backtest overfitting (PBO),
compare two forecasts (Diebold-Mariano), and control the family-wise error rate under dependence
(Romano-Wolf / White Reality Check). Pin a run's provenance with a reproducibility manifest and detect
upstream data drift with fingerprint gates. Built on the honest-inference foundation (bootstrap +
multiple-testing / FWER control), which it re-exports; numpy/scipy/pandas.
"""

from honest_backtest.drift import run_drift_check, synthetic_fetcher
from honest_backtest.engine import BacktestResult, run_backtest
from honest_backtest.forecast_eval import diebold_mariano, qlike
from honest_backtest.manifest import (
    build_manifest,
    data_fingerprint,
    git_info,
    hash_config,
    package_versions,
    write_manifest,
)
from honest_backtest.metrics import (
    ann_return,
    ann_vol,
    calmar,
    max_drawdown,
    sharpe,
    sortino,
    summary,
)
from honest_backtest.multiple_testing import benjamini_hochberg, reality_check, romano_wolf
from honest_backtest.overfit import (
    build_return_matrix,
    deflated_sharpe_ratio,
    expected_max_sharpe,
    gaussian_dsr,
    pbo,
    probabilistic_sharpe_ratio,
)
from honest_backtest.resample import block_resample_idx, ci_from_bootstrap
from honest_backtest.walkforward import run_walk_forward, walk_forward_splits

__version__ = "0.4.0"

__all__ = [
    # backtest harness
    "run_backtest",
    "BacktestResult",
    "run_walk_forward",
    "walk_forward_splits",
    # metrics
    "sharpe",
    "sortino",
    "max_drawdown",
    "calmar",
    "ann_return",
    "ann_vol",
    "summary",
    # anti-overfit gates
    "probabilistic_sharpe_ratio",
    "expected_max_sharpe",
    "deflated_sharpe_ratio",
    "pbo",
    "build_return_matrix",
    "gaussian_dsr",
    # forecast comparison
    "qlike",
    "diebold_mariano",
    # multiple testing
    "romano_wolf",
    "reality_check",
    "benjamini_hochberg",
    # resampling
    "block_resample_idx",
    "ci_from_bootstrap",
    # reproducibility manifest + data-drift gate
    "data_fingerprint",
    "hash_config",
    "git_info",
    "package_versions",
    "build_manifest",
    "write_manifest",
    "run_drift_check",
    "synthetic_fetcher",
]
