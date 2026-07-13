"""honest-backtest — honest-inference statistics for backtests.

Deflate a Sharpe for multiple testing (DSR), estimate the probability of backtest overfitting (PBO),
compare two forecasts (Diebold-Mariano), and control the family-wise error rate under dependence
(Romano-Wolf / White Reality Check). numpy/scipy/pandas-pure, no other dependencies.
"""

from honest_backtest.forecast_eval import diebold_mariano, qlike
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

__version__ = "0.1.0"

__all__ = [
    "probabilistic_sharpe_ratio",
    "expected_max_sharpe",
    "deflated_sharpe_ratio",
    "pbo",
    "build_return_matrix",
    "gaussian_dsr",
    "qlike",
    "diebold_mariano",
    "romano_wolf",
    "reality_check",
    "benjamini_hochberg",
    "block_resample_idx",
    "ci_from_bootstrap",
]
