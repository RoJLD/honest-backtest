"""Own backtest performance metrics (no external dependency). Annualisation is crypto-convention
(365 days/yr); ``freq`` first letter selects periods-per-year."""

from __future__ import annotations

import numpy as np
import pandas as pd

from honest_backtest.engine import BacktestResult

_PERIODS_PER_YEAR = {"D": 365, "W": 52, "M": 12}


def _ppy(freq: str) -> int:
    return _PERIODS_PER_YEAR.get(freq[0].upper(), 252)


def ann_return(returns: pd.Series, freq: str = "W") -> float:
    n = len(returns)
    if n == 0:
        return float("nan")
    total = float((1.0 + returns).prod())
    return float(total ** (_ppy(freq) / n) - 1.0) if total > 0 else float("nan")


def ann_vol(returns: pd.Series, freq: str = "W") -> float:
    if len(returns) < 2:
        return float("nan")
    return float(returns.std(ddof=1) * np.sqrt(_ppy(freq)))


def sharpe(returns: pd.Series, freq: str = "W", rf: float = 0.0) -> float:
    if len(returns) < 2:
        return float("nan")
    excess = returns - rf / _ppy(freq)
    sd = float(excess.std(ddof=1))
    if sd == 0.0 or not np.isfinite(sd) or np.isclose(sd, 0.0, atol=1e-14):
        return float("nan")
    return float(excess.mean() / sd * np.sqrt(_ppy(freq)))


def sortino(returns: pd.Series, freq: str = "W", rf: float = 0.0) -> float:
    if len(returns) < 2:
        return float("nan")
    excess = returns - rf / _ppy(freq)
    downside = excess[excess < 0.0]
    sd = float(downside.std(ddof=1)) if len(downside) > 1 else float("nan")
    if not np.isfinite(sd) or sd == 0.0:
        return float("nan")
    return float(excess.mean() / sd * np.sqrt(_ppy(freq)))


def max_drawdown(equity: pd.Series) -> float:
    if len(equity) == 0:
        return float("nan")
    peak = equity.cummax()
    return float((equity / peak - 1.0).min())


def calmar(result: BacktestResult) -> float:
    mdd = max_drawdown(result.equity)
    if not np.isfinite(mdd) or mdd == 0.0:
        return float("nan")
    return float(ann_return(result.returns, result.freq) / abs(mdd))


def summary(result: BacktestResult) -> dict:
    r = result.returns
    return {
        "ann_return": ann_return(r, result.freq),
        "ann_vol": ann_vol(r, result.freq),
        "sharpe": sharpe(r, result.freq),
        "sortino": sortino(r, result.freq),
        "max_drawdown": max_drawdown(result.equity),
        "calmar": calmar(result),
        "turnover_mean": float(result.turnover.mean()) if len(result.turnover) else float("nan"),
        "gross_exposure_mean": float(result.gross_exposure.mean()) if len(result.gross_exposure) else float("nan"),
        "net_exposure_mean": float(result.net_exposure.mean()) if len(result.net_exposure) else float("nan"),
        "hit_rate": float((r > 0).mean()) if len(r) else float("nan"),
        "n_periods": int(len(r)),
    }
