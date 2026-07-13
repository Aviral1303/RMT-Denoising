"""Rolling minimum-variance backtest: sample vs. RMT-clipped covariance."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .denoise import clip_covariance, condition_number

TRADING_DAYS = 252


def min_var_weights(cov: np.ndarray) -> np.ndarray:
    """Unconstrained minimum-variance weights w = C^-1 1 / (1' C^-1 1).

    Uses the pseudo-inverse so the (near-)singular sample covariance in the
    N ~ T regime still yields a well-defined portfolio.
    """
    n = cov.shape[0]
    ones = np.ones(n)
    w = np.linalg.pinv(cov, rcond=1e-10) @ ones
    return w / w.sum()


def run_backtest(
    returns: pd.DataFrame,
    oos_days: int = 1200,
    est_window: int = 504,
    rebalance_every: int = 21,
) -> dict:
    """Walk-forward min-variance backtest over the last `oos_days` days.

    At each rebalance the covariance is estimated on the trailing
    `est_window` days two ways — raw sample and RMT eigenvalue-clipped —
    and each portfolio is held until the next rebalance. An equal-weight
    portfolio is included as a reference.
    """
    R = returns.to_numpy()
    T, N = R.shape
    start = T - oos_days
    if start < est_window:
        raise ValueError("not enough history for the estimation window")

    daily = {"sample": [], "clipped": [], "equal": []}
    cond_sample, cond_clipped, n_signal = [], [], []
    idx = []

    for t in range(start, T, rebalance_every):
        est = R[t - est_window : t]
        hold = slice(t, min(t + rebalance_every, T))
        cov_s = np.cov(est, rowvar=False)
        res = clip_covariance(est)
        w_s = min_var_weights(cov_s)
        w_c = min_var_weights(res.cov)
        w_e = np.full(N, 1.0 / N)

        daily["sample"].append(R[hold] @ w_s)
        daily["clipped"].append(R[hold] @ w_c)
        daily["equal"].append(R[hold] @ w_e)
        cond_sample.append(condition_number(cov_s))
        cond_clipped.append(condition_number(res.cov))
        n_signal.append(res.n_signal)
        idx.append(returns.index[hold])

    dates = idx[0].append(idx[1:])
    series = {k: pd.Series(np.concatenate(v), index=dates) for k, v in daily.items()}
    return {
        "returns": pd.DataFrame(series),
        "cond_sample": np.array(cond_sample),
        "cond_clipped": np.array(cond_clipped),
        "n_signal": np.array(n_signal),
    }


def performance(rets: pd.Series) -> dict:
    ann_ret = rets.mean() * TRADING_DAYS
    ann_vol = rets.std(ddof=1) * np.sqrt(TRADING_DAYS)
    nav = (1 + rets).cumprod()
    dd = (nav / nav.cummax() - 1).min()
    return {
        "ann_return": float(ann_ret),
        "ann_vol": float(ann_vol),
        "sharpe": float(ann_ret / ann_vol),
        "max_drawdown": float(dd),
    }
