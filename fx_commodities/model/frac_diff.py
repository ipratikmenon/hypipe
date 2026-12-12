"""Fixed-width-window fractional differentiation (REQUIREMENTS.md §8.4).

Keeps memory (levels) while making the series stationary. Weights:
w_0 = 1, w_k = -w_{k-1} * (d - k + 1) / k, truncated at |w_k| < tol.
Each output uses only X_t ... X_{t-K} (no lookahead).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

D_GRID = tuple(round(0.1 * i, 1) for i in range(1, 11))


def ffd_weights(d: float, tol: float = 1e-4, max_len: int = 10_000) -> np.ndarray:
    """Weights [w_0, w_1, ...] ordered from lag 0 outward."""
    w = [1.0]
    k = 1
    while k < max_len:
        nxt = -w[-1] * (d - k + 1) / k
        if abs(nxt) < tol:
            break
        w.append(nxt)
        k += 1
    return np.asarray(w)


def frac_diff(series: pd.Series, d: float, tol: float = 1e-4) -> pd.Series:
    """FFD of `series`. The first len(w)-1 outputs are NaN (never imputed)."""
    w = ffd_weights(d, tol)
    width = len(w)
    x = series.to_numpy(float)
    out = np.full(len(x), np.nan)
    if len(x) >= width:
        # window ending at t: x[t-width+1 .. t]; dot with reversed weights
        win = np.lib.stride_tricks.sliding_window_view(x, width)
        out[width - 1:] = win @ w[::-1]
    return pd.Series(out, index=series.index, name=series.name)


def select_d(series: pd.Series, alpha: float = 0.05,
             grid: tuple = D_GRID, tol: float = 1e-4) -> float:
    """Smallest d in `grid` whose FFD output passes ADF at 1-alpha.
    Falls back to the largest d if none pass."""
    from statsmodels.tsa.stattools import adfuller
    for d in grid:
        fd = frac_diff(series, d, tol).dropna()
        if len(fd) < 30:
            continue
        if adfuller(fd.to_numpy(), maxlag=1, regression="c", autolag=None)[1] < alpha:
            return float(d)
    return float(grid[-1])


def ffd_features(close: pd.Series, d: float, z_window: int = 200) -> pd.DataFrame:
    """ffd_price (on log price) and its rolling z-score (backward-looking)."""
    ffd = frac_diff(np.log(close), d)
    mu = ffd.rolling(z_window, min_periods=z_window // 2).mean()
    sd = ffd.rolling(z_window, min_periods=z_window // 2).std()
    return pd.DataFrame({"ffd_price": ffd, "ffd_price_z": (ffd - mu) / sd})
