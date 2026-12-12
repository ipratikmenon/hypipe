"""Kalman local-linear-trend filter (REQUIREMENTS.md §8.9). State [level, velocity]."""

from __future__ import annotations

import numpy as np
import pandas as pd


def kalman_trend(close: pd.Series, q: float = 1e-5, r: float = 1e-2,
                 z_window: int = 200) -> pd.DataFrame:
    """Causal filter -> kf_level, kf_velocity, kf_velocity_z (backward z-score)."""
    z = close.to_numpy(float)
    n = len(z)
    F = np.array([[1.0, 1.0], [0.0, 1.0]])
    H = np.array([[1.0, 0.0]])
    Q = np.diag([q, q])
    R = np.array([[r]])
    level = np.full(n, np.nan)
    vel = np.full(n, np.nan)
    if n:
        x = np.array([z[0], 0.0])
        P = np.eye(2)
        for t in range(n):
            if t > 0:
                x = F @ x
                P = F @ P @ F.T + Q
            if np.isfinite(z[t]):
                S = H @ P @ H.T + R
                K = P @ H.T @ np.linalg.inv(S)
                x = x + (K @ (z[t] - H @ x)).ravel()
                P = (np.eye(2) - K @ H) @ P
            level[t], vel[t] = x[0], x[1]
    v = pd.Series(vel, index=close.index)
    mu = v.rolling(z_window, min_periods=z_window // 2).mean()
    sd = v.rolling(z_window, min_periods=z_window // 2).std()
    return pd.DataFrame({"kf_level": level, "kf_velocity": vel,
                         "kf_velocity_z": (v - mu) / sd}, index=close.index)
