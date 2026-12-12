"""Isotonic calibration + split-conformal abstention (REQUIREMENTS.md §8.8)."""

from __future__ import annotations

import math

import numpy as np


def fit_isotonic(p_raw, y_cal):
    from sklearn.isotonic import IsotonicRegression
    iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
    iso.fit(np.asarray(p_raw, float), np.asarray(y_cal, float))
    return iso


def ece(p, y, bins: int = 10) -> float:
    """10-bin expected calibration error (gate: < 0.05)."""
    p = np.asarray(p, float)
    y = np.asarray(y, float)
    edges = np.linspace(0, 1, bins + 1)
    ids = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    total = 0.0
    for b in range(bins):
        mask = ids == b
        if mask.any():
            total += mask.mean() * abs(p[mask].mean() - y[mask].mean())
    return float(total)


def conformal_quantile(p_cal, y_cal, eps: float) -> float:
    """q = ceil((n+1)(1-eps))/n empirical quantile of alpha_i = 1 - p(true class)."""
    p = np.asarray(p_cal, float)
    y = np.asarray(y_cal, float)
    alpha = np.where(y == 1, 1.0 - p, p)
    n = len(alpha)
    if n == 0:
        return 0.0
    k = min(n, math.ceil((n + 1) * (1 - eps)))
    return float(np.sort(alpha)[k - 1])


def allow_bet(p_hat: float, q_hat: float) -> bool:
    """Allowed only if the conformal set holds just 'success': 1 - p_hat <= q_hat.

    CAVEAT: split-conformal guarantees marginal coverage of the set, not that
    <= eps of *allowed* bets lose. If q_hat is large (weak model) this gate is
    nearly always open; the edge-margin gate (p_hat > p*) does the real work."""
    return (1.0 - p_hat) <= q_hat
