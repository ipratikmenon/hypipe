"""Live drift monitoring (REQUIREMENTS.md §8.10): PSI, KS, conformal hit-rate."""

from __future__ import annotations

import numpy as np
import pandas as pd


def psi(expected, actual, bins: int = 10) -> float:
    """PSI = sum (p_i - q_i) ln(p_i/q_i) over quantile bins of `expected`."""
    e = np.asarray(expected, float)
    a = np.asarray(actual, float)
    e, a = e[np.isfinite(e)], a[np.isfinite(a)]
    if len(e) < bins or len(a) == 0:
        return float("nan")
    edges = np.unique(np.quantile(e, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    p = np.histogram(e, edges)[0] / len(e)
    q = np.histogram(a, edges)[0] / len(a)
    p, q = np.maximum(p, 1e-4), np.maximum(q, 1e-4)
    return float(np.sum((q - p) * np.log(q / p)))


def ks_pvalue(a, b) -> float:
    from scipy.stats import ks_2samp
    return float(ks_2samp(np.asarray(a, float), np.asarray(b, float)).pvalue)


class DriftMonitor:
    OK, WARN, BLOCK = "OK", "WARN", "BLOCK"

    def __init__(self, train_features: pd.DataFrame, cal_probs=None, eps: float = 0.2,
                 psi_thresh: float = 0.25, warn_n: int = 3, block_n: int = 6,
                 ks_alpha: float = 0.01, hit_window: int = 50):
        self.train = train_features
        self.cal_probs = None if cal_probs is None else np.asarray(cal_probs, float)
        self.eps, self.psi_thresh = eps, psi_thresh
        self.warn_n, self.block_n = warn_n, block_n
        self.ks_alpha, self.hit_window = ks_alpha, hit_window

    def evaluate(self, live_features: pd.DataFrame, live_probs=None,
                 allowed_outcomes=None) -> dict:
        """allowed_outcomes: 1/0 results of the most recent allowed bets."""
        psis = {c: psi(self.train[c], live_features[c])
                for c in self.train.columns if c in live_features.columns}
        n_drift = sum(1 for v in psis.values() if np.isfinite(v) and v > self.psi_thresh)
        level = self.BLOCK if n_drift >= self.block_n else \
            self.WARN if n_drift >= self.warn_n else self.OK
        reasons = [f"psi>{self.psi_thresh} on {n_drift} features"] if n_drift >= self.warn_n else []
        ks_p = None
        if self.cal_probs is not None and live_probs is not None and len(live_probs) > 5:
            ks_p = ks_pvalue(self.cal_probs, live_probs)
            if ks_p < self.ks_alpha:
                level = self._escalate(level)
                reasons.append(f"KS p={ks_p:.4f}: calibration stale")
        hit_err = None
        if allowed_outcomes is not None and len(allowed_outcomes) >= self.hit_window:
            recent = np.asarray(allowed_outcomes, float)[-self.hit_window:]
            hit_err = float(1 - recent.mean())
            if hit_err > self.eps + 0.10:
                level = self.BLOCK
                reasons.append(f"realized error {hit_err:.2f} > eps+0.10")
        return {"level": level, "n_psi_drift": n_drift, "psi": psis,
                "ks_p": ks_p, "realized_error": hit_err, "reasons": reasons}

    def _escalate(self, level: str) -> str:
        return self.BLOCK if level == self.WARN else self.WARN if level == self.OK else level
