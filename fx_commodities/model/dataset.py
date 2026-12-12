"""Dataset assembly + leakage controls (REQUIREMENTS.md §8.5).

Overlapping triple-barrier labels are not i.i.d.: weight by average
uniqueness, and cross-validate with purging + embargo.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def average_uniqueness(t_start: np.ndarray, t_touch: np.ndarray) -> np.ndarray:
    """u_i = mean over bars in [t_i, t_touch_i] of 1/(#labels open at that bar)."""
    t_start = np.asarray(t_start, int)
    t_touch = np.asarray(t_touch, int)
    if len(t_start) == 0:
        return np.array([])
    hi = int(t_touch.max()) + 2
    diff = np.zeros(hi + 1)
    np.add.at(diff, t_start, 1)
    np.add.at(diff, t_touch + 1, -1)
    conc = np.cumsum(diff)[:hi]
    inv = np.where(conc > 0, 1.0 / np.maximum(conc, 1), 0.0)
    cs = np.concatenate([[0.0], np.cumsum(inv)])
    return (cs[t_touch + 1] - cs[t_start]) / (t_touch - t_start + 1)


def time_decay_weights(n: int, floor: float = 0.5) -> np.ndarray:
    """Linear 'floor' (oldest) -> 1.0 (newest)."""
    if n <= 1:
        return np.ones(n)
    return np.linspace(floor, 1.0, n)


def purged_kfold_indices(n: int, t_touch: np.ndarray, n_splits: int = 5,
                         embargo_pct: float = 0.01) -> list[tuple[np.ndarray, np.ndarray]]:
    """Contiguous test folds over sample positions 0..n-1 (samples are in time
    order; sample i's label window is [i, t_touch[i]]).

    Train sample i is dropped if its window overlaps the test block's window
    [test_lo, max(t_touch[test])], and the `int(n*embargo_pct)` samples after
    the test block are embargoed."""
    t_touch = np.asarray(t_touch, int)
    idx = np.arange(n)
    embargo = int(n * embargo_pct)
    out = []
    for test in np.array_split(idx, n_splits):
        if len(test) == 0:
            continue
        lo, hi = int(test[0]), int(test[-1])
        test_end = max(int(t_touch[test].max()), hi)
        overlaps = (idx <= test_end) & (t_touch >= lo)   # window intersects test window
        embargoed = (idx > hi) & (idx <= hi + embargo)
        train = idx[~(overlaps | embargoed)]
        out.append((train, test))
    return out


def build_dataset(features: pd.DataFrame, labels: pd.DataFrame,
                  tier_columns: list[str]):
    """Align features with labels, drop NaN rows (no imputation), compute weights.

    `labels` needs y and t_touch (bar positions relative to `features` rows).
    Returns (X, y_binary, w, meta); y_binary = (y == +1). meta holds the
    original row position `t0`, `t_touch`, and y (ternary)."""
    cols = list(tier_columns)
    pos = np.arange(len(features))
    df = features[cols].copy()
    df["_y"] = labels["y"].to_numpy()
    df["_tt"] = labels["t_touch"].to_numpy()
    df["_pos"] = pos
    df = df.dropna(subset=cols + ["_y"])
    df = df[df["_tt"] >= df["_pos"]]
    u = average_uniqueness(df["_pos"].to_numpy(), df["_tt"].to_numpy())
    w = u * time_decay_weights(len(df))
    X = df[cols]
    y = (df["_y"] == 1).astype(int)
    meta = pd.DataFrame({"t0": df["_pos"].to_numpy(), "t_touch": df["_tt"].to_numpy(),
                         "y3": df["_y"].to_numpy()}, index=df.index)
    return X, y, pd.Series(w, index=df.index), meta
