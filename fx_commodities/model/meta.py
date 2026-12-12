"""Meta-labeling (REQUIREMENTS.md §8.7): which way (primary) vs whether to bet."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .labeling import triple_barrier_labels
from .train import train_primary


def primary_events(bars: pd.DataFrame, p_up: pd.Series, delta: float,
                   l0_cross: pd.Series) -> pd.DataFrame:
    """Events where |p_up-0.5| >= delta (source L1) or the DEMA baseline
    crosses (source L0, direction from the cross: +1/-1). L0 wins ties.

    Returns frame indexed by bars.index subset: direction (+1/-1), source
    ("L0"/"L1"), pos (row position)."""
    p = p_up.reindex(bars.index).to_numpy(float)
    cross = l0_cross.reindex(bars.index).fillna(0).to_numpy(float)
    l1 = np.isfinite(p) & (np.abs(p - 0.5) >= delta)
    l0 = cross != 0
    direction = np.where(l0, np.sign(cross), np.sign(p - 0.5))
    source = np.where(l0, "L0", "L1")
    mask = (l0 | l1) & (direction != 0)
    return pd.DataFrame({"direction": direction[mask].astype(int), "source": source[mask],
                         "pos": np.flatnonzero(mask)}, index=bars.index[mask])


def _mirror(bars: pd.DataFrame) -> pd.DataFrame:
    m = bars.copy()
    m["high"], m["low"], m["close"] = -bars["low"], -bars["high"], -bars["close"]
    return m


def meta_labels(bars: pd.DataFrame, atr: pd.Series, events: pd.DataFrame,
                pt: float, sl: float, max_hold: int) -> pd.DataFrame:
    """m_t = 1 if the profit target is hit first in the event's direction.
    Returns frame indexed like events: m (float, NaN if unlabeled), t_touch."""
    long_l = triple_barrier_labels(bars, atr, pt, sl, max_hold)
    short_l = triple_barrier_labels(_mirror(bars), atr, pt, sl, max_hold)
    pos = events["pos"].to_numpy()
    is_long = (events["direction"].to_numpy() > 0)
    y = np.where(is_long, long_l["y"].to_numpy()[pos], short_l["y"].to_numpy()[pos])
    tt = np.where(is_long, long_l["t_touch"].to_numpy()[pos], short_l["t_touch"].to_numpy()[pos])
    m = np.where(np.isnan(y), np.nan, (y == 1).astype(float))
    return pd.DataFrame({"m": m, "t_touch": tt}, index=events.index)


def meta_features(X_events: pd.DataFrame, p_up: pd.Series, events: pd.DataFrame) -> pd.DataFrame:
    """Full row features + p_up, |p_up-0.5|, direction, source flag."""
    out = X_events.copy()
    p = p_up.reindex(events.index)
    out["p_up"] = p.to_numpy()
    out["p_conf"] = (p - 0.5).abs().to_numpy()
    out["direction"] = events["direction"].to_numpy()
    out["source_l0"] = (events["source"] == "L0").astype(int).to_numpy()
    return out


def train_meta(X_events: pd.DataFrame, m: pd.Series, w, params: dict | None = None):
    """Second LightGBM on event rows predicting P(m=1)."""
    p = {"min_child_samples": 20, **(params or {})}
    return train_primary(X_events, m.astype(int), w, p)
