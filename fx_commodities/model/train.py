"""Primary direction model (REQUIREMENTS.md §8.6).

LightGBM estimating P(y=+1). Its probability is a candidate generator, not
traded directly (see meta.py). Hyperparameters are frozen after the first
walk-forward window.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_LGBM = dict(
    objective="binary", num_leaves=31, max_depth=6, learning_rate=0.05,
    n_estimators=400, min_child_samples=100, subsample=0.8, subsample_freq=1,
    colsample_bytree=0.8, random_state=7, verbose=-1,
)
GAIN_ALERT_FRAC = 0.40


def train_primary(X: pd.DataFrame, y: pd.Series, w: pd.Series | np.ndarray,
                  params: dict | None = None):
    """Fit a LightGBM classifier. scale_pos_weight balances +1 vs rest."""
    import lightgbm as lgb
    p = {**DEFAULT_LGBM, **(params or {})}
    pos = float(np.sum(y == 1))
    neg = float(len(y) - pos)
    if "scale_pos_weight" not in p and pos > 0:
        p["scale_pos_weight"] = neg / pos
    model = lgb.LGBMClassifier(**p)
    model.fit(X, y, sample_weight=np.asarray(w))
    return model


def feature_gain_report(model) -> pd.DataFrame:
    """Gain share per feature; `alert` flags >40% single-feature dominance
    (leakage smell)."""
    gain = model.booster_.feature_importance(importance_type="gain").astype(float)
    total = gain.sum()
    share = gain / total if total > 0 else gain
    df = pd.DataFrame({"feature": model.booster_.feature_name(), "gain_share": share})
    df["alert"] = df["gain_share"] > GAIN_ALERT_FRAC
    return df.sort_values("gain_share", ascending=False).reset_index(drop=True)


def save_model(model, calibrator, meta: dict, path: Path) -> None:
    """Persist model + calibrator + metrics.json under `path`."""
    import joblib
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path / "model.joblib")
    joblib.dump(calibrator, path / "calibrator.joblib")
    (path / "metrics.json").write_text(json.dumps(meta, indent=2, default=str))


def load_model(path: Path):
    import joblib
    path = Path(path)
    return (joblib.load(path / "model.joblib"), joblib.load(path / "calibrator.joblib"),
            json.loads((path / "metrics.json").read_text()))
