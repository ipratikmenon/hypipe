"""Research prediction panel backend: P(+1 sigma barrier before -1 sigma within H minutes), long and
short, with per-feature explanations (LightGBM pred_contrib, summed per feature group).

This is a DECISION AID, not a validated signal: G-010..G-012 found no edge that survives costs.
Guards:
  - models are trained on the dev range only (train_end <= 2026-07-31);
  - predictions for timestamps inside the sealed holdout (>= 2026-08-01) are refused;
  - every response carries the dev-measured numbers a reader needs to weigh it.
Contributions are in raw model log-odds BEFORE isotonic calibration, so use them for ranking
reasons, not for arithmetic on the displayed probability.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from .book_frame import GROUPS, barrier_labels, build_frame, feature_cols

HOLDOUT_START = date(2026, 8, 1)


class SealedHoldout(Exception):
    """The requested time is inside the sealed holdout window."""


@dataclass
class PanelSpec:
    symbol: str = "BTCUSDT"
    horizon: int = 240
    tp_sigma: float = 1.0
    sl_sigma: float = 1.0
    extra: bool = True
    train_end: date = date(2026, 7, 31)
    train_months: int = 6
    tag: str = ""                      # e.g. "fwd" for the frozen forward-test model

    @property
    def name(self) -> str:
        return f"panel_{self.symbol}_B{self.horizon}" + (f"_{self.tag}" if self.tag else "")


def _model_path(data_root, spec: PanelSpec) -> Path:
    return Path(data_root) / "_models" / f"{spec.name}.joblib"


def train_panel(data_root, spec: PanelSpec = PanelSpec(), sample_every: int = 5,
                holdout_spent: bool = False) -> dict:
    import joblib
    import lightgbm as lgb
    from sklearn.isotonic import IsotonicRegression
    from ..backtest.run_g010 import LGB

    if spec.train_end >= HOLDOUT_START and not holdout_spent:
        raise SealedHoldout("training data would reach into the sealed holdout")
    d0 = (pd.Timestamp(spec.train_end) - pd.DateOffset(months=spec.train_months)).date()
    f = build_frame(data_root, spec.symbol, d0, spec.train_end, extra=spec.extra)
    cols = feature_cols(f)
    X = f[cols].astype("float32")
    art = {"spec": spec.__dict__, "cols": cols, "models": {}, "trained": datetime.now(timezone.utc).isoformat()}
    for s in (1, -1):
        lab = barrier_labels(f, spec.horizon, spec.tp_sigma, spec.sl_sigma, s)
        ok = lab["valid"].to_numpy() & (np.arange(len(f)) % sample_every == 0)
        # embargo: drop the last H minutes so labels never look past train_end
        ok[len(f) - spec.horizon:] = False
        idx = np.flatnonzero(ok)
        y = (lab["outcome"].to_numpy() == 1).astype(int)
        cut = idx[int(len(idx) * 0.8)]
        fit_i, cal_i = idx[idx < cut], idx[idx >= cut]
        m = lgb.LGBMClassifier(random_state=0, **LGB).fit(X.iloc[fit_i], y[fit_i])
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(
            m.predict_proba(X.iloc[cal_i])[:, 1], y[cal_i])
        art["models"][s] = {"booster": m.booster_, "iso": iso, "base_rate": float(y[idx].mean())}
    p = _model_path(data_root, spec)
    p.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(art, p)
    return art


def load_panel(data_root, spec: PanelSpec = PanelSpec()) -> dict | None:
    import joblib
    p = _model_path(data_root, spec)
    return joblib.load(p) if p.exists() else None


def group_sums(contrib: dict[str, float]) -> dict[str, float]:
    out = {name: 0.0 for name in GROUPS.values()}
    for c, v in contrib.items():
        for pre, name in GROUPS.items():
            if c.startswith(pre):
                out[name] += v
    return out


def predict_at(data_root, art: dict, ts_ms: int, top_n: int = 5) -> dict:
    """Prediction made at the CLOSE of the 1-minute bar opening at ts_ms (entry would be next open)."""
    spec = PanelSpec(**{**art["spec"], "train_end": date.fromisoformat(str(art["spec"]["train_end"]))})
    when = datetime.fromtimestamp(ts_ms / 1000, tz=timezone.utc)
    if when.date() >= HOLDOUT_START:
        raise SealedHoldout(f"{when:%Y-%m-%d} is inside the sealed holdout (>= {HOLDOUT_START})")
    d1 = when.date()
    f = build_frame(data_root, spec.symbol, d1 - timedelta(days=4), d1, extra=spec.extra)
    f = f[f["ts_ms"] <= ts_ms].reset_index(drop=True)          # nothing after the decision bar
    if f.empty or int(f["ts_ms"].iloc[-1]) != int(ts_ms):
        raise KeyError("no 1-minute bar cached at that time")
    X = f[art["cols"]].astype("float32").iloc[[-1]]
    sig = barrier_labels(f, spec.horizon, spec.tp_sigma, spec.sl_sigma, 1)["sigma"].iloc[-1]
    close = float(f["close"].iloc[-1])
    out = {"symbol": spec.symbol, "ts_ms": int(ts_ms), "horizon_min": spec.horizon, "close": close,
           "sigma_bps": None if not np.isfinite(sig) else float(sig * 1e4), "sides": {}}
    for s, key in ((1, "long"), (-1, "short")):
        mdl = art["models"][s]
        raw = float(mdl["booster"].predict(X)[0])
        p = float(mdl["iso"].predict([raw])[0])
        contrib = mdl["booster"].predict(X, pred_contrib=True)[0]
        c = dict(zip(art["cols"], map(float, contrib[:-1])))
        top = sorted(c.items(), key=lambda kv: -abs(kv[1]))[:top_n]
        out["sides"][key] = {
            "p_target_first": p, "base_rate": mdl["base_rate"], "lift": p - mdl["base_rate"],
            "groups": group_sums(c),
            "top": [{"feature": k, "contrib": v, "value": float(X[k].iloc[0]) if np.isfinite(X[k].iloc[0]) else None}
                    for k, v in top],
            "tp": None if not np.isfinite(sig) else close * float(np.exp(s * spec.tp_sigma * sig)),
            "sl": None if not np.isfinite(sig) else close * float(np.exp(-s * spec.sl_sigma * sig))}
    long_p, short_p = out["sides"]["long"]["p_target_first"], out["sides"]["short"]["p_target_first"]
    lead = "long" if long_p >= short_p else "short"
    out["lean"] = lead
    d0 = (pd.Timestamp(spec.train_end) - pd.DateOffset(months=spec.train_months)).date()
    out["in_sample"] = bool(d0 <= when.date() <= spec.train_end)   # model saw this period: probabilities flattered
    out["confidence"] = max(long_p, short_p)
    out["caveat"] = ("Research aid. G-010..G-012 found no edge that survives costs; dev-set gross edge was "
                     "<= ~5 bps/trade against 4-7 bps of fees. Probabilities are calibrated on dev, not validated.")
    return out


def main() -> None:
    import argparse
    import json
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--symbol", default="BTCUSDT")
    ap.add_argument("--at", help="ISO time of the 1m bar open to explain, e.g. 2026-07-30T12:00")
    a = ap.parse_args()
    from ..config import load_settings
    root = load_settings().data_root
    spec = PanelSpec(symbol=a.symbol)
    if a.train:
        art = train_panel(root, spec)
        print("trained", {k: round(v["base_rate"], 3) for k, v in art["models"].items()})
    if a.at:
        art = load_panel(root, spec)
        ts = int(pd.Timestamp(a.at, tz="UTC").timestamp() * 1000)
        print(json.dumps(predict_at(root, art, ts), indent=2))


if __name__ == "__main__":
    main()
