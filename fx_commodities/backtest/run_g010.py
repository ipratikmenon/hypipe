"""G-010 go/no-go: can any confidence threshold reach >= 85% win rate with positive expectancy?

Walk-forward by calendar month on the DEV range only. For each (design, horizon, direction):
LightGBM trained on the prior `train_months` (every `sample_every`-th minute, 1-day embargo before
the test month), isotonic calibration fit on the last 20% of that window, predictions for every
minute of the test month. Then, per confidence threshold, a one-position-at-a-time simulation
takes the more confident side when it clears the threshold and reports:
win rate (TP first), base rate, trades, coverage, and net expectancy in bps under taker and
maker-fee pricing.

    python -m fx_commodities.backtest.run_g010 evolve/grids/G-010.json
"""

from __future__ import annotations

import argparse
import json
import logging
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from ..model.book_frame import GROUPS, barrier_labels, build_frame, feature_cols

log = logging.getLogger(__name__)
LGB = dict(n_estimators=300, learning_rate=0.03, num_leaves=31, min_child_samples=200,
           subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0, verbose=-1)


def month_starts(d0: date, d1: date) -> list[pd.Timestamp]:
    return list(pd.date_range(pd.Timestamp(d0, tz="UTC").normalize().replace(day=1),
                              pd.Timestamp(d1, tz="UTC"), freq="MS"))


def fit_predict(X: pd.DataFrame, y: np.ndarray, tr: np.ndarray, te: np.ndarray, seed: int = 0):
    import lightgbm as lgb
    from sklearn.isotonic import IsotonicRegression
    idx = np.flatnonzero(tr)
    cut = idx[int(len(idx) * 0.8)]
    fit_i, cal_i = idx[idx < cut], idx[idx >= cut]
    if len(fit_i) < 2000 or len(cal_i) < 500 or y[fit_i].min() == y[fit_i].max():
        return None, None
    m = lgb.LGBMClassifier(random_state=seed, **LGB).fit(X.iloc[fit_i], y[fit_i])
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(
        m.predict_proba(X.iloc[cal_i])[:, 1], y[cal_i])
    p = np.full(len(X), np.nan)
    te_i = np.flatnonzero(te)
    p[te_i] = iso.predict(m.predict_proba(X.iloc[te_i])[:, 1])
    gain = pd.Series(m.booster_.feature_importance("gain"), index=X.columns)
    return p, gain


def simulate(p_long, p_short, lab_long, lab_short, thr: float, costs: dict) -> pd.DataFrame:
    n = len(p_long)
    best = np.fmax(np.nan_to_num(p_long, nan=-1), np.nan_to_num(p_short, nan=-1))
    cand = np.flatnonzero(best >= thr)
    rows, free = [], -1
    for t in cand:
        if t <= free:
            continue
        long = np.nan_to_num(p_long[t], nan=-1) >= np.nan_to_num(p_short[t], nan=-1)
        lab = lab_long if long else lab_short
        if not lab["valid"][t]:
            continue
        d = 1.0 if long else -1.0
        e, x, o = lab["entry"][t], lab["exit"][t], lab["outcome"][t]
        gross = d * (x - e) / e * 1e4
        taker = gross - 2 * (costs["taker_bps"] + costs["slip_bps"])
        maker = gross - costs["maker_bps"] - (costs["maker_bps"] if o == 1 else costs["taker_bps"] + costs["slip_bps"])
        rows.append((t, d, o, gross, taker, maker, (e - lab["sl"][t]) * d / e * 1e4))
        free = t + 1 + int(lab["exit_k"][t])
    return pd.DataFrame(rows, columns=["t", "dir", "outcome", "gross_bps", "taker_bps", "maker_bps", "risk_bps"])


def walk_forward(f, X, ts, months, labs, H: int, sym: dict, spec: dict):
    """Monthly walk-forward predictions for both directions; returns (preds, gains)."""
    preds = {s: np.full(len(f), np.nan) for s in (1, -1)}
    gains = []
    for m in months:
        m_end = m + pd.offsets.MonthBegin(1)
        tr_lo = m - pd.DateOffset(months=sym["train_months"])
        tr_hi = m - pd.Timedelta(days=1) - pd.Timedelta(minutes=H)        # embargo + label overlap
        tr = (ts >= tr_lo) & (ts < tr_hi) & (np.arange(len(f)) % spec["sample_every"] == 0)
        te = (ts >= m) & (ts < m_end)
        for s in (1, -1):
            ok = labs[s]["valid"].to_numpy()
            y = (labs[s]["outcome"].to_numpy() == 1).astype(int)
            p, g = fit_predict(X, y, tr.to_numpy() & ok, te.to_numpy() & ok, seed=len(gains))
            if p is not None:
                te_i = np.flatnonzero(te.to_numpy())
                preds[s][te_i] = p[te_i]
                gains.append(g)
    return preds, gains


def run_symbol(cfg, spec: dict, sym: dict) -> dict:
    d0, d1 = date.fromisoformat(sym["dev_start"]), date.fromisoformat(sym["dev_end"])
    f = build_frame(cfg.data_root, sym["symbol"], d0, d1, extra=spec.get("extra", False))
    cols = feature_cols(f)
    X = f[cols].astype("float32")
    ts = pd.to_datetime(f["ts_ms"], unit="ms", utc=True)
    months = month_starts(d0, d1)[sym["train_months"]:]
    out = {"symbol": sym["symbol"], "n_minutes": len(f), "features": cols, "cells": []}
    for dname, dz in spec["designs"].items():
        for H in spec["horizons"]:
            labs = {s: barrier_labels(f, H, dz["tp_sigma"], dz["sl_sigma"], s) for s in (1, -1)}
            labs_np = {s: {k: v.to_numpy() for k, v in labs[s].items()} for s in (1, -1)}
            preds, gains = walk_forward(f, X, ts, months, labs, H, sym, spec)
            scored = np.isfinite(preds[1]) | np.isfinite(preds[-1])
            base = {s: float((labs[s]["outcome"].to_numpy()[scored & labs[s]["valid"].to_numpy()] == 1).mean())
                    for s in (1, -1)}
            curve = []
            for thr in spec["thresholds"]:
                tr_df = simulate(preds[1], preds[-1], labs_np[1], labs_np[-1], thr, spec["costs"])
                n = len(tr_df)
                curve.append({"thr": thr, "trades": n,
                              "coverage": float(n * H / max(scored.sum(), 1)),
                              "win_rate": float((tr_df["outcome"] == 1).mean()) if n else None,
                              "gross_bps": float(tr_df["gross_bps"].mean()) if n else None,
                              "taker_bps": float(tr_df["taker_bps"].mean()) if n else None,
                              "maker_bps": float(tr_df["maker_bps"].mean()) if n else None,
                              "risk_bps": float(tr_df["risk_bps"].median()) if n else None,
                              "worst_streak": int(_worst_streak(tr_df["outcome"].to_numpy())) if n else 0})
            g = pd.concat(gains, axis=1).mean(axis=1) if gains else pd.Series(dtype=float)
            by_group = {name: float(g[[c for c in g.index if c.startswith(pre)]].sum() / max(g.sum(), EPS_))
                        for pre, name in GROUPS.items()} if len(g) else {}
            passing = [c for c in curve if c["trades"] >= spec["gate"]["min_trades"]
                       and (c["win_rate"] or 0) >= spec["gate"]["min_win_rate"] and (c["maker_bps"] or -1) > 0]
            cell = {"cell_id": f"{spec['id']}/{sym['symbol']}/{dname}/{H}m", "design": dname, "horizon": H,
                    "base_rate": base, "curve": curve, "passes": bool(passing),
                    "best_passing": max(passing, key=lambda c: c["maker_bps"]) if passing else None,
                    "top_features": g.sort_values(ascending=False).head(10).round(1).to_dict(),
                    "gain_share_by_group": by_group}
            log.info("%s base L/S %.2f/%.2f passes=%s", cell["cell_id"], base[1], base[-1], cell["passes"])
            out["cells"].append(cell)
    return out


EPS_ = 1e-12


def _worst_streak(outcome: np.ndarray) -> int:
    worst = cur = 0
    for o in outcome:
        cur = cur + 1 if o != 1 else 0
        worst = max(worst, cur)
    return worst


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("spec")
    ap.add_argument("--symbols", default=None, help="subset, comma separated")
    a = ap.parse_args()
    from ..config import load_settings
    from .grid import spec_hash
    from .stats import record_trial
    cfg = load_settings()
    spec = json.loads(Path(a.spec).read_text())
    want = set(a.symbols.split(",")) if a.symbols else None
    results = [run_symbol(cfg, spec, s) for s in spec["symbols"] if not want or s["symbol"] in want]
    verdict = "GO" if any(c["passes"] for r in results for c in r["cells"]) else "NO-GO"
    rep = {"spec": spec["id"], "spec_hash": spec_hash(spec), "verdict": verdict, "results": results}
    ledger = cfg.reports_dir / "trials.json"
    for r in results:
        for c in r["cells"]:
            best = max((x for x in c["curve"] if x["trades"] >= 30), key=lambda x: x["maker_bps"] or -1e9, default=None)
            record_trial(ledger, c["cell_id"], float(best["maker_bps"] or 0) / 100 if best else 0.0,
                         {"spec": spec["id"], "go_no_go": True})
    cfg.reports_dir.mkdir(parents=True, exist_ok=True)
    out = cfg.reports_dir / f"{spec['id']}{'_' + a.symbols.replace(',', '_') if a.symbols else ''}.json"
    out.write_text(json.dumps(rep, indent=2, default=str))
    for r in results:
        for c in r["cells"]:
            print(c["cell_id"], "base L/S", round(c["base_rate"][1], 3), round(c["base_rate"][-1], 3),
                  "groups", {k: round(v, 2) for k, v in c["gain_share_by_group"].items()})
            for x in c["curve"]:
                if x["trades"]:
                    print(f"   thr {x['thr']:.2f} n {x['trades']:5d} cov {x['coverage']:.3f} win {x['win_rate']:.3f} "
                          f"gross {x['gross_bps']:+.1f} taker {x['taker_bps']:+.1f} maker {x['maker_bps']:+.1f} "
                          f"risk {x['risk_bps']:.0f} streak {x['worst_streak']}")
    print(verdict, "->", out)


if __name__ == "__main__":
    main()
