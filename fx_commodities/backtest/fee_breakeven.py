"""Break-even fee model for the best long-horizon cells (follow-up to G-010..G-012).

Reruns the walk-forward for chosen cells and keeps every simulated trade, then asks:
what per-leg fee makes mean net P&L zero, and how robust is the gross edge?

Fee scenarios (bps per side, slippage 0.5 bps on stop/timeout exits):
  all-legs : the same fee f on entry and every exit
  maker    : fee f on entry and on a TP exit; taker (5 bps) + slippage on stop/timeout exits
Robustness: bootstrap CI of mean gross (trade-level, 2000 draws) and gross by calendar half-year.
Selection warning: the threshold is taken from the dev curve, so every number here is optimistic.
"""
from __future__ import annotations

import argparse
import json
import logging
from datetime import date

import numpy as np
import pandas as pd

from ..model.book_frame import barrier_labels, build_frame, feature_cols
from .run_g010 import month_starts, simulate, walk_forward

log = logging.getLogger(__name__)
SLIP = 0.5


def breakeven(tr: pd.DataFrame, taker_bps: float = 5.0) -> dict:
    """Solve the per-leg fee f (bps) at which mean net = 0 in each scenario (linear in f)."""
    g = tr["gross_bps"].to_numpy()
    tp = (tr["outcome"].to_numpy() == 1)
    out = {}
    # all legs pay f (+ slippage on non-TP exits): net = g - 2f - SLIP*(~tp)
    out["all_legs_bps"] = float((g - SLIP * (~tp)).mean() / 2)
    # maker: net = g - f - (f if tp else taker+SLIP)
    legs = 1 + tp.astype(float)
    out["maker_bps"] = float((g - np.where(tp, 0.0, taker_bps + SLIP)).mean() / legs.mean())
    return out


def analyse(tr: pd.DataFrame, ts_ms: np.ndarray, seed: int = 0) -> dict:
    g = tr["gross_bps"].to_numpy()
    rng = np.random.default_rng(seed)
    boots = np.array([rng.choice(g, len(g)).mean() for _ in range(2000)])
    when = pd.DatetimeIndex(pd.to_datetime(ts_ms[tr["t"].to_numpy()], unit="ms", utc=True))
    key = np.asarray(when.year.astype(str)) + "H" + np.asarray(((when.month > 6) + 1).astype(str))
    half = pd.Series(g).groupby(key).agg(["mean", "size"])
    return {"trades": int(len(g)), "win": float((tr["outcome"] == 1).mean()), "gross_bps": float(g.mean()),
            "gross_ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
            "gross_by_half_year": {k: [round(float(v["mean"]), 2), int(v["size"])] for k, v in half.iterrows()},
            "positive_half_years": int((half["mean"] > 0).sum()), "half_years": int(len(half)),
            "breakeven": breakeven(tr)}


def run_cell(cfg, spec: dict, sym: dict, design: str, H: int, thresholds: list[float], extra: bool) -> dict:
    d0, d1 = date.fromisoformat(sym["dev_start"]), date.fromisoformat(sym["dev_end"])
    f = build_frame(cfg.data_root, sym["symbol"], d0, d1, extra=extra)
    X = f[feature_cols(f)].astype("float32")
    ts = pd.to_datetime(f["ts_ms"], unit="ms", utc=True)
    dz = spec["designs"][design]
    labs = {s: barrier_labels(f, H, dz["tp_sigma"], dz["sl_sigma"], s) for s in (1, -1)}
    labs_np = {s: {k: v.to_numpy() for k, v in labs[s].items()} for s in (1, -1)}
    preds, _ = walk_forward(f, X, ts, month_starts(d0, d1)[sym["train_months"]:], labs, H, sym, spec)
    res = {}
    for thr in thresholds:
        tr = simulate(preds[1], preds[-1], labs_np[1], labs_np[-1], thr, spec["costs"])
        if len(tr) >= 100:
            res[str(thr)] = analyse(tr, f["ts_ms"].to_numpy())
    return res


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("spec", help="a grid json (for costs/model settings), e.g. evolve/grids/G-012.json")
    ap.add_argument("--cells", required=True,
                    help="SYMBOL:DESIGN:H:extra(0/1), comma separated, e.g. BTCUSDT:B:240:1")
    ap.add_argument("--thresholds", default="0.5,0.6,0.65,0.7,0.75")
    ap.add_argument("--out", default="fee_breakeven.json")
    a = ap.parse_args()
    from ..config import load_settings
    cfg = load_settings()
    spec = json.load(open(a.spec, encoding="utf-8"))
    spec["designs"] = {"A": {"tp_sigma": 0.3, "sl_sigma": 1.0}, "B": {"tp_sigma": 1.0, "sl_sigma": 1.0}}
    thr = [float(x) for x in a.thresholds.split(",")]
    out = {}
    for c in a.cells.split(","):
        s, d, h, e = c.split(":")
        sym = next(x for x in spec["symbols"] if x["symbol"] == s)
        out[c] = run_cell(cfg, spec, sym, d, int(h), thr, e == "1")
        log.info("%s done: %s", c, {k: round(v["gross_bps"], 1) for k, v in out[c].items()})
    path = cfg.reports_dir / a.out
    json.dump(out, open(path, "w", encoding="utf-8"), indent=2)
    log.info("wrote %s", path)


if __name__ == "__main__":
    main()
