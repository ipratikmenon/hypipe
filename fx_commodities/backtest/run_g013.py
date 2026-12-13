"""G-013: one-shot sealed-holdout confirmation. Reads the holdout window once; spec is fixed in
evolve/grids/G-013.json. Walk-forward months are the holdout months only; training windows end before
each test month."""
from __future__ import annotations

import json
import logging
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from ..model.book_frame import barrier_labels, build_frame, feature_cols
from .fee_breakeven import analyse
from .run_g010 import month_starts, simulate, walk_forward

log = logging.getLogger(__name__)


def main() -> None:
    import argparse
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("spec")
    a = ap.parse_args()
    from ..config import load_settings
    from .grid import spec_hash
    from .stats import record_trial
    cfg = load_settings()
    spec = json.loads(Path(a.spec).read_text())
    h0, h1 = date.fromisoformat(spec["holdout"]["start"]), date.fromisoformat(spec["holdout"]["end"])
    train_months, H = 6, spec["horizon"]
    d0 = (pd.Timestamp(h0) - pd.DateOffset(months=train_months, days=2)).date()
    f = build_frame(cfg.data_root, spec["symbol"], d0, h1, extra=spec["extra"])
    X = f[feature_cols(f)].astype("float32")
    ts = pd.to_datetime(f["ts_ms"], unit="ms", utc=True)
    dz = spec["design"]
    labs = {s: barrier_labels(f, H, dz["tp_sigma"], dz["sl_sigma"], s) for s in (1, -1)}
    labs_np = {s: {k: v.to_numpy() for k, v in labs[s].items()} for s in (1, -1)}
    months = [m for m in month_starts(h0, h1) if m >= pd.Timestamp(h0, tz="UTC")]
    sym = {"train_months": train_months}
    preds, _ = walk_forward(f, X, ts, months, labs, H, sym, spec)
    rows = {}
    for thr in sorted({spec["threshold"], 0.5, 0.6, 0.65, 0.75}):
        tr = simulate(preds[1], preds[-1], labs_np[1], labs_np[-1], thr, spec["costs"])
        if len(tr) == 0:
            rows[str(thr)] = {"trades": 0}
            continue
        r = analyse(tr, f["ts_ms"].to_numpy())
        r["maker_bps"], r["taker_bps"] = float(tr["maker_bps"].mean()), float(tr["taker_bps"].mean())
        mon = pd.DatetimeIndex(pd.to_datetime(f["ts_ms"].to_numpy()[tr["t"].to_numpy()], unit="ms", utc=True)).strftime("%Y-%m")
        r["by_month"] = {k: [round(float(v["gross_bps"].mean()), 2), int(len(v))]
                         for k, v in tr.assign(m=np.asarray(mon)).groupby("m")}
        rows[str(thr)] = r
    dec = rows[str(spec["threshold"])]
    passed = dec.get("trades", 0) >= spec["gate"]["min_trades"] and dec.get("maker_bps", -1) > 0
    scored = np.isfinite(preds[1]) | np.isfinite(preds[-1])
    base = {s: float((labs[s]["outcome"].to_numpy()[scored & labs[s]["valid"].to_numpy()] == 1).mean()) for s in (1, -1)}
    rep = {"spec": spec["id"], "spec_hash": spec_hash(spec), "verdict": "PASS" if passed else "FAIL",
           "decision_threshold": spec["threshold"], "base_rate": base, "minutes_scored": int(scored.sum()), "curve": rows}
    ledger = cfg.reports_dir / "trials.json"
    record_trial(ledger, "G-013/BTCUSDT/B/240m/holdout", float(dec.get("maker_bps", 0) or 0) / 100,
                 {"spec": spec["id"], "holdout": True})
    out = cfg.reports_dir / "G-013.json"
    out.write_text(json.dumps(rep, indent=2, default=str))
    print(json.dumps(rep, indent=2, default=str))


if __name__ == "__main__":
    main()
