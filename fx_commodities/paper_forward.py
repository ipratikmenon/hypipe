"""Forward paper trading of a FROZEN model (spec evolve/grids/G-014.json). No orders, no keys.

    python -m fx_commodities.paper_forward evolve/grids/G-014.json --train     # once: freeze the model
    python -m fx_commodities.paper_forward evolve/grids/G-014.json             # daily: fetch, score, report

Each run (1) pulls the newly published daily archives and funding history, (2) rebuilds the 1-minute
frame from `forward_start` minus a lookback, (3) scores every minute with the frozen model, (4) simulates
one-position-at-a-time trades exactly as in the backtests, and (5) writes
  reports/forward/G-014_trades.csv      closed trades (recomputed deterministically each run)
  reports/forward/G-014_signals.jsonl   APPEND-ONLY first-seen log (bar, side, probability, seen_at)
  reports/forward/G-014.json            summary, rules verdict, open signals, drift flags
Trades are only closed once their 240-minute horizon is covered by published data.
"""
from __future__ import annotations

import argparse
import json
import logging
import tempfile
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from .backtest.fee_breakeven import analyse
from .backtest.run_g010 import simulate
from .data.backfill_binance_um import _safe, refresh_funding
from .model.book_frame import barrier_labels, build_frame
from .model.predictor import PanelSpec, load_panel, train_panel

log = logging.getLogger(__name__)
LOOKBACK_DAYS = 6


def panel_spec(spec: dict) -> PanelSpec:
    m = spec["model"]
    return PanelSpec(symbol=spec["symbol"], horizon=spec["horizon"], tp_sigma=spec["design"]["tp_sigma"],
                     sl_sigma=spec["design"]["sl_sigma"], extra=spec["extra"],
                     train_end=date.fromisoformat(m["train_end"]), train_months=m["train_months"], tag=m["tag"])


def fetch_new(data_root, spec: dict, through: date) -> dict:
    """Daily archives for [forward_start - lookback, through]; skips what is cached. Missing days are normal
    for the newest day (published late)."""
    d0 = date.fromisoformat(spec["forward_start"]) - timedelta(days=LOOKBACK_DAYS)
    counts: dict[str, int] = {}
    jobs = [(ds, sym) for sym in [spec["symbol"], *spec["peers"]] for ds in ("klines",)]
    jobs += [("premiumIndexKlines", spec["symbol"]), ("bookDepth", spec["symbol"]), ("metrics", spec["symbol"])]
    with tempfile.TemporaryDirectory(prefix="fwd_") as td:
        for ds, sym in jobs:
            for i in range((through - d0).days + 1):
                s = (d0 + timedelta(days=i)).isoformat()
                tag = _safe(data_root, ds, sym, s, Path(td)).split(":")[0]
                counts[f"{ds}:{tag}"] = counts.get(f"{ds}:{tag}", 0) + 1
    for mth in sorted({(d0 + timedelta(days=i)).strftime("%Y-%m") for i in range((through - d0).days + 1)}):
        try:
            counts["funding_rows"] = counts.get("funding_rows", 0) + refresh_funding(data_root, spec["symbol"], mth)
        except Exception as exc:                       # network blip: previous cache is kept
            log.warning("funding refresh failed for %s: %s", mth, exc)
    return counts


def _score(art: dict, X: pd.DataFrame) -> dict[int, np.ndarray]:
    out = {}
    for s in (1, -1):
        mdl = art["models"][s]
        raw = mdl["booster"].predict(X.astype("float32"))
        out[s] = mdl["iso"].predict(raw)
    return out


def score(data_root, spec: dict, art: dict, through: date) -> dict:
    start = date.fromisoformat(spec["forward_start"])
    f = build_frame(data_root, spec["symbol"], start - timedelta(days=LOOKBACK_DAYS), through,
                    extra=spec["extra"], peers=tuple([spec["symbol"], *spec["peers"]]))
    X = f[art["cols"]]
    P = _score(art, X)
    t0 = int(pd.Timestamp(start, tz="UTC").timestamp() * 1000)
    live = f["ts_ms"].to_numpy() >= t0
    for s in (1, -1):
        P[s] = np.where(live, P[s], np.nan)
    H, dz = spec["horizon"], spec["design"]
    labs = {s: barrier_labels(f, H, dz["tp_sigma"], dz["sl_sigma"], s) for s in (1, -1)}
    labs_np = {s: {k: v.to_numpy() for k, v in labs[s].items()} for s in (1, -1)}
    thr_all = [spec["thresholds"]["primary"], *spec["thresholds"]["tracked"]]
    res = {"through": through.isoformat(), "last_bar_ms": int(f["ts_ms"].iloc[-1]),
           "minutes_scored": int(live.sum()), "thresholds": {}, "trades": [], "open_signals": []}
    base = {s: float((labs[s]["outcome"].to_numpy()[live & labs[s]["valid"].to_numpy()] == 1).mean())
            if (live & labs[s]["valid"].to_numpy()).any() else None for s in (1, -1)}
    res["base_rate"] = base
    for thr in thr_all:
        tr = simulate(P[1], P[-1], labs_np[1], labs_np[-1], thr, spec["costs"])
        row: dict = {"trades": int(len(tr))}
        if len(tr):
            row.update(analyse(tr, f["ts_ms"].to_numpy()))
            row["maker_bps"], row["taker_bps"] = float(tr["maker_bps"].mean()), float(tr["taker_bps"].mean())
            idx = tr["t"].to_numpy()
            pw = np.where(tr["dir"].to_numpy() > 0, P[1][idx], P[-1][idx])
            row["mean_p"], row["hit_rate"] = float(np.mean(pw)), float((tr["outcome"] == 1).mean())
            if thr == spec["thresholds"]["primary"]:
                res["trades"] = [{"ts_ms": int(f["ts_ms"].iloc[t]), "dir": int(d), "p": float(p), "outcome": int(o),
                                  "gross_bps": float(g), "maker_bps": float(m), "taker_bps": float(tk)}
                                 for t, d, p, o, g, m, tk in zip(idx, tr["dir"], pw, tr["outcome"], tr["gross_bps"],
                                                                  tr["maker_bps"], tr["taker_bps"])]
        res["thresholds"][str(thr)] = row
    # signals whose horizon is not yet covered by published data (not tradeable-resolved yet)
    pri = spec["thresholds"]["primary"]
    best = np.fmax(np.nan_to_num(P[1], nan=-1), np.nan_to_num(P[-1], nan=-1))
    pend = np.flatnonzero((best >= pri) & ~(labs_np[1]["valid"] & labs_np[-1]["valid"]) & live)
    res["open_signals"] = [{"ts_ms": int(f["ts_ms"].iloc[t]), "lean": "long" if P[1][t] >= P[-1][t] else "short",
                            "p": float(max(P[1][t], P[-1][t]))} for t in pend[:50]]
    return res


def verdict(spec: dict, res: dict) -> dict:
    r = res["thresholds"][str(spec["thresholds"]["primary"])]
    n = r["trades"]
    state, why = "RUNNING", f"{n} primary trades so far"
    if n >= 60 and r["maker_bps"] < -5:
        state, why = "STOP", f"{n} trades, maker-net {r['maker_bps']:+.1f} bps < -5 bps (rule: stop)"
    elif n >= 150 and r["maker_bps"] > 0 and r["gross_ci95"][0] > 0:
        state, why = "CANDIDATE", f"{n} trades, maker-net {r['maker_bps']:+.1f} bps and gross CI lower bound > 0 (review only)"
    if date.fromisoformat(res["through"]) >= date.fromisoformat(spec["rules"]["max_duration_end"]) and state == "RUNNING":
        state, why = "EXPIRED", "max duration reached without a decision"
    return {"state": state, "why": why}


def append_signals(path: Path, res: dict, seen_at: str) -> list[dict]:
    """Append first-seen trades; flag stored probabilities that now recompute differently (drift)."""
    seen: dict[tuple, float] = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            seen[(r["ts_ms"], r["dir"])] = r["p"]
    drift, new = [], []
    for t in res["trades"]:
        k = (t["ts_ms"], t["dir"])
        if k in seen:
            if abs(seen[k] - t["p"]) > 0.02:
                drift.append({"ts_ms": t["ts_ms"], "stored": seen[k], "now": t["p"]})
        else:
            new.append({"ts_ms": t["ts_ms"], "dir": t["dir"], "p": t["p"], "seen_at": seen_at})
    if new:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as fh:
            for r in new:
                fh.write(json.dumps(r) + "\n")
    return drift


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("spec")
    ap.add_argument("--train", action="store_true", help="freeze the model (once)")
    ap.add_argument("--through", help="last day to score, default = yesterday (UTC)")
    ap.add_argument("--no-fetch", action="store_true")
    a = ap.parse_args()
    from .config import load_settings
    cfg = load_settings()
    spec = json.loads(Path(a.spec).read_text(encoding="utf-8"))
    ps = panel_spec(spec)
    if a.train:
        if load_panel(cfg.data_root, ps) is not None:
            raise SystemExit("frozen model already exists; refusing to retrain (a retrain is a new spec)")
        art = train_panel(cfg.data_root, ps, holdout_spent=True)
        print("frozen", ps.name, {k: round(v["base_rate"], 3) for k, v in art["models"].items()})
        return
    art = load_panel(cfg.data_root, ps)
    if art is None:
        raise SystemExit("no frozen model; run with --train first")
    through = date.fromisoformat(a.through) if a.through else (datetime.now(timezone.utc).date() - timedelta(days=1))
    fetched = {} if a.no_fetch else fetch_new(cfg.data_root, spec, through)
    res = score(cfg.data_root, spec, art, through)
    out_dir = Path(cfg.reports_dir) / "forward"
    out_dir.mkdir(parents=True, exist_ok=True)
    now = datetime.now(timezone.utc).isoformat()
    res["drift"] = append_signals(out_dir / "G-014_signals.jsonl", res, now)
    res["verdict"] = verdict(spec, res)
    res["fetched"], res["run_at"] = fetched, now
    pd.DataFrame(res["trades"]).to_csv(out_dir / "G-014_trades.csv", index=False)
    (out_dir / "G-014.json").write_text(json.dumps(res, indent=2, default=str), encoding="utf-8")
    pr = res["thresholds"][str(spec["thresholds"]["primary"])]
    print(f"{res['verdict']['state']}: {res['verdict']['why']}")
    print(f"through {res['through']}  minutes scored {res['minutes_scored']}  open signals {len(res['open_signals'])}  drift {len(res['drift'])}")
    for thr, r in res["thresholds"].items():
        if r["trades"]:
            print(f"  thr {thr}: n {r['trades']} hit {r['hit_rate']:.2f} (mean p {r['mean_p']:.2f}) gross {r['gross_bps']:+.1f} maker {r['maker_bps']:+.1f} taker {r['taker_bps']:+.1f}")
        else:
            print(f"  thr {thr}: no closed trades")


if __name__ == "__main__":
    main()
