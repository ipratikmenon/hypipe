"""Maker-execution simulator for supply/demand limit entries on 1-minute bars.

Zones come from the causal 15m detector (known at the 15m bar CLOSE). From the next 1m bar a
resting limit order sits at the entry level (zone proximal edge, or a fraction toward distal).

Fill rule (conservative; no queue-position optimism): a BUY limit at P fills only when a 1m low
trades at least `tick` THROUGH it (low <= P - tick); SELL mirror. The fill is at P.
Cancel: a 1m close beyond the distal edge, or expiry after max_age 15m bars.
After the fill (same 1m bar included): stop at distal -/+ sl_buf*ATR, limit target at tp_r x risk.
  - stop and target in the same 1m bar -> stop (pessimistic)
  - the fill bar can stop us out but cannot also hit the target (intrabar order unknown)
  - target fills only if the 1m high trades `tick` through it
  - stop exits as a taker (taker fee + one tick of slippage); time-stop exits as a taker
One position at a time; orders filling while a trade is open are skipped.

Fees in bps of price: maker 2.0 / taker 5.0 by default (Binance USD-M standard tier). Funding is
ignored (holds <= 48h). The same trades are also priced with taker entry+target as a control.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..features.supply_demand import DEMAND, SDParams, SDTracker


@dataclass(frozen=True)
class MakerRules:
    tp_r: float = 3.0
    entry_frac: float = 0.0          # 0 = proximal edge, 1 = distal edge
    sl_buf: float = 0.1              # x ATR beyond distal
    stop_min_atr: float = 0.3
    stop_max_atr: float = 2.5
    max_hold_bars: int = 192         # 15m bars (48h)
    tick: float = 0.1
    maker_bps: float = 2.0
    taker_bps: float = 5.0


def _first(mask: np.ndarray) -> int:
    return int(mask.argmax()) if mask.any() else -1


def simulate(bars15: pd.DataFrame, m1: pd.DataFrame, sd: SDParams, r: MakerRules,
             tf: int = 15) -> pd.DataFrame:
    """bars15: classical 15m bars (open/high/low/close/atr, ts_open_ms/ts_close_ms).
    m1: 1m bars with ts_ms (open), open/high/low/close. `tf` = minutes per zone bar (bars15 is
    just the zone-timeframe frame). max_age and max_hold_bars are counted in zone bars.
    Returns one row per trade."""
    ts1 = m1["ts_ms"].to_numpy(np.int64)
    lo, hi, cl = m1["low"].to_numpy(), m1["high"].to_numpy(), m1["close"].to_numpy()
    tracker = SDTracker(sd)
    orders = []
    atr = bars15["atr"].to_numpy()
    closes15 = bars15["ts_close_ms"].to_numpy(np.int64)
    for i in range(len(bars15)):
        tracker.step(i, bars15)
        z = tracker.zones[-1] if tracker.zones and tracker.zones[-1].created_i == i else None
        if z is None or not (atr[i] > 0):
            continue
        long = z.kind == DEMAND
        price = z.proximal + r.entry_frac * (z.distal - z.proximal)
        d = 1.0 if long else -1.0
        sl = z.distal - d * r.sl_buf * atr[i]
        risk = d * (price - sl)
        if not (r.stop_min_atr * atr[i] <= risk <= r.stop_max_atr * atr[i]):
            continue
        orders.append((int(closes15[i]), long, price, sl, risk, z.distal, i))

    rows, busy_until = [], -1
    for t0, long, P, SL, risk, distal, zi in orders:
        a = int(np.searchsorted(ts1, t0))
        if a >= len(ts1):
            continue
        expiry = min(len(ts1), a + sd.max_age * tf)
        d = 1.0 if long else -1.0
        seg_lo, seg_hi, seg_cl = lo[a:expiry], hi[a:expiry], cl[a:expiry]
        cancel = _first(seg_cl < distal if long else seg_cl > distal)
        fill = _first(seg_lo <= P - r.tick if long else seg_hi >= P + r.tick)
        if fill < 0 or (0 <= cancel < fill):
            continue
        f = a + fill
        if f <= busy_until:
            continue
        tp = P + d * r.tp_r * risk
        end = min(len(ts1), f + r.max_hold_bars * tf)
        s_lo, s_hi = lo[f:end], hi[f:end]
        sl_hit = _first(s_lo <= SL if long else s_hi >= SL)
        tp_hit = _first((s_hi >= tp + r.tick if long else s_lo <= tp - r.tick)[1:])   # not on the fill bar:
        tp_hit = tp_hit + 1 if tp_hit >= 0 else -1                                    # intrabar order unknown
        if sl_hit >= 0 and (tp_hit < 0 or sl_hit <= tp_hit):
            reason, k, exit_px = "SL", sl_hit, SL - d * r.tick
        elif tp_hit >= 0:
            reason, k, exit_px = "TP", tp_hit, tp
        else:
            reason, k, exit_px = "TIME", end - 1 - f, cl[end - 1]
        exit_i = f + k
        busy_until = exit_i
        gross = d * (exit_px - P)
        maker_exit = reason == "TP"
        fee = (P * r.maker_bps + exit_px * (r.maker_bps if maker_exit else r.taker_bps)) / 1e4
        taker_fee = (P * r.taker_bps + exit_px * r.taker_bps) / 1e4 + r.tick   # taker entry slips a tick
        rows.append({"ts_entry_ms": int(ts1[f]), "ts_exit_ms": int(ts1[exit_i]), "dir": int(d),
                     "entry": P, "exit": exit_px, "reason": reason, "risk": risk,
                     "R_gross": gross / risk, "R_maker": (gross - fee) / risk,
                     "R_taker": (gross - taker_fee) / risk, "wait_min": int(f - a)})
    out = pd.DataFrame(rows)
    out.attrs["n_orders"] = len(orders)
    return out


# ── spec runner ─────────────────────────────────────────────────────────────

def run_cell(store, ds: dict, cell: dict) -> pd.DataFrame:
    from datetime import date

    from .common import load_bars
    d0, d1 = date.fromisoformat(ds["start"]), date.fromisoformat(ds["end"])
    tf = int(cell.get("bar_minutes", 15))
    b15 = load_bars(store, ds["symbol"], tf, start=d0, end=d1)
    m1 = store.read_ohlcv(ds["symbol"], d0, d1).drop_duplicates("ts")
    m1 = m1.assign(ts_ms=m1["ts"] * 1000)[["ts_ms", "open", "high", "low", "close"]].reset_index(drop=True)
    return simulate(b15, m1, SDParams(**cell.get("sd", {})), MakerRules(**cell.get("rules", {})), tf)


def _stats(df: pd.DataFrame, col: str, cfg, n_trials: int, var_sr: float) -> dict:
    from .run_supply_demand import to_money
    from .walkforward import evaluate_gates
    g = evaluate_gates(to_money(df[col].to_numpy(), cfg), cfg, n_trials, var_sr)
    g["mean_R"] = float(df[col].mean()) if len(df) else None
    g["win_rate"] = float((df[col] > 0).mean()) if len(df) else None
    return g


def run_spec(spec: dict, cfg, store, ledger, record: bool, holdout_cell: str | None = None) -> dict:
    from .grid import spec_hash
    from .stats import ledger_stats, record_trial
    n_prev, _ = ledger_stats(ledger) if ledger else (0, 0.0)
    ds_key = "holdout_datasets" if holdout_cell else "datasets"
    cells = [c for c in spec["cells"] if holdout_cell in (None, c["cell_id"])]
    sims = {}
    for c in cells:
        dfs = [run_cell(store, d, c) for d in spec[ds_key]]
        df = pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame()
        df.attrs["n_orders"] = sum(d.attrs.get("n_orders", 0) for d in dfs)
        sims[c["cell_id"]] = df
    n_total = n_prev + len(cells) if not holdout_cell else n_prev + 1
    if holdout_cell:
        var_sr = 0.0
    else:
        sh = [_stats(df, "R_maker", cfg, 1, 0.0).get("sharpe_per_trade", 0.0) for df in sims.values()]
        var_sr = float(np.var(sh, ddof=1)) if len(sh) > 1 else 0.0
    out = []
    for c in cells:
        df = sims[c["cell_id"]]
        g = _stats(df, "R_maker", cfg, n_total, var_sr)
        out.append({"cell_id": c["cell_id"], "pooled": g, "orders": df.attrs["n_orders"],
                    "fill_rate": len(df) / max(df.attrs["n_orders"], 1),
                    "diag": {"gross_mean_R": float(df["R_gross"].mean()) if len(df) else None,
                             "taker_mean_R": float(df["R_taker"].mean()) if len(df) else None,
                             "taker_pf": _stats(df, "R_taker", cfg, n_total, var_sr).get("profit_factor_after_costs"),
                             "exit_mix": df["reason"].value_counts().to_dict() if len(df) else {}},
                    "qualifies": bool(g.get("pass_all"))})
        if record and ledger:
            record_trial(ledger, ("HOLDOUT/" if holdout_cell else "") + c["cell_id"],
                         g.get("sharpe_per_trade", 0.0), {"spec": spec["id"], "spec_hash": spec_hash(spec)})
    win = [o for o in out if o["qualifies"] and o["pooled"].get("dsr", 0) >= 0.5
           and o["pooled"]["n_trades"] >= spec.get("min_trades", 300)]
    best = max(win, key=lambda o: o["pooled"]["dsr"]) if win else None
    return {"spec": spec["id"], "spec_hash": spec_hash(spec), "mode": "holdout" if holdout_cell else "dev",
            "n_trials_total": n_total, "cells": out, "selected": best["cell_id"] if best else None,
            "verdict": "CANDIDATE" if best else "NULL"}


def main() -> None:
    import argparse
    import json
    import logging
    from pathlib import Path
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("spec")
    ap.add_argument("--holdout", action="store_true", help="run the dev-selected cell once on the sealed holdout")
    a = ap.parse_args()
    from ..config import load_settings
    from ..data.store import Store
    cfg, spec = load_settings(), json.loads(Path(a.spec).read_text())
    ledger = cfg.reports_dir / "trials.json"
    hold = None
    if a.holdout:
        dev = json.loads((cfg.reports_dir / f"maker_{spec['id']}.json").read_text())
        from .grid import spec_hash
        if dev.get("mode") != "dev" or dev["spec_hash"] != spec_hash(spec) or dev["verdict"] != "CANDIDATE":
            raise SystemExit("holdout refused: no matching dev CANDIDATE")
        if ledger.exists() and any(str(t.get("exp_id", "")).startswith(f"HOLDOUT/{spec['id']}")
                                   for t in json.loads(ledger.read_text())["trials"]):
            raise SystemExit("holdout refused: already evaluated for this spec")
        hold = dev["selected"]
    rep = run_spec(spec, cfg, Store(cfg.data_root), ledger, True, hold)
    cfg.reports_dir.mkdir(parents=True, exist_ok=True)
    out = cfg.reports_dir / (f"maker_holdout_{spec['id']}.json" if hold else f"maker_{spec['id']}.json")
    out.write_text(json.dumps(rep, indent=2, default=str))
    for c in rep["cells"]:
        p = c["pooled"]
        print(c["cell_id"], "PF", round(p.get("profit_factor_after_costs", 0), 2), "n", p["n_trades"],
              "fill%", round(c["fill_rate"] * 100), "meanR", round(p["mean_R"] or 0, 3),
              "gross", round(c["diag"]["gross_mean_R"] or 0, 3), "takerR", round(c["diag"]["taker_mean_R"] or 0, 3),
              "win%", round((p["win_rate"] or 0) * 100, 1), "psr", round(p.get("psr", 0), 2), c["diag"]["exit_mix"])
    print(rep["verdict"], rep["selected"], "->", out)


if __name__ == "__main__":
    main()
