"""Pre-registered grid runner (evolve/grids/G-*.json).

The grid spec is the contract: cells, selection rule and trial count are fixed
BEFORE any cell runs. This runner executes exactly the cells in the spec,
deflates every cell by the full trial count (ledger prior + all cells), and
applies the spec's selection rule mechanically.

    python -m fx_commodities.backtest.grid evolve/grids/G-001.json [--dry-run]
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import logging
from dataclasses import replace
from datetime import date
from pathlib import Path
from typing import Callable

import numpy as np

from ..config import Settings, load_settings
from .stats import dsr, ledger_stats, record_trial
from .walkforward import GATE_DD_FRAC, GATE_PF, GATE_PSR, evaluate_gates, run_universe

log = logging.getLogger(__name__)
DSR_MIN = 0.5


def spec_hash(spec: dict) -> str:
    return hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()[:16]


def load_grid(path: Path) -> dict:
    spec = json.loads(Path(path).read_text(encoding="utf-8"))
    cs = cells(spec)
    if len(cs) != spec["n_cells"]:
        raise ValueError(f"spec declares n_cells={spec['n_cells']} but axes give {len(cs)}")
    return spec


def cells(spec: dict) -> list[dict]:
    out = []
    fsets = spec["axes"].get("feature_set")
    for fs, minutes, (gname, g) in itertools.product(fsets or [None], spec["axes"]["bar_minutes"],
                                                     spec["axes"]["geometry"].items()):
        tag = f"{fs}/" if fsets else ""
        out.append({"cell_id": f"{spec['id']}/{tag}{gname}@{minutes}m", "bar_minutes": minutes,
                    "geometry": gname, "pt": g["pt"], "sl": g["sl"], "max_hold": g["max_hold"],
                    "feature_set": fs or "F0"})
    return out


def run_grid(spec: dict, cfg: Settings, loader: Callable, costs_fn: Callable,
             ledger_path: Path | None = None, record: bool = False) -> dict:
    """loader(symbol, bar_minutes) -> bars; costs_fn(symbol, bars) -> CostModel."""
    fixed = spec["fixed"]
    n_prev, _ = ledger_stats(ledger_path) if ledger_path else (0, 0.0)
    results = []
    for c in cells(spec):
        ccfg = replace(cfg, pt_mult=c["pt"], sl_mult=c["sl"], max_hold_bars=c["max_hold"])
        bars = {s: loader(s, c["bar_minutes"]) for s in spec["symbols"]}
        costs = {s: costs_fn(s, b) for s, b in bars.items()}
        rep = run_universe(bars, ccfg, costs, record=False,
                           train_days=fixed["train_days"], test_days=fixed["test_days"],
                           bars_per_day=1440 // c["bar_minutes"],
                           feature_set=c["feature_set"])
        log.info("%s: pooled PF %.2f, %d trades", c["cell_id"],
                 rep["pooled"].get("profit_factor_after_costs", float("nan")),
                 rep["pooled"]["n_trades"])
        results.append({**c, "pooled": rep["pooled"], "pooled_pnl": rep["pooled_pnl"],
                        "per_symbol_pf": {s: r["aggregate"].get("profit_factor_after_costs")
                                          for s, r in rep["per_symbol"].items()}})

    n_total = n_prev + len(results)
    sharpes = [r["pooled"].get("sharpe_per_trade", 0.0) for r in results]
    var_sr = float(np.var(sharpes, ddof=1)) if len(sharpes) > 1 else 0.0
    for r in results:
        pnl = np.asarray(r.pop("pooled_pnl"))
        g = evaluate_gates(pnl, cfg, n_total, var_sr)       # DSR with the FULL trial count
        r["pooled"] = g
        r["qualifies"] = bool(g.get("pass_all")) and g.get("dsr", 0.0) >= DSR_MIN
    winners = [r for r in results if r["qualifies"]]
    best = max(winners, key=lambda r: r["pooled"]["dsr"]) if winners else None
    if record and ledger_path:
        for r in results:
            record_trial(ledger_path, r["cell_id"], r["pooled"].get("sharpe_per_trade", 0.0),
                         {"grid": spec["id"], "spec_hash": spec_hash(spec)})
    return {"grid": spec["id"], "spec_hash": spec_hash(spec), "n_trials_total": n_total,
            "var_sr": var_sr, "cells": results,
            "selected": best["cell_id"] if best else None,
            "verdict": "CANDIDATE" if best else "NULL"}


def make_loader(spec: dict, cfg: Settings, store, rng: dict | None, warmup_days: int = 0):
    """Bar loader for a spec: candles from the lake, or aggressor-flow bars when
    spec["source"] == "orderflow". `rng` bounds the data; warmup_days extends the start back."""
    from datetime import timedelta
    from .common import load_bars, load_flow_bars
    d0 = date.fromisoformat(rng["start"]) - timedelta(days=warmup_days) if rng else None
    d1 = date.fromisoformat(rng["end"]) if rng else None
    cache: dict = {}

    def loader(sym, minutes):
        if (sym, minutes) not in cache:
            cache[(sym, minutes)] = (load_flow_bars(cfg.data_root, sym, minutes, d0, d1)
                                     if spec.get("source") == "orderflow"
                                     else load_bars(store, sym, minutes, start=d0, end=d1))
        return cache[(sym, minutes)]
    return loader


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("spec")
    ap.add_argument("--dry-run", action="store_true", help="print cells, run nothing")
    ap.add_argument("--no-record", action="store_true")
    a = ap.parse_args()
    spec = load_grid(Path(a.spec))
    print(f"{spec['id']} hash={spec_hash(spec)}")
    for c in cells(spec):
        print("  ", c["cell_id"], f"pt={c['pt']} sl={c['sl']} hold={c['max_hold']}")
    if a.dry_run:
        return
    from ..data.store import Store
    from .common import costs_for, load_bars
    cfg = load_settings()
    store = Store(cfg.data_root)
    rng = spec.get("data_range")                 # dev range only; holdout_range is never read here
    loader = make_loader(spec, cfg, store, rng)

    ledger = cfg.reports_dir / "trials.json"
    rep = run_grid(spec, cfg, loader, lambda s, b: costs_for(s, float(b["close"].mean())),
                   ledger_path=ledger, record=not a.no_record)
    cfg.reports_dir.mkdir(parents=True, exist_ok=True)
    out = cfg.reports_dir / f"grid_{spec['id']}.json"
    out.write_text(json.dumps(rep, indent=2, default=str))
    print(json.dumps({"verdict": rep["verdict"], "selected": rep["selected"],
                      "cells": [{k: r[k] for k in ("cell_id", "qualifies")} |
                                {"pf": r["pooled"].get("profit_factor_after_costs"),
                                 "psr": r["pooled"].get("psr"), "dsr": r["pooled"].get("dsr"),
                                 "trades": r["pooled"]["n_trades"]} for r in rep["cells"]]},
                     indent=2, default=str))
    print("report:", out)


if __name__ == "__main__":
    main()
