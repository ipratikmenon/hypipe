"""Run a pre-registered supply/demand spec on the DEV range only.

    python -m fx_commodities.backtest.run_supply_demand evolve/grids/G-004.json

Spec: {"id","hypothesis","datasets":[{"symbol","source":"lake"|"orderflow","start","end","bar_minutes"}],
       "cells":[{"cell_id","sd":{...SDParams},"rules":{...SDRules},"max_hold"}]}
P&L is normalised to R (pnl / money-at-risk) and rescaled to risk_per_trade_pct of module
capital, so symbols with different contract economics pool fairly. Every cell is a trial.
"""

from __future__ import annotations

import argparse
import json
import logging
from datetime import date
from pathlib import Path

import numpy as np

from ..config import Settings, load_settings
from .common import costs_for, load_bars, load_flow_bars
from .engine import Backtester
from .grid import spec_hash
from .sd_strategy import SDRules, SupplyDemandStrategy
from ..features.supply_demand import SDParams
from .stats import ledger_stats, record_trial
from .walkforward import evaluate_gates

log = logging.getLogger(__name__)


def load_dataset(cfg: Settings, store, ds: dict):
    d0, d1 = date.fromisoformat(ds["start"]), date.fromisoformat(ds["end"])
    if ds.get("source") == "orderflow":
        return load_flow_bars(cfg.data_root, ds["symbol"], ds["bar_minutes"], d0, d1)
    return load_bars(store, ds["symbol"], ds["bar_minutes"], start=d0, end=d1)


def run_cell(cfg: Settings, bars, symbol: str, cell: dict) -> np.ndarray:
    """Returns R-multiples of each trade (net of costs)."""
    costs = costs_for(symbol, float(bars["close"].mean()))
    strat = SupplyDemandStrategy(costs, SDParams(**cell.get("sd", {})), SDRules(**cell.get("rules", {})))
    res = Backtester(bars, costs, cell.get("max_hold", 96)).run(strat)
    out = []
    for t in res.trades:
        risk_money = t.meta["risk"] / costs.point * costs.tick_value_per_lot * t.lots
        out.append(t.pnl / risk_money)
    return np.asarray(out)


def to_money(r: np.ndarray, cfg: Settings) -> np.ndarray:
    return r * (cfg.risk_per_trade_pct / 100.0) * cfg.module_capital


def run_spec(spec: dict, cfg: Settings, store, ledger: Path | None, record: bool) -> dict:
    n_prev, _ = ledger_stats(ledger) if ledger else (0, 0.0)
    data: dict = {}
    results = []
    for cell in spec["cells"]:
        per = {}
        for d in spec["datasets"]:
            tf = cell.get("bar_minutes", d.get("bar_minutes"))        # cell may set the timeframe
            if (d["symbol"], tf) not in data:
                data[(d["symbol"], tf)] = load_dataset(cfg, store, {**d, "bar_minutes": tf})
            r = run_cell(cfg, data[(d["symbol"], tf)], d["symbol"], cell)
            per[d["symbol"] + f"@{tf}m"] = r
        pooled = np.concatenate(list(per.values())) if per else np.array([])
        results.append({"cell_id": cell["cell_id"], "per": per, "pooled_r": pooled})
        log.info("%s: %d trades pooled, mean R %.3f", cell["cell_id"], len(pooled),
                 float(pooled.mean()) if len(pooled) else float("nan"))
    sharpes = []
    for r in results:
        m = to_money(r["pooled_r"], cfg)
        sharpes.append(evaluate_gates(m, cfg, 1, 0.0).get("sharpe_per_trade", 0.0))
    var_sr = float(np.var(sharpes, ddof=1)) if len(sharpes) > 1 else 0.0
    n_total = n_prev + len(results)
    out_cells = []
    for r in results:
        g = evaluate_gates(to_money(r["pooled_r"], cfg), cfg, n_total, var_sr)
        sym = {}
        for k, v in r["per"].items():
            gg = evaluate_gates(to_money(v, cfg), cfg, n_total, var_sr)
            sym[k] = {"n": gg["n_trades"], "pf": gg.get("profit_factor_after_costs"),
                      "mean_R": float(v.mean()) if len(v) else None,
                      "win_rate": float((v > 0).mean()) if len(v) else None}
        out_cells.append({"cell_id": r["cell_id"], "pooled": g, "per_symbol": sym,
                          "mean_R": float(r["pooled_r"].mean()) if len(r["pooled_r"]) else None,
                          "qualifies": bool(g.get("pass_all"))})
        if record and ledger:
            record_trial(ledger, r["cell_id"], g.get("sharpe_per_trade", 0.0),
                         {"spec": spec["id"], "spec_hash": spec_hash(spec)})
    winners = [c for c in out_cells if c["qualifies"] and c["pooled"].get("dsr", 0) >= 0.5
               and c["pooled"]["n_trades"] >= spec.get("min_trades", 300)]
    best = max(winners, key=lambda c: c["pooled"]["dsr"]) if winners else None
    return {"spec": spec["id"], "spec_hash": spec_hash(spec), "n_trials_total": n_total,
            "cells": out_cells, "selected": best["cell_id"] if best else None,
            "verdict": "CANDIDATE" if best else "NULL"}


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("spec")
    ap.add_argument("--no-record", action="store_true")
    a = ap.parse_args()
    spec = json.loads(Path(a.spec).read_text())
    cfg = load_settings()
    from ..data.store import Store
    rep = run_spec(spec, cfg, Store(cfg.data_root), cfg.reports_dir / "trials.json", not a.no_record)
    cfg.reports_dir.mkdir(parents=True, exist_ok=True)
    out = cfg.reports_dir / f"sd_{spec['id']}.json"
    out.write_text(json.dumps(rep, indent=2, default=str))
    for c in rep["cells"]:
        p = c["pooled"]
        print(c["cell_id"], "PF", round(p.get("profit_factor_after_costs", 0), 2), "n", p["n_trades"],
              "meanR", round(c["mean_R"] or 0, 3), "psr", round(p.get("psr", 0), 2),
              "dd", round(p.get("max_dd_frac", 0), 3))
        for k, v in c["per_symbol"].items():
            print("   ", k, v)
    print(rep["verdict"], rep["selected"], "->", out)


if __name__ == "__main__":
    main()
