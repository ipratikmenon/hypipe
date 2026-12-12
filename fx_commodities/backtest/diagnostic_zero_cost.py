"""Zero-cost DIAGNOSTIC (not a trial, not a candidate).

Reruns walk-forward with spread, slippage and commission set to zero to
separate "no predictive signal" from "costs eat a real edge". Results here
must never be used to select or deploy anything; they only locate the
bottleneck. Never touches the trial ledger.

    python -m fx_commodities.backtest.diagnostic_zero_cost --cells B@30m,A@5m
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace

from ..config import load_settings
from ..data.store import Store
from .common import FX_ECON, load_bars
from .costs import CostModel
from .grid import cells, load_grid
from .walkforward import run_universe


def zero_costs(symbol: str) -> CostModel:
    point, tv = FX_ECON[symbol]
    return CostModel(point=point, tick_value_per_lot=tv, commission_per_lot_side=0.0,
                     slippage_points=0.0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", default="evolve/grids/G-001.json")
    ap.add_argument("--cells", default="B@30m,A@5m")
    a = ap.parse_args()
    spec, cfg = load_grid(a.spec), load_settings()
    wanted = {f"{spec['id']}/{c}" for c in a.cells.split(",")}
    store, out = Store(cfg.data_root), {}
    for c in [c for c in cells(spec) if c["cell_id"] in wanted]:
        ccfg = replace(cfg, pt_mult=c["pt"], sl_mult=c["sl"], max_hold_bars=c["max_hold"])
        bars = {}
        for s in spec["symbols"]:
            b = load_bars(store, s, c["bar_minutes"])
            b["spread_mean_points"] = 0.0
            bars[s] = b
        rep = run_universe(bars, ccfg, {s: zero_costs(s) for s in bars}, record=False,
                           train_days=spec["fixed"]["train_days"],
                           test_days=spec["fixed"]["test_days"],
                           bars_per_day=1440 // c["bar_minutes"])
        out[c["cell_id"]] = {
            "pooled": rep["pooled"],
            "per_symbol": {s: {"pf": r["aggregate"].get("profit_factor_after_costs"),
                               "trades": r["aggregate"].get("n_trades"),
                               "baseline_pf": r["baseline_dema_pf"]}
                           for s, r in rep["per_symbol"].items()}}
        print(c["cell_id"], "zero-cost pooled PF",
              rep["pooled"].get("profit_factor_after_costs"), "trades", rep["pooled"]["n_trades"],
              flush=True)
    cfg.reports_dir.mkdir(parents=True, exist_ok=True)
    (cfg.reports_dir / "diagnostic_zero_cost.json").write_text(json.dumps(out, indent=2, default=str))


if __name__ == "__main__":
    main()
