"""One-shot sealed-holdout evaluation.

Runs the single cell a grid selected on the DEV range against the grid's
`holdout_range`, exactly once. Refuses to run if:
  - the dev report's verdict is not CANDIDATE or the cell isn't the selected one;
  - the ledger already holds a HOLDOUT entry for this grid (no second look).

    python -m fx_commodities.backtest.holdout evolve/grids/G-002.json
"""

from __future__ import annotations

import argparse
import json
import pandas as pd
from dataclasses import replace
from datetime import date
from pathlib import Path

from ..config import Settings, load_settings
from .grid import cells, load_grid, spec_hash
from .stats import ledger_stats, record_trial
from .walkforward import evaluate_gates, run_universe


class HoldoutRefused(RuntimeError):
    pass


def check_allowed(spec: dict, dev_report: dict, ledger_path: Path) -> dict:
    """Returns the selected cell definition or raises HoldoutRefused."""
    if dev_report.get("grid") != spec["id"] or dev_report.get("spec_hash") != spec_hash(spec):
        raise HoldoutRefused("dev report does not match this grid spec (hash mismatch)")
    if dev_report.get("verdict") != "CANDIDATE" or not dev_report.get("selected"):
        raise HoldoutRefused("no dev candidate: holdout stays sealed")
    if ledger_path.exists():
        data = json.loads(ledger_path.read_text())
        if any(str(t.get("exp_id", "")).startswith(f"HOLDOUT/{spec['id']}") for t in data["trials"]):
            raise HoldoutRefused("holdout already evaluated for this grid; no second look")
    cell = next(c for c in cells(spec) if c["cell_id"] == dev_report["selected"])
    return cell


def run_holdout(spec: dict, dev_report: dict, cfg: Settings, loader, costs_fn,
                ledger_path: Path, record: bool = True) -> dict:
    cell = check_allowed(spec, dev_report, ledger_path)
    n_prev, var_sr = ledger_stats(ledger_path)
    kw = {}
    if spec.get("holdout_warmup_days") is not None:    # dev days train the first windows; only holdout bars are scored
        kw["score_from_ms"] = int(pd.Timestamp(spec["holdout_range"]["start"], tz="UTC").timestamp() * 1000)
    ccfg = replace(cfg, pt_mult=cell["pt"], sl_mult=cell["sl"], max_hold_bars=cell["max_hold"])
    bars = {s: loader(s, cell["bar_minutes"]) for s in spec["symbols"]}
    rep = run_universe(bars, ccfg, {s: costs_fn(s, b) for s, b in bars.items()}, record=False,
                       train_days=spec["fixed"]["train_days"], test_days=spec["fixed"]["test_days"],
                       bars_per_day=1440 // cell["bar_minutes"], feature_set=cell["feature_set"], **kw)
    import numpy as np
    pooled = evaluate_gates(np.asarray(rep["pooled_pnl"]), cfg, n_prev + 1, var_sr)
    out = {"grid": spec["id"], "cell": cell["cell_id"], "holdout_range": spec["holdout_range"],
           "pooled": pooled, "passed": bool(pooled.get("pass_all")),
           "per_symbol_pf": {s: r["aggregate"].get("profit_factor_after_costs")
                             for s, r in rep["per_symbol"].items()}}
    if record:
        record_trial(ledger_path, f"HOLDOUT/{cell['cell_id']}", pooled.get("sharpe_per_trade", 0.0),
                     {"grid": spec["id"], "passed": out["passed"]})
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("spec")
    a = ap.parse_args()
    spec, cfg = load_grid(Path(a.spec)), load_settings()
    dev = json.loads((cfg.reports_dir / f"grid_{spec['id']}.json").read_text())
    from ..data.store import Store
    from .common import costs_for
    from .grid import make_loader
    store = Store(cfg.data_root)
    loader = make_loader(spec, cfg, store, spec["holdout_range"], spec.get("holdout_warmup_days") or 0)
    out = run_holdout(spec, dev, cfg, loader, lambda s, b: costs_for(s, float(b["close"].mean())),
                      cfg.reports_dir / "trials.json")
    (cfg.reports_dir / f"holdout_{spec['id']}.json").write_text(json.dumps(out, indent=2, default=str))
    print(json.dumps(out, indent=2, default=str))


if __name__ == "__main__":
    main()
