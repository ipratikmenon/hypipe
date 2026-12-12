"""Phase 2 baseline runner: DEMA baseline vs zone-confirmed baseline + the
§9.1b confirmation study.

    python -m fx_commodities.backtest.run_baseline --symbol BTCUSD [--confirmed]
"""

from __future__ import annotations

import argparse
import json

import pandas as pd

from ..confirmation import ZoneConfirmationGate
from ..config import Settings, load_settings
from ..features.zones import ZoneSet
from .baseline import DemaBaseline, ZoneConfirmedBaseline
from .common import crypto_costs, load_bars, synthetic_bars, synthetic_costs
from .engine import Backtester, confirmation_study


def run_baseline(bars: pd.DataFrame, cfg: Settings, costs, confirmed: bool = False,
                 lots: float = 0.01) -> dict:
    bars = bars.reset_index(drop=True)
    out = {"n_bars": len(bars)}
    base = DemaBaseline(cfg.pt_mult, cfg.sl_mult, lots=lots)
    out["dema_baseline"] = Backtester(bars, costs, cfg.max_hold_bars).run(base).metrics()
    if confirmed:
        zones = ZoneSet(cfg.zone_width_atr, cfg.pivot_n, costs.point, cfg.zone_round_grid_points)
        zones.seed_pivots(bars)
        gate = ZoneConfirmationGate(cfg.n_confirm, cfg.confirm_violate_frac,
                                    cfg.entry_window_bars, cfg.min_wick_ratio)
        strat = ZoneConfirmedBaseline(zones, gate, pt_mult=cfg.pt_mult,
                                      sl_mult=cfg.sl_mult, lots=lots)
        out["zone_confirmed"] = Backtester(bars, costs, cfg.max_hold_bars).run(strat).metrics()
        out["confirmation_study"] = confirmation_study(
            bars, strat.touches, cfg.pt_mult, cfg.sl_mult, cfg.max_hold_bars)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbol", default="BTCUSD")
    ap.add_argument("--confirmed", action="store_true")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--fee-bps", type=float, default=5.0)
    a = ap.parse_args()
    cfg = load_settings()
    if a.synthetic:
        bars, costs, sym = synthetic_bars(288 * 30), synthetic_costs(), "SYNTH"
    else:
        from ..data.store import Store
        bars = load_bars(Store(cfg.data_root), a.symbol)
        costs, sym = crypto_costs(float(bars["close"].mean()), a.fee_bps), a.symbol
    rep = run_baseline(bars, cfg, costs, a.confirmed)
    rep["symbol"] = sym
    cfg.reports_dir.mkdir(parents=True, exist_ok=True)
    path = cfg.reports_dir / f"baseline_{sym}.json"
    path.write_text(json.dumps(rep, indent=2, default=str))
    print(json.dumps(rep, indent=2, default=str))
    print("report:", path)


if __name__ == "__main__":
    main()
