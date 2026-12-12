"""Crypto perpetuals recorder: real aggressor-side trades + derivatives state.

    python -m fx_commodities.data.record_perps

Writes to the same Parquet lake as the FX/spot recorders:
  ticks       aggTrade (side=+1 buyer-aggressed / -1 seller-aggressed) and best-bid/ask quotes
  dom         20-level depth snapshots @100 ms
  perp_stats  mark/index/funding (1 s), liquidations, open interest (30 s)

Env: PERP_UNIVERSE (default BTCUSDT-PERP,ETHUSDT-PERP,XAUUSDT-PERP), PERP_DEPTH=0 to skip
depth (about 90% of the bytes). Public endpoints only: no account, no keys.
"""

from __future__ import annotations

import json
import logging
import os
import signal

from ..broker.perps_adapter import BinancePerpsAdapter, default_symbol_map
from ..config import load_settings
from .recorder import Recorder


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s %(message)s")
    cfg = load_settings()
    universe = [s.strip().upper() for s in
                os.getenv("PERP_UNIVERSE", "BTCUSDT-PERP,ETHUSDT-PERP,XAUUSDT-PERP").split(",") if s.strip()]
    with_depth = os.getenv("PERP_DEPTH", "1") != "0"
    smap = default_symbol_map(universe)
    adapter = BinancePerpsAdapter(smap, with_depth=with_depth)
    adapter.connect()

    cfg.reports_dir.mkdir(parents=True, exist_ok=True)
    p = cfg.reports_dir / "capabilities.json"
    caps = json.loads(p.read_text()) if p.exists() else {}
    for k in universe:
        caps[k] = {"broker_symbol": smap[k], "has_dom": with_depth, "has_last_ticks": True,
                   "has_real_volume": True, "has_aggressor_side": True, "has_perp_stats": True,
                   "venue": "binance-usdm-futures-public"}
    p.write_text(json.dumps(caps, indent=2))

    rec = Recorder(adapter=adapter, tick_symbols=universe,
                   dom_symbols=universe if with_depth else [],
                   stats_symbols=universe, data_root=cfg.data_root,
                   flush_interval_s=cfg.flush_interval_s)
    signal.signal(signal.SIGINT, lambda *_: rec.stop())
    signal.signal(signal.SIGTERM, lambda *_: rec.stop())
    logging.getLogger(__name__).info("perps recorder starting: %s", universe)
    try:
        rec.run()
    finally:
        adapter.shutdown()
        logging.getLogger(__name__).info("gaps_filled=%d gaps_lost=%d backfilled=%d",
                                         adapter.gaps_filled, adapter.gaps_lost, adapter.trades_backfilled)


if __name__ == "__main__":
    main()
