"""Backfill 1-minute history from Dukascopy via the `dukascopy-node` CLI.

Dukascopy publishes free historical quotes for FX, metals and commodity CFDs.
Two downloads per symbol (bid and ask) give a REAL spread series; stored OHLC
is the mid price, so the backtester's half-spread-per-side fill model applies
exactly as in live. Volume is Dukascopy's quote volume (relative, not traded
volume) scaled to int and stored as tick_volume — no orderflow tier exists in
this data (use tier "NONE" in backtests).

    python -m fx_commodities.data.backfill_dukascopy --symbols EURUSD,XAUUSD \
        --from 2025-07-01 --to 2026-07-01

Needs Node.js (`npx`). Nothing is fetched unless you run this command.
"""

from __future__ import annotations

import argparse
import logging
import subprocess
import sys
import tempfile
from datetime import date, datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from ..config import load_settings
from .store import Store

log = logging.getLogger(__name__)

DUKA_IDS = {"EURUSD": "eurusd", "GBPUSD": "gbpusd", "USDJPY": "usdjpy",
            "XAUUSD": "xauusd", "XAGUSD": "xagusd", "WTI": "lightcmdusd",
            "NATGAS": "gascmdusd", "COPPER": "coppercmdusd"}
POINTS = {"EURUSD": 1e-5, "GBPUSD": 1e-5, "USDJPY": 1e-3, "XAUUSD": 1e-2,
          "XAGUSD": 1e-3, "WTI": 1e-3, "NATGAS": 1e-3, "COPPER": 1e-4}
VOLUME_SCALE = 1000          # quote volume -> integer tick_volume (relative only)


def parse_csv(path: Path) -> pd.DataFrame:
    """dukascopy-node CSV -> columns ts (epoch s), open, high, low, close, volume."""
    df = pd.read_csv(path)
    df.columns = [c.strip().lower() for c in df.columns]
    t = df["timestamp"]
    if pd.api.types.is_numeric_dtype(t):
        ts = (t.astype("int64") // 1000) if t.iloc[0] > 1e11 else t.astype("int64")
    else:
        ts = (pd.to_datetime(t, utc=True) - pd.Timestamp("1970-01-01", tz="UTC")) // pd.Timedelta(seconds=1)
    out = pd.DataFrame({"ts": ts.to_numpy(), "open": df["open"], "high": df["high"],
                        "low": df["low"], "close": df["close"],
                        "volume": df["volume"] if "volume" in df else 0.0})
    return out.drop_duplicates("ts").sort_values("ts").reset_index(drop=True)


def merge_bid_ask(bid: pd.DataFrame, ask: pd.DataFrame, point: float) -> pd.DataFrame:
    """Inner-join on bar open time. OHLC = mid; spread_points from closes.
    Crossed/zero-spread-negative rows (ask < bid) are dropped as bad data."""
    m = bid.merge(ask, on="ts", suffixes=("_b", "_a"))
    spread = (m["close_a"] - m["close_b"]) / point
    m = m[spread >= 0].copy()
    spread = spread[m.index]
    out = pd.DataFrame({"ts": m["ts"]})
    for c in ("open", "high", "low", "close"):
        out[c] = (m[f"{c}_b"] + m[f"{c}_a"]) / 2.0
    out["tick_volume"] = (m["volume_b"] * VOLUME_SCALE).round().astype("int64")
    out["spread_points"] = spread.round().astype("int32")
    return out.reset_index(drop=True)


def run_cli(duka_id: str, start: date, end: date, side: str, out_dir: Path) -> Path:
    cmd = ["npx", "--yes", "dukascopy-node", "-i", duka_id, "-from", start.isoformat(),
           "-to", end.isoformat(), "-t", "m1", "-p", side, "-f", "csv", "-v", "true",
           "-dir", str(out_dir), "-s"]
    log.info("running: %s", " ".join(cmd))
    subprocess.run(cmd, check=True, shell=(sys.platform == "win32"))   # npx.cmd on Windows
    files = sorted(out_dir.glob(f"{duka_id}-m1-{side}-*.csv"), key=lambda p: p.stat().st_mtime)
    if not files:
        raise RuntimeError(f"dukascopy-node produced no file for {duka_id} {side}")
    return files[-1]


def write_to_store(store: Store, symbol: str, merged: pd.DataFrame) -> int:
    existing = store._existing_ts(symbol)
    new = merged[~merged["ts"].isin(existing)] if existing else merged
    candles = [SimpleNamespace(ts=int(r.ts), open=r.open, high=r.high, low=r.low,
                               close=r.close, tick_volume=int(r.tick_volume),
                               spread_points=int(r.spread_points), real_volume=0)
               for r in new.itertuples()]
    store._write_ohlcv(symbol, candles)
    return len(candles)


def backfill(store: Store, symbol: str, start: date, end: date) -> int:
    if symbol not in DUKA_IDS:
        raise SystemExit(f"{symbol}: no Dukascopy id mapped ({sorted(DUKA_IDS)})")
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        bid = parse_csv(run_cli(DUKA_IDS[symbol], start, end, "bid", d))
        ask = parse_csv(run_cli(DUKA_IDS[symbol], start, end, "ask", d))
    return write_to_store(store, symbol, merge_bid_ask(bid, ask, POINTS[symbol]))


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbols", default="EURUSD,GBPUSD,USDJPY,XAUUSD")
    ap.add_argument("--from", dest="start", required=True, type=date.fromisoformat)
    ap.add_argument("--to", dest="end", required=True, type=date.fromisoformat)
    a = ap.parse_args()
    store = Store(load_settings().data_root)
    for s in [x.strip().upper() for x in a.symbols.split(",") if x.strip()]:
        n = backfill(store, s, a.start, a.end)
        log.info("%s: wrote %d new 1m bars", s, n)


if __name__ == "__main__":
    main()
