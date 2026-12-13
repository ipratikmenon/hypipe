"""Backfill Binance spot 1-minute klines (monthly public archives) into the ohlcv lake.

Source: data.binance.vision/data/spot/monthly/klines/<SYMBOL>/1m (free, no account); each zip
is verified against its published SHA-256. BTCUSDT spot goes back to 2017-08. Stored under the
repo's crypto key (BTCUSD). Binance switched spot timestamps from milliseconds to microseconds
in 2025; both are handled. Idempotent: bars already in the lake are skipped.

    python -m fx_commodities.data.backfill_binance_klines --symbol BTCUSDT --key BTCUSD --from 2017-09 --to 2026-11

Volume: tick_volume = number of trades, real_volume = whole base units. spread_points = 0
(no quotes in klines); backtests charge taker fee + slippage instead.
"""

from __future__ import annotations

import argparse
import io
import logging
import zipfile
from pathlib import Path

import pandas as pd
import requests

from ..broker.base import Candle
from ..config import load_settings
from .backfill_aggtrades import sha256_ok
from .store import Store

log = logging.getLogger(__name__)
BASE = "https://data.binance.vision/data/spot/monthly/klines"
COLS = ["open_time", "open", "high", "low", "close", "volume", "close_time", "quote_volume",
        "n_trades", "taker_buy_base", "taker_buy_quote", "ignore"]


def csv_to_candles(raw: bytes) -> list[Candle]:
    df = pd.read_csv(io.BytesIO(raw), header=None, names=COLS, usecols=range(9))
    if df.empty:
        return []
    ts = df["open_time"].astype("int64")
    ts = ts.where(ts < 10**14, ts // 1000)               # microseconds (2025+) -> ms
    secs = (ts // 1000).tolist()
    return [Candle(ts=s, open=o, high=h, low=l, close=c, tick_volume=int(n), spread_points=0,
                   real_volume=int(v))
            for s, o, h, l, c, v, n in zip(secs, df["open"], df["high"], df["low"], df["close"],
                                          df["volume"], df["n_trades"])]


def month_range(start: str, end: str):
    y, m = map(int, start.split("-"))
    ye, me = map(int, end.split("-"))
    while (y, m) <= (ye, me):
        yield f"{y:04d}-{m:02d}"
        m += 1
        if m == 13:
            y, m = y + 1, 1


def backfill_month(store: Store, symbol: str, key: str, ym: str, existing: set[int], workdir: Path) -> str:
    name = f"{symbol}-1m-{ym}"
    zp = workdir / f"{name}.zip"
    try:
        r = requests.get(f"{BASE}/{symbol}/1m/{name}.zip", timeout=120)
        if r.status_code == 404:
            return "missing"
        r.raise_for_status()
        zp.write_bytes(r.content)
        cs = requests.get(f"{BASE}/{symbol}/1m/{name}.zip.CHECKSUM", timeout=30)
        cs.raise_for_status()
        if not sha256_ok(zp, cs.text):
            return "checksum-mismatch"
        with zipfile.ZipFile(zp) as z:
            raw = z.read(z.namelist()[0])
        fresh = [c for c in csv_to_candles(raw) if c.ts not in existing]
        if fresh:
            store._write_ohlcv(key, fresh)
            existing.update(c.ts for c in fresh)
        return f"ok:{len(fresh)}"
    finally:
        zp.unlink(missing_ok=True)


def main() -> None:
    import tempfile
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbol", default="BTCUSDT")
    ap.add_argument("--key", default="BTCUSD")
    ap.add_argument("--from", dest="start", required=True, help="YYYY-MM")
    ap.add_argument("--to", dest="end", required=True, help="YYYY-MM")
    a = ap.parse_args()
    store = Store(load_settings().data_root)
    existing = store._existing_ts(a.key)
    counts: dict[str, int] = {}
    with tempfile.TemporaryDirectory(prefix="klines_") as td:
        for ym in month_range(a.start, a.end):
            try:
                res = backfill_month(store, a.symbol, a.key, ym, existing, Path(td))
            except Exception as exc:
                res = "error"
                log.warning("%s failed: %s", ym, exc)
            tag = res.split(":")[0]
            counts[tag] = counts.get(tag, 0) + 1
            if ym.endswith(("-01", "-07")) or tag != "ok":
                log.info("%s %s", ym, res)
    log.info("%s -> %s done: %s", a.symbol, a.key, counts)


if __name__ == "__main__":
    main()
