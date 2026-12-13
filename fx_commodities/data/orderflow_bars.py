"""1-minute bars with true aggressor-side flow, built from the recorded/backfilled
`ticks` table (perps: side from Binance's maker flag).

One cache file per (symbol, UTC day): data_root/_cache/orderflow_1m/<key>/date=YYYY-MM-DD.parquet.
"Big" trades use the PREVIOUS day's 99th-percentile trade size as the threshold, so
no bar ever depends on later data. The first day available has no previous day and
gets big_* = 0.

    python -m fx_commodities.data.orderflow_bars --symbols BTCUSDT-PERP,XAUUSDT-PERP --from 2025-12-11
"""

from __future__ import annotations

import argparse
import logging
import os
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as ds
import pyarrow.parquet as pq

logger = logging.getLogger(__name__)
FLOW_COLS = ["buy_vol", "sell_vol", "big_buy", "big_sell", "n_buy", "n_sell"]


def cache_dir(data_root: Path, key: str) -> Path:
    return Path(data_root) / "_cache" / "orderflow_1m" / key


def _day_ticks(data_root: Path, key: str, day: date, columns: list[str]) -> pd.DataFrame:
    base = Path(data_root) / "ticks" / f"symbol={key}" / f"date={day.isoformat()}"
    files = sorted(base.glob("part-*.parquet")) if base.exists() else []
    if not files:
        return pd.DataFrame(columns=columns)
    return ds.dataset([str(f) for f in files], format="parquet").to_table(columns=columns).to_pandas()


def flow_bars_1m(ticks: pd.DataFrame, big_threshold: float | None) -> pd.DataFrame:
    """ticks: ts_ms,last,volume,side (only side != 0 rows are trades)."""
    t = ticks[ticks["side"] != 0]
    if t.empty:
        return pd.DataFrame()
    t = t.iloc[np.argsort(t["ts_ms"].to_numpy(), kind="stable")]
    vol, side = t["volume"].to_numpy(float), t["side"].to_numpy()
    big = (vol >= big_threshold) if big_threshold is not None else np.zeros(len(t), bool)
    df = pd.DataFrame({
        "m": t["ts_ms"].to_numpy() // 60_000 * 60_000, "p": t["last"].to_numpy(), "v": vol,
        "buy": np.where(side > 0, vol, 0.0), "sell": np.where(side < 0, vol, 0.0),
        "bbuy": np.where(big & (side > 0), vol, 0.0), "bsell": np.where(big & (side < 0), vol, 0.0),
        "nb": (side > 0).astype(int), "ns": (side < 0).astype(int)})
    g = df.groupby("m", sort=True)
    out = pd.DataFrame({
        "ts_open_ms": g["p"].first().index.to_numpy(np.int64),
        "open": g["p"].first().to_numpy(), "high": g["p"].max().to_numpy(),
        "low": g["p"].min().to_numpy(), "close": g["p"].last().to_numpy(),
        "volume": g["v"].sum().to_numpy(), "n_trades": g["p"].count().to_numpy(np.int64),
        "buy_vol": g["buy"].sum().to_numpy(), "sell_vol": g["sell"].sum().to_numpy(),
        "big_buy": g["bbuy"].sum().to_numpy(), "big_sell": g["bsell"].sum().to_numpy(),
        "n_buy": g["nb"].sum().to_numpy(np.int64), "n_sell": g["ns"].sum().to_numpy(np.int64)})
    return out


def build_day(data_root: Path, key: str, day: date, force: bool = False) -> int:
    out = cache_dir(data_root, key) / f"date={day.isoformat()}.parquet"
    if out.exists() and not force:
        return -1
    cur = _day_ticks(data_root, key, day, ["ts_ms", "last", "volume", "side"])
    if cur.empty:
        return 0
    prev = _day_ticks(data_root, key, day - timedelta(days=1), ["volume", "side"])
    prev = prev[prev["side"] != 0]
    thr = float(np.quantile(prev["volume"], 0.99)) if len(prev) >= 1000 else None
    bars = flow_bars_1m(cur, thr)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    bars.to_parquet(tmp, compression="zstd", index=False)
    os.replace(tmp, out)
    return len(bars)


def read_flow_1m(data_root: Path, key: str, d0: date, d1: date) -> pd.DataFrame:
    base = cache_dir(data_root, key)
    files, d = [], d0
    while d <= d1:
        f = base / f"date={d.isoformat()}.parquet"
        if f.exists():
            files.append(f)
        d += timedelta(days=1)
    if not files:
        return pd.DataFrame()
    return pd.concat([pq.read_table(f).to_pandas() for f in files], ignore_index=True)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    from ..config import load_settings
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbols", default="BTCUSDT-PERP,XAUUSDT-PERP")
    ap.add_argument("--from", dest="d0", required=True)
    ap.add_argument("--to", dest="d1", default=None)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    cfg = load_settings()
    d1 = date.fromisoformat(a.d1) if a.d1 else date.today() - timedelta(days=1)
    for key in [s.strip() for s in a.symbols.split(",") if s.strip()]:
        d, n_days, n_bars = date.fromisoformat(a.d0), 0, 0
        while d <= d1:
            n = build_day(cfg.data_root, key, d, a.force)
            if n > 0:
                n_days, n_bars = n_days + 1, n_bars + n
            if d.day == 1:
                logger.info("%s %s", key, d)
            d += timedelta(days=1)
        logger.info("%s: built %d days, %d 1m bars", key, n_days, n_bars)


if __name__ == "__main__":
    main()
