"""Backfill Binance USD-M futures public archives used by the high-win-rate plan.

Datasets (data.binance.vision/data/futures/um, free, no account, SHA-256 checked):
  bookDepth  daily    cumulative depth at +/-0.2,1,2,3,4,5 % from mid, ~every 30 s
  metrics    daily    open interest, top-trader and global long/short ratios, taker L/S volume ratio (5 min)
  klines     monthly  1m OHLCV + trade count + taker-buy volume (aggressor delta per minute)

Cache layout (idempotent; one parquet per archive file):
  data_root/_cache/um/<dataset>/<SYMBOL>/<YYYY-MM-DD | YYYY-MM>.parquet

    python -m fx_commodities.data.backfill_binance_um --symbol BTCUSDT --from 2023-01-01 --to 2026-12-11
"""

from __future__ import annotations

import argparse
import io
import logging
import os
import tempfile
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from .backfill_aggtrades import sha256_ok

log = logging.getLogger(__name__)
BASE = "https://data.binance.vision/data/futures/um"


def cache_path(data_root: Path, dataset: str, symbol: str, stamp: str) -> Path:
    return Path(data_root) / "_cache" / "um" / dataset / symbol / f"{stamp}.parquet"


def _to_ms(s: pd.Series) -> np.ndarray:
    # explicit unit: pandas may parse strings at second resolution, so a bare int64 cast is unsafe
    return pd.to_datetime(s, utc=True).dt.as_unit("ms").astype("int64").to_numpy()


def parse_book_depth(raw: bytes) -> pd.DataFrame:
    """Long rows (timestamp, percentage, depth, notional) -> one wide row per snapshot:
    ts_ms, bid_<p>, ask_<p> (cumulative base-asset depth within p% of mid)."""
    df = pd.read_csv(io.BytesIO(raw))
    df["ts_ms"] = _to_ms(df["timestamp"])
    pct = df["percentage"].astype(float)
    df["col"] = np.where(pct < 0, "bid_", "ask_") + pct.abs().map(lambda x: f"{x:g}")
    w = df.pivot_table(index="ts_ms", columns="col", values="depth", aggfunc="last")
    w.columns.name = None
    return w.reset_index().sort_values("ts_ms")


def parse_metrics(raw: bytes) -> pd.DataFrame:
    df = pd.read_csv(io.BytesIO(raw))
    out = pd.DataFrame({"ts_ms": _to_ms(df["create_time"])})
    names = {"sum_open_interest": "oi", "sum_open_interest_value": "oi_value",
             "count_toptrader_long_short_ratio": "top_ls_accounts",
             "sum_toptrader_long_short_ratio": "top_ls_positions",
             "count_long_short_ratio": "ls_accounts",
             "sum_taker_long_short_vol_ratio": "taker_ls_vol"}
    for src, dst in names.items():
        out[dst] = pd.to_numeric(df.get(src), errors="coerce")
    return out.sort_values("ts_ms")


def parse_klines(raw: bytes) -> pd.DataFrame:
    head = raw[:20].lower()
    cols = ["open_time", "open", "high", "low", "close", "volume", "close_time", "quote_volume",
            "count", "taker_buy_volume", "taker_buy_quote_volume", "ignore"]
    df = pd.read_csv(io.BytesIO(raw), header=0 if head.startswith(b"open_time") else None, names=cols)
    ts = df["open_time"].astype("int64")
    ts = ts.where(ts < 10**14, ts // 1000)                 # microsecond timestamps -> ms
    return pd.DataFrame({"ts_ms": ts, "open": df["open"], "high": df["high"], "low": df["low"],
                         "close": df["close"], "volume": df["volume"], "n_trades": df["count"],
                         "taker_buy_vol": df["taker_buy_volume"]})


def parse_premium(raw: bytes) -> pd.DataFrame:
    """premiumIndexKlines 1m: perp price vs index, as a fraction (basis). Same layout as klines."""
    k = parse_klines(raw)
    return k[["ts_ms", "open", "high", "low", "close"]].rename(columns={"close": "premium"}) \
        .drop(columns=["open", "high", "low"])


def parse_funding(raw: bytes) -> pd.DataFrame:
    df = pd.read_csv(io.BytesIO(raw))
    ts = df["calc_time"].astype("int64")
    ts = ts.where(ts < 10**14, ts // 1000)
    return pd.DataFrame({"ts_ms": ts, "funding": pd.to_numeric(df["last_funding_rate"], errors="coerce")}) \
        .sort_values("ts_ms")


PARSERS = {"bookDepth": parse_book_depth, "metrics": parse_metrics, "klines": parse_klines,
           "premiumIndexKlines": parse_premium, "fundingRate": parse_funding}
MONTHLY = ("klines", "premiumIndexKlines", "fundingRate")


def fetch_one(data_root: Path, dataset: str, symbol: str, stamp: str, workdir: Path) -> str:
    out = cache_path(data_root, dataset, symbol, stamp)
    if out.exists():
        return "skip"
    per = "daily" if len(stamp) == 10 else "monthly"      # daily files fill the not-yet-closed month
    if dataset == "klines":
        url = f"{BASE}/{per}/klines/{symbol}/1m/{symbol}-1m-{stamp}.zip"
    elif dataset == "premiumIndexKlines":
        url = f"{BASE}/{per}/premiumIndexKlines/{symbol}/1m/{symbol}-1m-{stamp}.zip"
    elif dataset == "fundingRate":
        url = f"{BASE}/monthly/fundingRate/{symbol}/{symbol}-fundingRate-{stamp}.zip"
    else:
        url = f"{BASE}/daily/{dataset}/{symbol}/{symbol}-{dataset}-{stamp}.zip"
    zp = workdir / f"{dataset}-{symbol}-{stamp}.zip"
    try:
        r = requests.get(url, timeout=120)
        if r.status_code == 404:
            return "missing"
        r.raise_for_status()
        zp.write_bytes(r.content)
        cs = requests.get(url + ".CHECKSUM", timeout=30)
        cs.raise_for_status()
        if not sha256_ok(zp, cs.text):
            return "checksum-mismatch"
        with zipfile.ZipFile(zp) as z:
            raw = z.read(z.namelist()[0])
        df = PARSERS[dataset](raw)
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(".tmp")
        df.to_parquet(tmp, index=False, compression="zstd")
        os.replace(tmp, out)
        return f"ok:{len(df)}"
    finally:
        zp.unlink(missing_ok=True)


def stamps(dataset: str, d0: date, d1: date) -> list[str]:
    if dataset in MONTHLY:
        out, y, m = [], d0.year, d0.month
        while (y, m) <= (d1.year, d1.month):
            out.append(f"{y:04d}-{m:02d}")
            y, m = (y + 1, 1) if m == 12 else (y, m + 1)
        return out
    return [(d0 + timedelta(days=i)).isoformat() for i in range((d1 - d0).days + 1)]


def read_cache(data_root: Path, dataset: str, symbol: str, d0: date, d1: date) -> pd.DataFrame:
    files = [cache_path(data_root, dataset, symbol, s) for s in stamps(dataset, d0, d1)]
    if dataset in ("klines", "premiumIndexKlines"):       # plus per-day files for a month not yet published
        d = cache_path(data_root, dataset, symbol, "x").parent
        files += [fp for fp in sorted(d.glob("????-??-??.parquet")) if d0 <= date.fromisoformat(fp.stem) <= d1]
    parts = [pd.read_parquet(f) for f in files if f.exists()]
    if not parts:
        return pd.DataFrame()
    df = pd.concat(parts, ignore_index=True).drop_duplicates("ts_ms").sort_values("ts_ms")
    lo = pd.Timestamp(d0, tz="UTC").value // 10**6
    hi = pd.Timestamp(d1 + timedelta(days=1), tz="UTC").value // 10**6
    return df[(df["ts_ms"] >= lo) & (df["ts_ms"] < hi)].reset_index(drop=True)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    from ..config import load_settings
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbol", required=True)
    ap.add_argument("--from", dest="d0", required=True)
    ap.add_argument("--to", dest="d1", required=True)
    ap.add_argument("--datasets", default="klines,metrics,bookDepth")
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    root = load_settings().data_root
    d0, d1 = date.fromisoformat(a.d0), date.fromisoformat(a.d1)
    with tempfile.TemporaryDirectory(prefix="um_") as td:
        for ds in a.datasets.split(","):
            todo = stamps(ds, d0, d1)
            with ThreadPoolExecutor(a.workers) as ex:
                res = list(ex.map(lambda s: _safe(root, ds, a.symbol, s, Path(td)), todo))
            counts: dict[str, int] = {}
            for s, r in zip(todo, res):
                tag = r.split(":")[0]
                counts[tag] = counts.get(tag, 0) + 1
                if tag not in ("ok", "skip"):
                    log.info("%s %s %s: %s", a.symbol, ds, s, r)
            log.info("%s %s done: %s", a.symbol, ds, counts)


def _safe(root, ds, sym, stamp, td) -> str:
    try:
        return fetch_one(root, ds, sym, stamp, td)
    except Exception as exc:              # network blip: re-run fills it
        return f"error:{exc}"


def refresh_funding(data_root: Path, symbol: str, month: str) -> int:
    """Funding history for a month that has no archive yet (public REST, no key). Rewrites the month file."""
    y, m = int(month[:4]), int(month[5:7])
    start = pd.Timestamp(year=y, month=m, day=1, tz="UTC")
    end = start + pd.offsets.MonthBegin(1)
    r = requests.get("https://fapi.binance.com/fapi/v1/fundingRate", timeout=30,
                     params={"symbol": symbol, "startTime": int(start.timestamp() * 1000),
                             "endTime": int(end.timestamp() * 1000), "limit": 1000})
    r.raise_for_status()
    rows = r.json()
    if not rows:
        return 0
    df = pd.DataFrame({"ts_ms": [int(x["fundingTime"]) for x in rows],
                       "funding": [float(x["fundingRate"]) for x in rows]}).sort_values("ts_ms")
    out = cache_path(data_root, "fundingRate", symbol, month)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    df.to_parquet(tmp, index=False, compression="zstd")
    os.replace(tmp, out)
    return len(df)


if __name__ == "__main__":
    main()
