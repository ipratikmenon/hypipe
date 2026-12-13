"""Backfill Binance USD-M perpetual aggTrades (true aggressor side) into the lake.

Source: data.binance.vision daily archives (public, free, no account). Each day's zip is
checked against its published SHA-256, converted to the `ticks` schema and written as
ONE deterministic part file per day (`part-hist-aggtrades.parquet`), so re-runs are
idempotent and never duplicate. Today's (UTC) partial day is skipped - the live
recorder owns it.

    python -m fx_commodities.data.backfill_aggtrades --symbols BTCUSDT,XAUUSDT --from 2025-12-11

Rows: bid = ask = trade price (the archive has no quotes), side = +1 buyer aggressed,
-1 seller aggressed (is_buyer_maker=true means the seller aggressed).
"""

from __future__ import annotations

import argparse
import hashlib
import io
import logging
import os
import tempfile
import zipfile
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.csv as pacsv
import pyarrow.parquet as pq
import requests

from . import schemas

logger = logging.getLogger(__name__)
BASE = os.getenv("BINANCE_VISION_BASE", "https://data.binance.vision/data/futures/um/daily/aggTrades")
PART_NAME = "part-hist-aggtrades.parquet"


def key_for(symbol: str) -> str:
    return f"{symbol}-PERP"


def csv_to_ticks(raw: bytes, key: str) -> pa.Table:
    """Archive CSV (header optional) -> ticks table."""
    names = ["agg_trade_id", "price", "quantity", "first_trade_id", "last_trade_id",
             "transact_time", "is_buyer_maker"]
    head = raw[:64].lstrip().lower()
    skip = 1 if head.startswith(b"agg_trade_id") else 0
    t = pacsv.read_csv(
        io.BytesIO(raw),
        read_options=pacsv.ReadOptions(column_names=names, skip_rows=skip),
        convert_options=pacsv.ConvertOptions(column_types={
            "price": pa.float64(), "quantity": pa.float64(), "transact_time": pa.int64(),
            "is_buyer_maker": pa.bool_()}, include_columns=["price", "quantity", "transact_time", "is_buyer_maker"]))
    price = t["price"].to_numpy()
    maker = t["is_buyer_maker"].to_numpy(zero_copy_only=False).astype(bool)
    n = len(price)
    return pa.Table.from_arrays([
        pa.array(t["transact_time"].to_numpy(), pa.int64()),
        pa.array([key] * n, pa.string()),
        pa.array(price), pa.array(price), pa.array(price),
        pa.array(t["quantity"].to_numpy()),
        pa.array(np.where(maker, -1, 1).astype(np.int8), pa.int8()),
    ], schema=schemas.TICKS)


def _download(url: str, dest: Path) -> bool:
    r = requests.get(url, stream=True, timeout=60)
    if r.status_code == 404:
        return False
    r.raise_for_status()
    with open(dest, "wb") as f:
        for chunk in r.iter_content(1 << 20):
            f.write(chunk)
    return True


def sha256_ok(zip_path: Path, checksum_text: str) -> bool:
    want = checksum_text.split()[0].lower()
    h = hashlib.sha256()
    with open(zip_path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest() == want


def write_day(data_root: Path, key: str, day: date, table: pa.Table) -> int:
    out_dir = Path(data_root) / "ticks" / f"symbol={key}" / f"date={day.isoformat()}"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / PART_NAME
    tmp = path.with_suffix(".parquet.tmp")
    pq.write_table(table, tmp, compression="zstd")
    os.replace(tmp, path)                      # atomic, overwrites -> idempotent
    return table.num_rows


def backfill_day(data_root: Path, symbol: str, day: date, workdir: Path) -> str:
    key = key_for(symbol)
    if (Path(data_root) / "ticks" / f"symbol={key}" / f"date={day.isoformat()}" / PART_NAME).exists():
        return "skip"
    name = f"{symbol}-aggTrades-{day.isoformat()}"
    zp = workdir / f"{name}.zip"
    try:
        if not _download(f"{BASE}/{symbol}/{name}.zip", zp):
            return "missing"
        cs = requests.get(f"{BASE}/{symbol}/{name}.zip.CHECKSUM", timeout=30)
        cs.raise_for_status()
        if not sha256_ok(zp, cs.text):
            return "checksum-mismatch"
        with zipfile.ZipFile(zp) as z:
            raw = z.read(z.namelist()[0])
        tbl = csv_to_ticks(raw, key)
        if tbl.num_rows == 0:
            return "empty"
        write_day(data_root, key, day, tbl)
        return f"ok:{tbl.num_rows}"
    finally:
        zp.unlink(missing_ok=True)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    from ..config import load_settings
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbols", default="BTCUSDT,XAUUSDT")
    ap.add_argument("--from", dest="d0", required=True)
    ap.add_argument("--to", dest="d1", default=None, help="inclusive; default yesterday UTC")
    a = ap.parse_args()
    cfg = load_settings()
    today = datetime.now(timezone.utc).date()
    d0 = date.fromisoformat(a.d0)
    d1 = min(date.fromisoformat(a.d1) if a.d1 else today - timedelta(days=1), today - timedelta(days=1))
    with tempfile.TemporaryDirectory(prefix="aggtrades_") as td:
        for sym in [s.strip().upper() for s in a.symbols.split(",") if s.strip()]:
            counts: dict[str, int] = {}
            rows = 0
            d = d0
            while d <= d1:
                try:
                    res = backfill_day(cfg.data_root, sym, d, Path(td))
                except Exception as exc:                      # network blip: log, continue, re-run fills it
                    res = "error"
                    logger.warning("%s %s failed: %s", sym, d, exc)
                tag = res.split(":")[0]
                counts[tag] = counts.get(tag, 0) + 1
                if tag == "ok":
                    rows += int(res.split(":")[1])
                if tag in ("ok", "checksum-mismatch") or d.day == 1:
                    logger.info("%s %s %s", sym, d, res)
                d += timedelta(days=1)
            logger.info("%s done: %s, %d trades written", sym, counts, rows)


if __name__ == "__main__":
    main()
