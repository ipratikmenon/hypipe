"""Control-room dashboard server (PHASE3_PLAN Step 14).

    python -m fx_commodities.dashboard      # http://127.0.0.1:8082

GET /            the static page in dashboard/index.html
GET /api/state   journal.db + reports/ assembled as JSON
GET /api/ohlcv   ?symbol=&from=&to= candles for a chart (epoch seconds)
Read-only: never writes to the journal, never touches the broker.
"""

from __future__ import annotations

import json
import os
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse

from common.journal import Journal

from .config import Settings, load_settings
from .data.store import Store

INDEX = Path(__file__).parent / "dashboard" / "index.html"


def _read_json(p: Path):
    try:
        return json.loads(p.read_text())
    except (OSError, ValueError):
        return None


def _events(journal_path: Path, kind: str, limit: int) -> list[dict]:
    import sqlite3
    con = sqlite3.connect(f"file:{journal_path}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    try:
        rows = con.execute("SELECT ts, level, kind, payload_json FROM events WHERE kind=? "
                           "ORDER BY id DESC LIMIT ?", (kind, limit)).fetchall()
    finally:
        con.close()
    return [{"ts": r["ts"], "level": r["level"], **json.loads(r["payload_json"] or "{}")}
            for r in rows]


def assemble_state(cfg: Settings) -> dict:
    now = datetime.now(timezone.utc)
    today = now.strftime("%Y-%m-%d")
    state: dict = {"ts": now.isoformat(), "journal": None, "reports": {}}
    if cfg.journal_path.exists():
        j = Journal(cfg.journal_path)
        try:
            state["risk"] = j.get_risk_state(today)
            state["open_positions"] = j.get_open_positions()
        finally:
            j.close()
        state["signals"] = _events(cfg.journal_path, "signal", 50)
        state["journal"] = str(cfg.journal_path)
    rd = Path(cfg.reports_dir)
    if rd.exists():
        for p in sorted(rd.glob("*.json")):
            data = _read_json(p)
            if data is not None:
                state["reports"][p.stem] = data
        trials = state["reports"].get("trials")
        if isinstance(trials, dict):
            state["trial_count"] = trials.get("count", len(trials.get("trials", [])))
    return state


def create_app(cfg: Settings | None = None) -> FastAPI:
    cfg = cfg or load_settings()
    app = FastAPI(title="fx_commodities dashboard", version="1.0")

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        return INDEX.read_text(encoding="utf-8")

    @app.get("/api/state")
    def state() -> dict:
        return assemble_state(cfg)

    @app.get("/api/ohlcv")
    def ohlcv(symbol: str, frm: str | None = None, to: str | None = None) -> dict:
        if symbol.upper() not in cfg.universe and symbol.upper() not in {"BTCUSD", "ETHUSD"}:
            raise HTTPException(404, f"unknown symbol {symbol}")
        try:
            d1 = date.fromisoformat(to) if to else date.today()
            d0 = date.fromisoformat(frm) if frm else d1 - timedelta(days=2)
        except ValueError:
            raise HTTPException(400, "dates must be YYYY-MM-DD")
        df = Store(cfg.data_root).read_ohlcv(symbol.upper(), d0, d1)
        if df.empty:
            return {"symbol": symbol.upper(), "candles": []}
        df = df.drop_duplicates("ts").sort_values("ts").tail(5000)
        return {"symbol": symbol.upper(), "candles": [
            {"time": int(r.ts), "open": r.open, "high": r.high, "low": r.low,
             "close": r.close} for r in df.itertuples()]}

    return app


app = create_app() if os.getenv("DASHBOARD_EAGER") else None


def main() -> None:
    import uvicorn
    uvicorn.run(create_app(), host="127.0.0.1", port=int(os.getenv("DASHBOARD_PORT", "8082")))


if __name__ == "__main__":
    main()
