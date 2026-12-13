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
CHART = Path(__file__).parent / "dashboard" / "chart.html"
TIMEFRAMES = (1, 5, 15, 30, 60)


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


def _latest_date(cfg: Settings, symbol: str) -> date:
    """Newest stored partition for the symbol (falls back to today)."""
    base = Path(cfg.data_root) / "ohlcv" / f"symbol={symbol}"
    days = sorted(d.name.split("=", 1)[1] for d in base.glob("date=*")) if base.exists() else []
    return date.fromisoformat(days[-1]) if days else date.today()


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

    @app.get("/chart", response_class=HTMLResponse)
    def chart_page() -> str:
        return CHART.read_text(encoding="utf-8")

    @app.get("/api/predict")
    def predict(symbol: str, ts: int) -> dict:
        """Research prediction at the close of the 1-minute bar opening at `ts` (epoch seconds).
        Futures symbol only (BTCUSD -> BTCUSDT). Refuses sealed-holdout times."""
        from .model.predictor import PanelSpec, SealedHoldout, load_panel, predict_at
        sym = symbol.upper()
        sym = sym + "T" if sym.endswith("USD") else sym
        spec = PanelSpec(symbol=sym)
        art = load_panel(cfg.data_root, spec)
        if art is None:
            raise HTTPException(404, f"no trained panel model for {sym}; run "
                                     "python -m fx_commodities.model.predictor --train")
        try:
            return predict_at(cfg.data_root, art, int(ts) * 1000 // 60_000 * 60_000)
        except SealedHoldout as exc:
            raise HTTPException(403, str(exc))
        except KeyError as exc:
            raise HTTPException(404, str(exc.args[0]))

    @app.get("/api/symbols")
    def symbols() -> dict:
        base = Path(cfg.data_root) / "ohlcv"
        have = sorted(d.name.split("=", 1)[1] for d in base.glob("symbol=*")) if base.exists() else []
        return {"symbols": have, "timeframes": list(TIMEFRAMES)}

    @app.get("/api/chart")
    def chart(symbol: str, minutes: int = 5, bars: int = 500, end: str | None = None) -> dict:
        from .chart_data import build_chart_payload
        from .backtest.common import load_bars
        from .features.zones import ZoneSet
        from .model.kalman import kalman_trend
        import numpy as np
        sym = symbol.upper()
        if minutes not in TIMEFRAMES:
            raise HTTPException(400, f"minutes must be one of {TIMEFRAMES}")
        bars = max(50, min(int(bars), 3000))
        try:
            end_d = date.fromisoformat(end) if end else _latest_date(cfg, sym)
        except ValueError:
            raise HTTPException(400, "end must be YYYY-MM-DD")
        days = int(bars * minutes / 1440 * 1.6) + 4
        store = Store(cfg.data_root)
        ohlcv = store.read_ohlcv(sym, end_d - timedelta(days=days), end_d)
        if ohlcv.empty:
            raise HTTPException(404, f"no data for {sym}")
        from .features.bars import bars_from_ohlcv
        from .features.indicators import add_classical
        b = bars_from_ohlcv(ohlcv.drop_duplicates("ts"))
        if minutes > 1:
            b = b.set_index("ts_utc").resample(f"{minutes}min").agg(
                {"open": "first", "high": "max", "low": "min", "close": "last",
                 "tick_volume": "sum", "spread_mean_points": "mean", "ts_open_ms": "first",
                 "ts_close_ms": "last", "up_ticks": "sum", "down_ticks": "sum",
                 "tick_count": "sum"}).dropna(subset=["close"]).reset_index()
        b = add_classical(b).tail(bars).reset_index(drop=True)
        zs = ZoneSet(cfg.zone_width_atr, cfg.pivot_n, 1e-5)
        zs.seed_pivots(b)
        for _, r in b.iterrows():
            if r["atr"] > 0:
                zs.on_bar_close(int(r["ts_close_ms"]), float(r["atr"]))
        zones = [{"lo": z.lo, "hi": z.hi, "kind": z.kind, "source": z.source,
                  "strength": z.strength} for z in zs.active()]
        kf = np.exp(kalman_trend(np.log(b["close"]), cfg.kalman_q, cfg.kalman_r)["kf_level"])
        trades = []
        if cfg.journal_path.exists():
            j = Journal(cfg.journal_path)
            try:
                for p in j._conn.execute(
                        "SELECT * FROM positions WHERE symbol_key=?", (sym,)).fetchall():
                    trades.append({k: p[k] for k in p.keys() if k != "signal_json"})
            finally:
                j.close()
        return build_chart_payload(b, sym, minutes, zones, trades, kf)

    return app


app = create_app() if os.getenv("DASHBOARD_EAGER") else None


def main() -> None:
    import uvicorn
    uvicorn.run(create_app(), host="127.0.0.1", port=int(os.getenv("DASHBOARD_PORT", "8082")))


if __name__ == "__main__":
    main()
