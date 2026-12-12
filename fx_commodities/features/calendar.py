"""High-impact news blackout from an operator-maintained file.

File format (JSON): [{"ts_utc": "2026-07-03T12:30:00Z", "currencies": ["USD"],
"title": "NFP"}, ...]. Missing file => no blackouts (operator's responsibility)."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

FX_CCY = {"EURUSD": {"EUR", "USD"}, "GBPUSD": {"GBP", "USD"}, "USDJPY": {"USD", "JPY"},
          "XAUUSD": {"USD"}, "XAGUSD": {"USD"}, "WTI": {"USD"}, "NATGAS": {"USD"},
          "COPPER": {"USD"}}


def load_events(path: Path) -> list[dict]:
    path = Path(path)
    if not path.exists():
        return []
    out = []
    for e in json.loads(path.read_text()):
        ts = datetime.fromisoformat(e["ts_utc"].replace("Z", "+00:00"))
        out.append({"ts": ts.astimezone(timezone.utc), "ccy": set(e.get("currencies", [])),
                    "title": e.get("title", "")})
    return out


def in_blackout(events: list[dict], symbol: str, now: datetime, minutes: int) -> bool:
    """True if a relevant event is within +/- `minutes` of `now`."""
    if minutes <= 0:
        return False
    ccy = FX_CCY.get(symbol, {"USD"})
    w = timedelta(minutes=minutes)
    return any(e["ccy"] & ccy and abs(e["ts"] - now) <= w for e in events)
