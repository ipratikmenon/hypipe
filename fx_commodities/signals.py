"""Signal schema + emission (REQUIREMENTS.md §9.4)."""

from __future__ import annotations

import logging
from dataclasses import asdict

import requests

logger = logging.getLogger(__name__)
DIGEST_KEYS = ("p_hat", "p_star", "edge", "kelly_f", "conformal_q", "p_crisis",
               "vol_surprise", "ofi_z_or_pdelta", "adx", "vr_10", "spread_pct")


def build_signal(decision, symbol_key: str, broker_symbol: str, tier: str,
                 ts_ms: int, price: float | None = None) -> dict:
    """Auditable signal row: every live trade is explainable from this alone."""
    d = decision.digest
    return {"ts_ms": ts_ms, "symbol_key": symbol_key, "broker_symbol": broker_symbol,
            "action": decision.action, "confidence": decision.p_hat, "lots": decision.lots,
            "price": price, "sl": decision.sl, "tp": decision.tp, "tier": tier,
            "reason": decision.reason,
            "features_digest": {k: d.get(k) for k in DIGEST_KEYS}
                               | {"source": d.get("source")}}


def emit_signal(signal: dict, webhook_url: str = "") -> bool:
    """POST non-HOLD signals to SIGNAL_WEBHOOK_URL. Never raises."""
    if not webhook_url or signal["action"] == "HOLD":
        return False
    try:
        requests.post(webhook_url, json=signal, timeout=5).raise_for_status()
        return True
    except Exception as exc:                     # noqa: BLE001
        logger.warning("signal webhook failed: %s", exc)
        return False
