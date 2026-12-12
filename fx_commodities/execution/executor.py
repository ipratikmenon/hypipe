"""Order lifecycle against any BrokerAdapter (REQUIREMENTS.md §11.2).

Rules this module enforces:
- the journal row (LOCAL_NEW) exists BEFORE the order is sent; duplicate
  correlation ids are refused;
- SL/TP travel IN the entry request — a position is never unprotected;
- PnL and fill prices come from deal history, never from the request price;
- unknown broker positions halt trading (never auto-closed);
- loss-limit breach flattens module positions (by magic only) and halts.
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone

from common.alerts import alert
from common.journal import DuplicateCorrelationId, Journal
from common.retry import CircuitBreaker, CircuitOpenError

from ..config import Settings
from ..instruments import HALF_WEIGHT, SHORT_USD_ON_LONG, USD_INVERTED

log = logging.getLogger(__name__)

RET_DONE, RET_REQUOTE, RET_INVALID_STOPS, RET_AUTOTRADING_OFF = 10009, 10004, 10016, 10027


def usd_exposure(symbol_key: str, direction: str) -> float:
    """+1 = short-USD, -1 = long-USD; commodities count half (§9.3)."""
    sgn = 1.0 if direction == "LONG" else -1.0
    if symbol_key in SHORT_USD_ON_LONG:
        return sgn
    if symbol_key in USD_INVERTED:
        return -sgn
    if symbol_key in HALF_WEIGHT:
        return 0.5 * sgn
    return 0.0


class Executor:
    def __init__(self, adapter, journal: Journal, cfg: Settings,
                 breaker: CircuitBreaker | None = None, module: str = "fx_commodities"):
        self.adapter, self.journal, self.cfg, self.module = adapter, journal, cfg, module
        self.breaker = breaker or CircuitBreaker("broker")

    # ── helpers ───────────────────────────────────────────────────────────
    @staticmethod
    def _today() -> str:
        return datetime.now(timezone.utc).strftime("%Y-%m-%d")

    def _next_cid(self) -> str:
        day = datetime.now(timezone.utc).strftime("%Y%m%d")
        n = 1
        while self.journal.get_order(f"fxc-{day}-{n}") is not None:
            n += 1
        return f"fxc-{day}-{n}"

    def _entry_block(self, symbol_key: str, direction: str) -> str | None:
        if self.journal.is_halted(self._today()):
            return "halted"
        if self.breaker.is_open:
            return "circuit_open"
        pos = self.adapter.positions(self.cfg.magic)
        if len(pos) >= self.cfg.max_open_positions:
            return "max_open_positions"
        if any(p.symbol_key == symbol_key for p in pos):
            return "position_exists"             # netting-safe: one position per symbol
        new = usd_exposure(symbol_key, direction)
        if new != 0:
            net = sum(usd_exposure(p.symbol_key, p.direction) for p in pos)
            if abs(net + new) > self.cfg.max_correlated_positions and abs(net + new) > abs(net):
                return "usd_correlation_cap"
        return None

    # ── entry ─────────────────────────────────────────────────────────────
    def submit(self, symbol_key: str, decision, signal: dict | None = None) -> dict:
        """Returns {ok, reason, correlation_id?, ticket?, fill_price?}."""
        if decision.action == "HOLD" or decision.lots <= 0:
            return {"ok": False, "reason": "hold"}
        direction = "LONG" if decision.action == "BUY" else "SHORT"
        blocked = self._entry_block(symbol_key, direction)
        if blocked:
            return {"ok": False, "reason": blocked}
        spec = self.adapter.symbol_spec(symbol_key)
        cid = self._next_cid()
        try:
            self.journal.record_order(cid, module=self.module, symbol_key=symbol_key,
                                      broker_symbol=spec.broker_symbol, side=decision.action,
                                      lots=decision.lots, order_type="MARKET",
                                      sl=decision.sl, tp=decision.tp)
        except DuplicateCorrelationId:
            return {"ok": False, "reason": "duplicate_correlation_id"}
        sl, tp = decision.sl, decision.tp
        res = self._send(symbol_key, decision.action, decision.lots, sl, tp, cid)
        if res is not None and res.retcode == RET_REQUOTE:
            res = self._send(symbol_key, decision.action, decision.lots, sl, tp, cid)
        elif res is not None and res.retcode == RET_INVALID_STOPS:
            extra = (spec.stops_level_points + 1) * spec.point
            d = 1.0 if direction == "LONG" else -1.0
            res = self._send(symbol_key, decision.action, decision.lots,
                             sl - d * extra, tp + d * extra, cid)
            sl, tp = sl - d * extra, tp + d * extra
        if res is None or not res.ok:
            code = None if res is None else res.retcode
            if code == RET_AUTOTRADING_OFF:
                alert("CRITICAL", "autotrading disabled in terminal — halting", cid=cid)
                self.journal.set_halt(self._today(), "autotrading_disabled")
            self.journal.update_order(cid, status="REJECTED", terminal=True)
            return {"ok": False, "reason": f"rejected:{code}", "correlation_id": cid}
        fill, comm = self._fill_from_deals(res, cid)
        self.journal.update_order(cid, status="FILLED", ticket=res.ticket, deal_id=res.deal_id,
                                  fill_price=fill, commission=comm, terminal=True)
        self.journal.open_position(ticket=res.ticket, magic=self.cfg.magic,
                                   symbol_key=symbol_key, broker_symbol=spec.broker_symbol,
                                   direction=direction, lots=decision.lots, entry_price=fill,
                                   stop_loss=sl, target=tp, signal=signal)
        self.journal.log_event("INFO", "signal", **(signal or {"symbol_key": symbol_key}))
        return {"ok": True, "correlation_id": cid, "ticket": res.ticket, "fill_price": fill}

    def _send(self, symbol_key, side, lots, sl, tp, cid):
        try:
            self.breaker.before_call()
            r = self.adapter.market_order(symbol_key, side, lots, sl, tp, cid)
            (self.breaker.record_success if r.ok or r.retcode in
             (RET_REQUOTE, RET_INVALID_STOPS) else self.breaker.record_failure)()
            return r
        except CircuitOpenError:
            return None
        except Exception as exc:                 # noqa: BLE001 adapter-level failure
            self.breaker.record_failure()
            alert("WARN", "market_order raised", error=str(exc), cid=cid)
            return None

    def _fill_from_deals(self, res, cid: str) -> tuple[float, float]:
        """Actual fill + commission from deal history; falls back to the result."""
        now = int(datetime.now(timezone.utc).timestamp() * 1000)
        try:
            for d in self.adapter.deals(now - 3_600_000, now + 60_000, self.cfg.magic):
                if d.comment == cid or d.ticket == res.ticket:
                    return d.price, d.commission
        except Exception as exc:                 # noqa: BLE001
            log.warning("deal lookup failed: %s", exc)
        return res.fill_price, 0.0

    # ── sync / reconcile ──────────────────────────────────────────────────
    def _close_journal_position(self, jp: dict, reason: str) -> None:
        now = int(datetime.now(timezone.utc).timestamp() * 1000)
        exit_px, pnl, swap, comm = jp["entry_price"], 0.0, 0.0, 0.0
        try:
            closing = [d for d in self.adapter.deals(now - 7 * 86_400_000, now + 60_000,
                                                     self.cfg.magic)
                       if d.ticket == jp["ticket"] and d.profit != 0.0]
            if closing:
                d = closing[-1]
                exit_px = d.price
                pnl = sum(x.profit for x in closing)
                swap = sum(x.swap for x in closing)
                comm = sum(x.commission for x in closing)
        except Exception as exc:                 # noqa: BLE001
            log.warning("deal lookup failed during close sync: %s", exc)
        net = pnl + swap + comm
        self.journal.close_position(jp["id"], exit_price=exit_px, realized_pnl=net,
                                    exit_reason=reason, swap=swap, commission=comm)
        self.journal.add_daily_pnl(self._today(), net)

    def reconcile(self) -> dict:
        """Startup reconciliation (§11.2.6)."""
        broker = {p.ticket: p for p in self.adapter.positions(self.cfg.magic)}
        journal = {p["ticket"]: p for p in self.journal.get_open_positions()}
        unknown = sorted(set(broker) - set(journal))
        if unknown:
            alert("CRITICAL", "broker positions unknown to journal — halting, NOT closing",
                  tickets=unknown)
            self.journal.set_halt(self._today(), "reconcile_unknown_broker_position")
        lost = sorted(set(journal) - set(broker))
        for t in lost:
            self._close_journal_position(journal[t], "reconcile_lost")
        return {"unknown_at_broker": unknown, "closed_in_journal": lost,
                "halted": bool(unknown)}

    def poll(self) -> dict:
        """Per-bar upkeep: close journal rows whose position is gone, re-apply
        vanished SL/TP."""
        broker = {p.ticket: p for p in self.adapter.positions(self.cfg.magic)}
        closed, repaired = [], []
        for jp in self.journal.get_open_positions():
            bp = broker.get(jp["ticket"])
            if bp is None:
                self._close_journal_position(jp, "closed_by_broker")
                closed.append(jp["ticket"])
            elif (bp.sl == 0 or bp.tp == 0) and jp["stop_loss"] and jp["target"]:
                self.adapter.modify_sltp(bp.ticket, jp["stop_loss"], jp["target"])
                repaired.append(bp.ticket)
                alert("WARN", "SL/TP missing at broker — re-applied", ticket=bp.ticket)
        return {"closed": closed, "repaired": repaired}

    # ── loss limits ───────────────────────────────────────────────────────
    def check_loss_limits(self) -> dict:
        """Realized + floating vs module/per-symbol daily limits (§9.3)."""
        today, cap = self._today(), self.cfg.module_capital
        realized = self.journal.realized_by_symbol(today)
        float_by_sym: dict[str, float] = {}
        for p in self.adapter.positions(self.cfg.magic):
            float_by_sym[p.symbol_key] = float_by_sym.get(p.symbol_key, 0.0) + p.profit
        total = sum(realized.values()) + sum(float_by_sym.values())
        reason = None
        if total <= -cap * self.cfg.max_daily_loss_pct / 100:
            reason = f"module_daily_loss {total:.2f}"
        else:
            for s in set(realized) | set(float_by_sym):
                pnl = realized.get(s, 0.0) + float_by_sym.get(s, 0.0)
                if pnl <= -cap * self.cfg.max_daily_loss_per_symbol_pct / 100:
                    reason = f"symbol_daily_loss {s} {pnl:.2f}"
                    break
        if reason is None:
            return {"breached": False, "total": total}
        alert("CRITICAL", "daily loss limit breached — flattening module and halting",
              reason=reason)
        flattened = []
        for p in self.adapter.positions(self.cfg.magic):     # by magic ONLY
            self.adapter.close_position(p.ticket)
            flattened.append(p.ticket)
        self.journal.set_halt(today, reason)
        return {"breached": True, "reason": reason, "flattened": flattened, "total": total}
