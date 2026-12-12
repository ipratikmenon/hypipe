import time
from dataclasses import replace
from types import SimpleNamespace

import pytest

from common.journal import Journal
from fx_commodities.backtest.common import FX_ECON  # noqa: F401
from fx_commodities.broker.base import Deal, OrderResult, Position, SymbolSpec
from fx_commodities.config import load_settings
from fx_commodities.execution.executor import (RET_AUTOTRADING_OFF, RET_INVALID_STOPS,
                                               RET_REQUOTE, Executor, usd_exposure)
from fx_commodities.model.ensemble import Decision
from fx_commodities.signals import build_signal, emit_signal

SPEC = SymbolSpec("EURUSD.x", 5, 1e-5, 1e-5, 1.0, 100000, 0.01, 10, 0.01, 20, 10, 0, 0, 2,
                  ("IOC",), 0)


class FakeBroker:
    def __init__(self):
        self.pos, self.deal_list, self.script, self.sent, self.closed, self.modified = [], [], [], [], [], []
        self._t = 100

    def symbol_spec(self, k): return SPEC
    def positions(self, magic=None): return list(self.pos)
    def deals(self, a, b, magic=None): return list(self.deal_list)
    def close_position(self, ticket, lots=None):
        self.closed.append(ticket)
        self.pos = [p for p in self.pos if p.ticket != ticket]
        return OrderResult(True, 10009, ticket, None, None, None, "")
    def modify_sltp(self, ticket, sl, tp): self.modified.append((ticket, sl, tp)); return OrderResult(True, 10009, ticket, None, None, None, "")

    def market_order(self, key, side, lots, sl, tp, comment):
        self.sent.append(dict(key=key, side=side, lots=lots, sl=sl, tp=tp, comment=comment))
        if self.script:
            code = self.script.pop(0)
            if code != 10009:
                return OrderResult(False, code, None, None, None, None, "x")
        self._t += 1
        price = 1.1002                                  # actual fill differs from signal price
        self.pos.append(Position(self._t, key, "EURUSD.x", "LONG" if side == "BUY" else "SHORT",
                                 lots, price, sl, tp, 0.0, 0.0, 520025, comment))
        self.deal_list.append(Deal(self._t * 10, self._t, key, side, lots, price, -0.35, 0, 0.0,
                                   int(time.time() * 1000), 520025, comment))
        return OrderResult(True, 10009, self._t, self._t * 10, 1.1000, lots, "ok")


def _dec(action="BUY", lots=0.05):
    return Decision(action, 1 if action == "BUY" else -1, 0.8, 0.7, 0.1, 0.1, lots, 1.0950, 1.1040, "trade", {})


@pytest.fixture
def ex(tmp_path):
    cfg = replace(load_settings(), capital_total=1000.0, alloc_fx_commodities=1.0)
    b = FakeBroker()
    return Executor(b, Journal(tmp_path / "j.db"), cfg), b


def test_entry_journals_first_protects_and_uses_deal_fill(ex):
    e, b = ex
    r = e.submit("EURUSD", _dec())
    assert r["ok"] and r["fill_price"] == 1.1002          # deal price, not request price
    assert b.sent[0]["sl"] == 1.0950 and b.sent[0]["tp"] == 1.1040   # SL/TP in same request
    assert b.sent[0]["comment"] == r["correlation_id"]
    o = e.journal.get_order(r["correlation_id"])
    assert o["status"] == "FILLED" and o["commission"] == -0.35 and o["fill_price"] == 1.1002
    assert e.journal.get_open_positions()[0]["entry_price"] == 1.1002


def test_blocks(ex):
    e, b = ex
    assert e.submit("EURUSD", _dec("HOLD", 0))["reason"] == "hold"
    assert e.submit("EURUSD", _dec())["ok"]
    assert e.submit("EURUSD", _dec())["reason"] == "position_exists"
    assert e.submit("GBPUSD", _dec())["reason"] == "usd_correlation_cap"      # 2nd short-USD > cap 1
    assert e.submit("USDJPY", _dec("SELL"))["reason"] == "usd_correlation_cap"  # USDJPY short = long-USD? sell JPY pair = short USD
    e.journal.set_halt(e._today(), "x")
    assert e.submit("XAUUSD", _dec())["reason"] == "halted"


def test_requote_retries_once_and_invalid_stops_widens(ex):
    e, b = ex
    b.script = [RET_REQUOTE, 10009]
    assert e.submit("EURUSD", _dec())["ok"] and len(b.sent) == 2
    e2, b2 = ex[0], FakeBroker()
    e2.adapter, b2.script = b2, [RET_INVALID_STOPS, 10009]
    e2.cfg = replace(e2.cfg, max_open_positions=5, max_correlated_positions=5)
    assert e2.submit("GBPUSD", _dec())["ok"]
    assert b2.sent[1]["sl"] < b2.sent[0]["sl"] and b2.sent[1]["tp"] > b2.sent[0]["tp"]


def test_autotrading_disabled_halts_and_rejects(ex):
    e, b = ex
    b.script = [RET_AUTOTRADING_OFF]
    r = e.submit("EURUSD", _dec())
    assert not r["ok"] and e.journal.is_halted(e._today())
    assert e.journal.get_order(r["correlation_id"])["status"] == "REJECTED"


def test_circuit_breaker_blocks_after_failures(ex):
    e, b = ex
    b.market_order = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("terminal down"))
    for _ in range(5):
        e.submit("EURUSD", _dec())
    assert e.submit("EURUSD", _dec())["reason"] == "circuit_open"


def test_reconcile_unknown_broker_position_halts_not_closes(ex):
    e, b = ex
    b.pos.append(Position(999, "EURUSD", "EURUSD.x", "LONG", 0.1, 1.1, 0, 0, 0, 0, 520025, ""))
    rep = e.reconcile()
    assert rep["unknown_at_broker"] == [999] and e.journal.is_halted(e._today())
    assert b.closed == []                                   # never auto-close


def test_reconcile_lost_position_uses_real_exit_from_deals(ex):
    e, b = ex
    t = e.submit("EURUSD", _dec())["ticket"]
    b.pos.clear()                                           # SL hit while we were down
    b.deal_list.append(Deal(5, t, "EURUSD", "SELL", 0.05, 1.0950, -0.35, 0, -26.0,
                            int(time.time() * 1000), 520025, "sl"))
    rep = e.reconcile()
    assert rep["closed_in_journal"] == [t] and not rep["halted"]
    assert e.journal.get_open_positions() == []
    assert e.journal.get_risk_state(e._today())["daily_pnl"] == pytest.approx(-26.35)


def test_poll_reapplies_vanished_sltp(ex):
    e, b = ex
    t = e.submit("EURUSD", _dec())["ticket"]
    b.pos[0] = b.pos[0]._replace(sl=0.0, tp=0.0)
    assert e.poll()["repaired"] == [t] and b.modified == [(t, 1.0950, 1.1040)]


def test_loss_limit_flattens_by_magic_and_halts(ex):
    e, b = ex
    e.submit("EURUSD", _dec())
    b.pos[0] = b.pos[0]._replace(profit=-25.0)              # 2.5% of 1000 > 2% module limit
    r = e.check_loss_limits()
    assert r["breached"] and len(r["flattened"]) == 1 and b.closed == r["flattened"]
    assert b.pos == []
    assert e.journal.is_halted(e._today())


def test_loss_limit_ok_when_small(ex):
    e, b = ex
    e.submit("EURUSD", _dec())
    b.pos[0] = b.pos[0]._replace(profit=-3.0)
    assert not e.check_loss_limits()["breached"]


def test_usd_exposure_signs():
    assert usd_exposure("EURUSD", "LONG") == 1 and usd_exposure("USDJPY", "SHORT") == 1
    assert usd_exposure("WTI", "LONG") == 0.5 and usd_exposure("BTCUSD", "LONG") == 0


def test_signal_schema_and_webhook(monkeypatch):
    d = _dec()
    d.digest = {"p_hat": 0.8, "p_star": 0.7, "edge": 0.1, "source": "L1"}
    s = build_signal(d, "EURUSD", "EURUSD.x", "T0", 1, 1.1)
    assert s["action"] == "BUY" and s["features_digest"]["p_star"] == 0.7 and s["tier"] == "T0"
    assert emit_signal(s, "") is False
    posted = []
    monkeypatch.setattr("fx_commodities.signals.requests.post",
                        lambda u, json, timeout: posted.append(json) or SimpleNamespace(raise_for_status=lambda: None))
    assert emit_signal(s, "http://x") and posted
    assert emit_signal({**s, "action": "HOLD"}, "http://x") is False
