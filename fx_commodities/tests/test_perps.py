"""Perps adapter tests: pure parsers, gap refill, stats plumbing. No network."""

import math
from datetime import date

import pytest

from fx_commodities.broker import perps_adapter as pa
from fx_commodities.broker.base import SIDE_BUY, SIDE_SELL
from fx_commodities.data.recorder import Recorder
from fx_commodities.data.store import Store


def agg(i, p=100.0, q=1.0, m=False, T=1_700_000_000_000):
    return {"a": i, "p": str(p), "q": str(q), "T": T + i, "m": m}


def test_aggressor_side_from_is_buyer_maker():
    assert pa.parse_agg_trade("BTCUSDT-PERP", agg(1, m=True)).side == SIDE_SELL
    assert pa.parse_agg_trade("BTCUSDT-PERP", agg(1, m=False)).side == SIDE_BUY


def test_default_symbol_map_strips_suffix():
    assert pa.default_symbol_map(["BTCUSDT-PERP", "XAUUSDT-PERP"]) == {
        "BTCUSDT-PERP": "BTCUSDT", "XAUUSDT-PERP": "XAUUSDT"}


def test_mark_price_and_force_order_and_oi():
    m = pa.parse_mark_price("K", {"E": 5, "p": "10.5", "i": "10.4", "r": "0.0001", "T": 99})
    assert m["kind"] == "mark" and m["mark"] == 10.5 and m["funding"] == 0.0001 and m["next_funding_ms"] == 99
    liq = pa.parse_force_order("K", {"E": 7, "o": {"S": "SELL", "q": "2", "p": "9", "ap": "9.1", "z": "1.5", "T": 8}})
    assert liq["liq_side"] == -1 and liq["liq_qty"] == 1.5 and liq["liq_price"] == 9.1 and liq["ts_ms"] == 8
    assert pa.parse_force_order("K", {"E": 7, "o": {"S": "BUY", "q": "2", "p": "9"}})["liq_side"] == 1
    oi = pa.parse_open_interest("K", {"time": 3, "openInterest": "12.5"})
    assert oi["oi"] == 12.5 and oi["kind"] == "oi"


def test_depth_uses_futures_keys():
    lv = pa.parse_depth({"b": [["1", "2"]], "a": [["3", "4"], ["5", "6"]]})
    assert [l.side for l in lv] == [1, -1, -1]


def test_fill_gap_complete_and_incomplete():
    rows = [agg(i) for i in range(10, 20)]
    ticks, ok = pa.fill_gap(lambda f: [r for r in rows if r["a"] >= f], "K", 12, 17)
    assert ok and [t.ts_ms - 1_700_000_000_000 for t in ticks] == [12, 13, 14, 15, 16]
    ticks, ok = pa.fill_gap(lambda f: [], "K", 12, 17)          # REST returns nothing
    assert not ok and ticks == []


def _adapter():
    a = pa.BinancePerpsAdapter({"K": "KUSDT"})
    return a


def test_adapter_refills_gap_dedups_and_keeps_order(monkeypatch):
    a = _adapter()
    monkeypatch.setattr(a, "_fetch_agg", lambda sym: (lambda f: [agg(i) for i in range(f, f + 5)]))
    for i in (1, 2, 3):
        a._on_agg_trade("K", agg(i))
    a._on_agg_trade("K", agg(3))                 # duplicate -> dropped
    a._on_agg_trade("K", agg(7))                 # ids 4,5,6 missed -> refilled first
    ids = [a._tick_q.get_nowait().ts_ms - 1_700_000_000_000 for _ in range(a._tick_q.qsize())]
    assert ids == [1, 2, 3, 4, 5, 6, 7]
    assert a.gaps_filled == 1 and a.gaps_lost == 0 and a.trades_backfilled == 3


def test_adapter_counts_unfillable_gap(monkeypatch):
    a = _adapter()
    monkeypatch.setattr(a, "_fetch_agg", lambda sym: (lambda f: []))
    a._on_agg_trade("K", agg(1))
    a._on_agg_trade("K", agg(50))
    assert a.gaps_lost == 1


def test_dispatch_routes_streams():
    a = _adapter()
    a._dispatch({"stream": "kusdt@bookTicker", "data": {"b": "9", "a": "10", "T": 5}})
    a._dispatch({"stream": "kusdt@aggTrade", "data": agg(1, p=10, m=True)})
    a._dispatch({"stream": "kusdt@markPrice@1s", "data": {"E": 5, "p": "1", "i": "1", "r": "0", "T": 6}})
    t_quote, t_trade = a._tick_q.get_nowait(), a._tick_q.get_nowait()
    assert t_quote.side == 0 and t_trade.bid == 9 and t_trade.ask == 10    # carries prevailing quote
    assert a._stat_q.get_nowait()["kind"] == "mark"


def test_recorder_writes_perp_stats_roundtrip(tmp_path):
    rec = Recorder(adapter=None, tick_symbols=[], dom_symbols=[], data_root=tmp_path,
                   stats_symbols=["K"])
    ts = 1_700_000_000_000
    rec.on_stat({"ts_ms": ts, "symbol_key": "K", "kind": "mark", "mark": 5.0, "funding": 0.0001})
    rec.on_stat({"ts_ms": ts + 1, "symbol_key": "K", "kind": "liq", "liq_side": -1, "liq_qty": 2.0, "liq_price": 4.0})
    rec.sink.flush()
    df = Store(tmp_path).read_perp_stats("K", date(2023, 11, 14), date(2023, 11, 15))
    assert list(df["kind"]) == ["mark", "liq"] and df["liq_side"].tolist() == [0, -1]
    assert math.isnan(df["oi"].iloc[0]) and df["funding"].iloc[0] == 0.0001
