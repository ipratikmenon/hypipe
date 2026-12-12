"""Binance USD-M perpetual-futures public-data adapter (no account, no keys).

Why perps rather than spot: the same real aggressor side, plus the
derivatives state that moves price and that FX never exposes — mark/index
price, funding rate, open interest and forced liquidations. XAUUSDT (gold) is
a Binance perp too, so gold gets true orderflow here instead of candle proxies.

Streams per symbol (combined endpoint, fstream.binance.com):
  <sym>@aggTrade        [/market] every aggregated taker trade: a (agg id), p, q, T, m
                        m=true  -> buyer was the resting (maker) side -> SELLER aggressed
  <sym>@bookTicker      best bid/ask (T = exchange time)
  <sym>@depth20@100ms   20-level book snapshot (keys "b"/"a")
  <sym>@markPrice@1s    mark, index, funding rate, next funding time
  <sym>@forceOrder      liquidation orders (S=SELL: a long was liquidated)
REST: /fapi/v1/openInterest (polled), /fapi/v1/aggTrades (gap backfill).

Completeness: aggTrade ids are consecutive per symbol. After any websocket
drop the first id seen is compared with the last; a gap is refilled from REST
(`fromId`) before the live trade is emitted. Gaps too large to refill (or
REST failure) are counted in `gaps_lost` and alerted, never silently ignored.
Backfilled trades carry no historical quote, so their bid=ask=price.

Keys are "<SYMBOL>-PERP" (e.g. BTCUSDT-PERP) so they cannot collide with the
FX/spot keys already in the lake (XAUUSD is Dukascopy spot gold).
"""

from __future__ import annotations

import json
import logging
import os
import queue
import threading
import time
from typing import Any, Callable, Iterator

import requests

from .base import (DOM_ASK, DOM_BID, SIDE_BUY, SIDE_SELL, SIDE_UNKNOWN, BrokerError,
                   DomLevel, Tick)

logger = logging.getLogger(__name__)

REST_BASE = os.getenv("BINANCE_FUT_REST_BASE", "https://fapi.binance.com")
# Binance routes futures streams by class: order-book streams on /public, trade-like
# streams on /market. The legacy combined /stream endpoint silently delivers only the
# first class, which would record quotes and no trades — so the two are separate sockets.
WS_ROOT = os.getenv("BINANCE_FUT_WS_ROOT", "wss://fstream.binance.com")
PUBLIC_KINDS = ("bookTicker", "depth")
SUFFIX = "-PERP"
MAX_GAP_PAGES = 50                      # 50 x 1000 trades per gap before giving up


def default_symbol_map(universe) -> dict[str, str]:
    return {k: k[: -len(SUFFIX)] if k.endswith(SUFFIX) else k for k in universe}


# ── pure parsers (unit-tested offline) ──────────────────────────────────────

def parse_agg_trade(key: str, d: dict[str, Any], bid: float = 0.0, ask: float = 0.0) -> Tick:
    price = float(d["p"])
    side = SIDE_SELL if d["m"] else SIDE_BUY          # m = buyer is maker -> seller aggressed
    return Tick(ts_ms=int(d["T"]), symbol_key=key, bid=bid or price, ask=ask or price,
                last=price, volume=float(d["q"]), side=side)


def parse_book_ticker(key: str, d: dict[str, Any], fallback_ts_ms: int) -> Tick:
    ts = int(d.get("T") or d.get("E") or fallback_ts_ms)
    return Tick(ts_ms=ts, symbol_key=key, bid=float(d["b"]), ask=float(d["a"]),
                last=None, volume=None, side=SIDE_UNKNOWN)


def parse_depth(d: dict[str, Any]) -> list[DomLevel]:
    bids, asks = d.get("b", d.get("bids", [])), d.get("a", d.get("asks", []))
    return ([DomLevel(DOM_BID, float(p), float(q)) for p, q in bids]
            + [DomLevel(DOM_ASK, float(p), float(q)) for p, q in asks])


def parse_mark_price(key: str, d: dict[str, Any]) -> dict:
    return {"ts_ms": int(d["E"]), "symbol_key": key, "kind": "mark",
            "mark": float(d["p"]), "index_px": float(d["i"]),
            "funding": float(d["r"]) if d.get("r") not in (None, "") else float("nan"),
            "next_funding_ms": int(d.get("T") or 0)}


def parse_force_order(key: str, d: dict[str, Any]) -> dict:
    o = d["o"]
    return {"ts_ms": int(o.get("T") or d["E"]), "symbol_key": key, "kind": "liq",
            "liq_side": -1 if o["S"] == "SELL" else 1,       # SELL order = a long was liquidated
            "liq_qty": float(o.get("z") or o["q"]),
            "liq_price": float(o.get("ap") or o["p"])}


def parse_open_interest(key: str, d: dict[str, Any]) -> dict:
    return {"ts_ms": int(d["time"]), "symbol_key": key, "kind": "oi",
            "oi": float(d["openInterest"])}


# ── gap filling ─────────────────────────────────────────────────────────────

def fill_gap(fetch: Callable[[int], list[dict]], key: str, from_id: int, upto_id: int
             ) -> tuple[list[Tick], bool]:
    """Fetch aggTrades with ids in [from_id, upto_id). `fetch(from_id)` returns up to
    1000 raw rows starting at that id. Returns (ticks, complete)."""
    out: list[Tick] = []
    nxt = from_id
    for _ in range(MAX_GAP_PAGES):
        rows = fetch(nxt)
        if not rows:
            return out, nxt >= upto_id
        for r in rows:
            if r["a"] >= upto_id:
                return out, True
            if r["a"] >= nxt:
                out.append(parse_agg_trade(key, r))
                nxt = r["a"] + 1
        if nxt >= upto_id:
            return out, True
    return out, False


class _WsWorker(threading.Thread):
    def __init__(self, route: str, streams: list[str], on_message):
        super().__init__(name=f"binance-fut-ws-{route}", daemon=True)
        self.url = f"{WS_ROOT}/{route}/stream?streams={'/'.join(streams)}"
        self.on_message = on_message
        self.stop_event = threading.Event()
        self.connected = threading.Event()

    def run(self) -> None:
        import asyncio
        import websockets

        async def _consume() -> None:
            backoff = 1.0
            while not self.stop_event.is_set():
                try:
                    async with websockets.connect(self.url, ping_interval=20, max_size=2**22) as ws:
                        self.connected.set()
                        backoff = 1.0
                        async for raw in ws:
                            if self.stop_event.is_set():
                                return
                            self.on_message(json.loads(raw))
                except Exception as exc:
                    self.connected.clear()
                    logger.warning("binance futures ws dropped (%s); retry in %.0fs", exc, backoff)
                    await asyncio.sleep(backoff)
                    backoff = min(backoff * 2, 60.0)

        asyncio.run(_consume())

    def stop(self) -> None:
        self.stop_event.set()


class BinancePerpsAdapter:
    """Data-only adapter. Execution is intentionally absent."""

    def __init__(self, symbol_map: dict[str, str], queue_max: int = 200_000,
                 oi_poll_s: float = 30.0, with_depth: bool = True):
        self._map = dict(symbol_map)
        self._rev = {v.lower(): k for k, v in symbol_map.items()}
        self._tick_q: queue.Queue = queue.Queue(maxsize=queue_max)
        self._dom_q: queue.Queue = queue.Queue(maxsize=queue_max)
        self._stat_q: queue.Queue = queue.Queue(maxsize=queue_max)
        self._best: dict[str, tuple[float, float]] = {}
        self._last_id: dict[str, int] = {}
        self._workers: list[_WsWorker] = []
        self._stop = threading.Event()
        self._oi_poll_s = oi_poll_s
        self._with_depth = with_depth
        self.gaps_filled = 0
        self.gaps_lost = 0
        self.trades_backfilled = 0

    # lifecycle
    def connect(self) -> None:
        pub, mkt = [], []
        for sym in self._map.values():
            s = sym.lower()
            mkt += [f"{s}@aggTrade", f"{s}@markPrice@1s", f"{s}@forceOrder"]
            pub.append(f"{s}@bookTicker")
            if self._with_depth:
                pub.append(f"{s}@depth20@100ms")
        self._workers = [_WsWorker("public", pub, self._dispatch), _WsWorker("market", mkt, self._dispatch)]
        for w in self._workers:
            w.start()
        for w in self._workers:
            if not w.connected.wait(timeout=20):
                raise BrokerError(f"binance futures websocket ({w.name}) did not connect within 20s")
        threading.Thread(target=self._oi_loop, name="oi-poll", daemon=True).start()
        logger.info("binance perps connected: %s", list(self._map.values()))

    def shutdown(self) -> None:
        self._stop.set()
        for w in self._workers:
            w.stop()

    def is_connected(self) -> bool:
        return bool(self._workers) and all(w.connected.is_set() for w in self._workers)

    # REST
    def _fetch_agg(self, sym: str):
        def fetch(from_id: int) -> list[dict]:
            r = requests.get(f"{REST_BASE}/fapi/v1/aggTrades",
                             params={"symbol": sym, "fromId": from_id, "limit": 1000}, timeout=10)
            r.raise_for_status()
            return r.json()
        return fetch

    def _oi_loop(self) -> None:
        while not self._stop.is_set():
            for key, sym in self._map.items():
                try:
                    r = requests.get(f"{REST_BASE}/fapi/v1/openInterest", params={"symbol": sym}, timeout=10)
                    r.raise_for_status()
                    self._put(self._stat_q, parse_open_interest(key, r.json()))
                except Exception as exc:
                    logger.warning("open interest poll %s failed: %s", sym, exc)
            self._stop.wait(self._oi_poll_s)

    # dispatch
    def _put(self, q: queue.Queue, item) -> None:
        try:
            q.put_nowait(item)
        except queue.Full:
            logger.warning("drop: queue full (consumer too slow)")

    def _on_agg_trade(self, key: str, d: dict) -> None:
        a = int(d["a"])
        last = self._last_id.get(key)
        if last is not None:
            if a <= last:
                return                                    # duplicate / replay
            if a > last + 1:
                ticks, complete = fill_gap(self._fetch_agg(self._map[key]),
                                           key, last + 1, a)
                for t in ticks:
                    self._put(self._tick_q, t)
                self.trades_backfilled += len(ticks)
                if complete:
                    self.gaps_filled += 1
                    logger.info("%s: refilled %d missed trades (ids %d..%d)", key, len(ticks), last + 1, a - 1)
                else:
                    self.gaps_lost += 1
                    logger.error("%s: aggTrade gap NOT fully refilled (ids %d..%d)", key, last + 1, a - 1)
        self._last_id[key] = a
        bid, ask = self._best.get(key, (0.0, 0.0))
        self._put(self._tick_q, parse_agg_trade(key, d, bid, ask))

    def _dispatch(self, msg: dict) -> None:
        stream, d = msg.get("stream", ""), msg.get("data", {})
        sym, _, kind = stream.partition("@")
        key = self._rev.get(sym)
        if key is None:
            return
        try:
            if kind == "aggTrade":
                self._on_agg_trade(key, d)
            elif kind == "bookTicker":
                self._best[key] = (float(d["b"]), float(d["a"]))
                self._put(self._tick_q, parse_book_ticker(key, d, int(time.time() * 1000)))
            elif kind.startswith("depth"):
                self._put(self._dom_q, (key, parse_depth(d)))
            elif kind.startswith("markPrice"):
                self._put(self._stat_q, parse_mark_price(key, d))
            elif kind == "forceOrder":
                self._put(self._stat_q, parse_force_order(key, d))
        except Exception:
            logger.exception("dispatch failed for %s", stream)

    # streams
    def _drain(self, q: queue.Queue, pred) -> Iterator:
        while True:
            item = q.get()
            if pred(item):
                yield item

    def stream_ticks(self, keys: list[str]) -> Iterator[Tick]:
        w = set(keys)
        return self._drain(self._tick_q, lambda t: t.symbol_key in w)

    def stream_dom(self, keys: list[str]):
        w = set(keys)
        return self._drain(self._dom_q, lambda x: x[0] in w)

    def stream_stats(self, keys: list[str]) -> Iterator[dict]:
        w = set(keys)
        return self._drain(self._stat_q, lambda r: r["symbol_key"] in w)
