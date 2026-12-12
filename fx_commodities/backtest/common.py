"""Shared helpers for walk-forward and baseline runners."""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd

from ..broker.base import SymbolSpec
from ..features.bars import bars_from_ohlcv
from ..features.indicators import add_classical
from .costs import CostModel

CRYPTO_POINT = 0.01


def crypto_costs(mean_price: float, fee_bps: float = 5.0) -> CostModel:
    """1 lot = 1 coin; taker fee in bps of notional per side."""
    return CostModel(point=CRYPTO_POINT, tick_value_per_lot=CRYPTO_POINT,
                     commission_per_lot_side=mean_price * fee_bps / 1e4,
                     slippage_points=2.0)


# account-ccy value of one point per 1.0 lot (USD account; USDJPY approximate at ~150)
FX_ECON = {"EURUSD": (1e-5, 1.0), "GBPUSD": (1e-5, 1.0), "USDJPY": (1e-3, 0.67),
           "XAUUSD": (1e-2, 1.0), "XAGUSD": (1e-3, 5.0)}
CRYPTO = frozenset({"BTCUSD", "ETHUSD", "XAUUSDT"})


def costs_for(symbol: str, mean_price: float, fee_bps: float = 5.0,
              commission_per_lot_side: float = 3.5) -> CostModel:
    """Crypto: bps fee on notional. FX/metals: MT5-style per-lot commission."""
    if symbol in CRYPTO:
        return crypto_costs(mean_price, fee_bps)
    if symbol not in FX_ECON:
        raise SystemExit(f"no cost model for {symbol}; add it to FX_ECON")
    point, tv = FX_ECON[symbol]
    return CostModel(point=point, tick_value_per_lot=tv,
                     commission_per_lot_side=commission_per_lot_side, slippage_points=2.0)


def spec_for(costs: CostModel, symbol: str = "SYM") -> SymbolSpec:
    crypto = symbol in CRYPTO or symbol.startswith("SYN")
    vmin, vstep = (0.001, 0.001) if crypto else (0.01, 0.01)
    return SymbolSpec(symbol, 2, costs.point, costs.point, costs.tick_value_per_lot,
                      1.0, vmin, 100.0, vstep, 0, 0, 0.0, 0.0, 4, ("IOC",), 0)


def load_bars(store, symbol: str, minutes: int = 5, days: int = 400,
              start: date | None = None, end: date | None = None) -> pd.DataFrame:
    """Stored M1 candles -> `minutes` bars with classical features. `start`/`end`
    (inclusive UTC dates) select a fixed range; otherwise the last `days`."""
    d1 = end or date.today()
    d0 = start or (d1 - timedelta(days=days))
    ohlcv = store.read_ohlcv(symbol, d0, d1)
    if ohlcv.empty:
        raise SystemExit(f"no ohlcv data for {symbol} — run backfill_public first")
    b = bars_from_ohlcv(ohlcv.drop_duplicates("ts"))
    b = b.set_index("ts_utc").resample(f"{minutes}min").agg(
        {"open": "first", "high": "max", "low": "min", "close": "last",
         "tick_volume": "sum", "spread_mean_points": "mean",
         "ts_open_ms": "first", "ts_close_ms": "last",
         "up_ticks": "sum", "down_ticks": "sum", "tick_count": "sum"}
    ).dropna(subset=["close"]).reset_index()
    return add_classical(b)


def synthetic_bars(n: int, seed: int = 0, minutes: int = 5, drift_sd: float = 0.5,
                   persistence: float = 0.97, sigma: float = 0.2) -> pd.DataFrame:
    """Trending + noise: a persistent drift state (AR(1)) under Gaussian noise —
    momentum is genuinely predictable here, so a working pipeline can find it."""
    rng = np.random.default_rng(seed)
    mu = np.zeros(n)
    for t in range(1, n):
        mu[t] = persistence * mu[t - 1] + rng.normal(0, drift_sd * sigma * np.sqrt(1 - persistence ** 2))
    ret = mu + rng.normal(0, sigma, n)
    close = 100.0 + np.cumsum(ret)
    open_ = np.concatenate([[100.0], close[:-1]])
    wick = np.abs(rng.normal(0, sigma * 0.5, n))
    ts = 1_751_961_600_000 + np.arange(n) * minutes * 60_000
    df = pd.DataFrame({
        "ts_open_ms": ts, "ts_close_ms": ts + minutes * 60_000,
        "open": open_, "high": np.maximum(open_, close) + wick,
        "low": np.minimum(open_, close) - wick, "close": close,
        "tick_volume": rng.integers(50, 200, n), "tick_count": 100,
        "spread_mean_points": 2.0, "up_ticks": 0, "down_ticks": 0,
    })
    df["ts_utc"] = pd.to_datetime(ts, unit="ms", utc=True)
    return add_classical(df)


def synthetic_costs() -> CostModel:
    return CostModel(point=0.01, tick_value_per_lot=1.0,
                     commission_per_lot_side=0.5, slippage_points=1.0)
