"""Chart overlays computed from OHLCV bars (backs dashboard /api/chart).

Everything here works from candle data alone. Where a DeepCharts-style
feature needs true orderflow (footprint, big trades, speed of tape) the value
is a candle-based PROXY and is labelled as such in the API payload."""

from __future__ import annotations

import numpy as np
import pandas as pd


def _day(df: pd.DataFrame) -> pd.Series:
    return df["ts_utc"].dt.strftime("%Y-%m-%d")


def vwap_bands(df: pd.DataFrame, ks=(1.0, 2.0)) -> pd.DataFrame:
    """Session (UTC day) VWAP with volume-weighted stdev envelopes."""
    tp = (df["high"] + df["low"] + df["close"]) / 3.0
    v = df["tick_volume"].astype(float).clip(lower=1.0)
    g = _day(df)
    cv = v.groupby(g).cumsum()
    cpv = (tp * v).groupby(g).cumsum()
    vwap = cpv / cv
    var = ((tp ** 2) * v).groupby(g).cumsum() / cv - vwap ** 2
    sd = np.sqrt(var.clip(lower=0))
    out = pd.DataFrame({"vwap": vwap})
    for k in ks:
        out[f"up{int(k)}"], out[f"dn{int(k)}"] = vwap + k * sd, vwap - k * sd
    return out


def session_levels(df: pd.DataFrame) -> pd.DataFrame:
    """Previous-day high/low/close and today's open, per bar (causal)."""
    g = _day(df)
    daily = df.groupby(g).agg(h=("high", "max"), l=("low", "min"), c=("close", "last"),
                              o=("open", "first"))
    prev = daily[["h", "l", "c"]].shift(1)
    out = pd.DataFrame({"pdh": g.map(prev["h"]), "pdl": g.map(prev["l"]),
                        "pdc": g.map(prev["c"]), "day_open": g.map(daily["o"])})
    out.index = df.index
    return out


def cvd_proxy(df: pd.DataFrame) -> pd.DataFrame:
    """PROXY delta from candle geometry (close-location value x volume):
    no tick aggressor data exists in OHLCV. Cumulative per UTC day."""
    rng = (df["high"] - df["low"]).replace(0, np.nan)
    clv = ((df["close"] - df["low"]) - (df["high"] - df["close"])) / rng
    delta = (clv.fillna(0.0) * df["tick_volume"].astype(float))
    return pd.DataFrame({"delta": delta, "cvd": delta.groupby(_day(df)).cumsum()})


def volume_profile(df: pd.DataFrame, bins: int = 48, value_area: float = 0.70) -> dict:
    """Volume-at-price: each bar's volume spread uniformly over its range;
    up/down split by candle direction. Returns POC and value area (VAH/VAL)."""
    if df.empty:
        return {"edges": [], "volume": [], "up": [], "down": [], "poc": None, "vah": None, "val": None}
    lo, hi = float(df["low"].min()), float(df["high"].max())
    edges = np.linspace(lo, hi if hi > lo else lo + 1e-9, bins + 1)
    up, down = np.zeros(bins), np.zeros(bins)
    for h, l, o, c, v in zip(df["high"], df["low"], df["open"], df["close"],
                             df["tick_volume"].astype(float)):
        a = max(int(np.searchsorted(edges, l, side="right") - 1), 0)
        b = min(int(np.searchsorted(edges, h, side="left")), bins) or 1
        b = max(b, a + 1)
        share = v / (b - a)
        (up if c >= o else down)[a:b] += share
    vol = up + down
    poc = int(vol.argmax())
    order = np.argsort(vol)[::-1]
    target, acc, inside = value_area * vol.sum(), 0.0, []
    for i in order:
        inside.append(i)
        acc += vol[i]
        if acc >= target:
            break
    mid = (edges[:-1] + edges[1:]) / 2
    return {"edges": edges.tolist(), "volume": vol.tolist(), "up": up.tolist(),
            "down": down.tolist(), "poc": float(mid[poc]),
            "vah": float(mid[max(inside)]), "val": float(mid[min(inside)])}


def _nan_to_none(a) -> list:
    return [None if (x is None or not np.isfinite(x)) else float(x) for x in a]


def build_chart_payload(bars: pd.DataFrame, symbol: str, minutes: int,
                        zones: list[dict] | None = None, trades: list[dict] | None = None,
                        kalman: pd.Series | None = None) -> dict:
    bars = bars.reset_index(drop=True)
    vw, lv, cv = vwap_bands(bars), session_levels(bars), cvd_proxy(bars)
    cols = {c: _nan_to_none(vw[c]) for c in vw} | {c: _nan_to_none(lv[c]) for c in lv} \
        | {c: _nan_to_none(cv[c]) for c in cv}
    if kalman is not None:
        cols["kalman"] = _nan_to_none(kalman)
    return {
        "symbol": symbol, "minutes": minutes,
        "t": (bars["ts_open_ms"] // 1000).astype(int).tolist(),
        "o": bars["open"].tolist(), "h": bars["high"].tolist(),
        "l": bars["low"].tolist(), "c": bars["close"].tolist(),
        "v": bars["tick_volume"].astype(float).tolist(),
        "spread_points": _nan_to_none(bars["spread_mean_points"]),
        "overlays": cols, "profile": volume_profile(bars),
        "zones": zones or [], "trades": trades or [],
        "proxies": ["delta", "cvd"],        # derived from candles, not aggressor data
    }
