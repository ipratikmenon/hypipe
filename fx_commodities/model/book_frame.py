"""1-minute feature frame and barrier labels for the high-win-rate plan (PLAN_HIGH_WINRATE.md).

Every feature at minute t uses only information available at the CLOSE of minute t:
  - futures 1m klines (price, volume, taker-buy volume -> aggressor delta)
  - bookDepth snapshots: the last snapshot at or before the minute close (backward as-of join)
  - metrics (5 min): the last row at or before the minute close
  - supply/demand zones from 15m bars, known at each 15m close, carried forward until the next one

Feature groups (prefix -> group used for explanations):
  ob_  order book      fl_  aggressor flow      sd_  supply/demand      bm_  big moves / regime
  fd_  funding / perp-vs-index premium (G-012)    xa_  cross-asset lead-lag vs ETH/SOL/BNB (G-012)
"""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd

from ..data.backfill_binance_um import read_cache
from ..features.supply_demand import DEMAND, SUPPLY, SDParams, SDTracker, sd_bias
from ..features.indicators import add_classical

EPS = 1e-12
GROUPS = {"ob_": "order book", "fl_": "flow", "sd_": "supply/demand", "bm_": "big move",
          "fd_": "funding/basis", "xa_": "cross-asset"}


def _z(s: pd.Series, n: int, minp: int | None = None) -> pd.Series:
    minp = minp or n // 4
    return (s - s.rolling(n, min_periods=minp).mean()) / (s.rolling(n, min_periods=minp).std() + EPS)


def _asof(left: pd.DataFrame, right: pd.DataFrame, on_left: str = "ts_close_ms") -> pd.DataFrame:
    """Backward as-of join: each left row gets the last right row with ts_ms <= left[on_left]."""
    r = right.sort_values("ts_ms").rename(columns={"ts_ms": "_rts"})
    out = pd.merge_asof(left.sort_values(on_left), r, left_on=on_left, right_on="_rts",
                        direction="backward")
    return out.drop(columns="_rts")


def book_features(f: pd.DataFrame) -> None:
    for p in ("0.2", "1", "2", "5"):
        b, a = f.get(f"bid_{p}"), f.get(f"ask_{p}")
        if b is not None and a is not None:
            f[f"ob_imb_{p}"] = (b - a) / (b + a + EPS)
    if {"bid_1", "bid_5", "ask_1", "ask_5"} <= set(f.columns):
        f["ob_slope_diff"] = np.log((f["bid_1"] + EPS) / (f["bid_5"] + EPS)) - \
            np.log((f["ask_1"] + EPS) / (f["ask_5"] + EPS))
        near = np.log(f["bid_1"] + f["ask_1"] + EPS)
        for n in (5, 15):
            f[f"ob_liq_chg_{n}"] = near - near.shift(n)
            f[f"ob_imb1_chg_{n}"] = f["ob_imb_1"] - f["ob_imb_1"].shift(n)
        f["ob_imb1_persist_15"] = np.sign(f["ob_imb_1"]).rolling(15, min_periods=5).mean()
        f["ob_imb1_z"] = _z(f["ob_imb_1"], 1440)
    f["ob_age_s"] = (f["ts_close_ms"] - f["_book_ts"]) / 1000.0 if "_book_ts" in f else np.nan


def flow_features(f: pd.DataFrame) -> None:
    delta = 2 * f["taker_buy_vol"] - f["volume"]          # buy-aggressor minus sell-aggressor volume
    dstd = delta.rolling(1440, min_periods=240).std()
    f["fl_delta_z"] = delta / (dstd + EPS)
    f["fl_delta_ratio"] = delta / (f["volume"] + EPS)
    cvd = delta.cumsum()
    lr = np.log(f["close"]).diff()
    for n in (5, 15, 60):
        f[f"fl_cvd_{n}"] = (cvd - cvd.shift(n)) / (dstd * np.sqrt(n) + EPS)
        rn = np.log(f["close"] / f["close"].shift(n))
        f[f"fl_cvd_div_{n}"] = f[f"fl_cvd_{n}"] - rn / (rn.rolling(1440, min_periods=240).std() + EPS)
    f["fl_absorb"] = f["fl_delta_z"].abs() - (lr.abs() / (lr.rolling(1440, min_periods=240).std() + EPS))
    if "taker_ls_vol" in f:
        f["fl_taker_ls"] = np.log(f["taker_ls_vol"] + EPS)
        f["fl_top_ls"] = np.log(f["top_ls_positions"] + EPS)
        f["fl_ls_accounts"] = np.log(f["ls_accounts"] + EPS)
        oi = np.log(f["oi"] + EPS)
        f["fl_oi_chg_15"], f["fl_oi_chg_60"] = oi - oi.shift(15), oi - oi.shift(60)


def bigmove_features(f: pd.DataFrame) -> None:
    lr = np.log(f["close"]).diff()
    sd1 = lr.rolling(1440, min_periods=240).std()
    for n in (5, 15, 60):
        rn = np.log(f["close"] / f["close"].shift(n))
        f[f"bm_ret_{n}"] = rn / (sd1 * np.sqrt(n) + EPS)
    rng5 = f["high"].rolling(5).max() - f["low"].rolling(5).min()
    f["bm_range5_z"] = _z(np.log(rng5 + EPS), 1440)
    f["bm_vol_z"] = _z(np.log1p(f["volume"]), 1440)
    f["bm_rv_ratio"] = lr.rolling(15).std() / (lr.rolling(240).std() + EPS)
    imp = (f["bm_ret_5"].abs() > 2.5).to_numpy()
    last, since = -10**9, np.empty(len(f))
    for i, x in enumerate(imp):
        if x:
            last = i
        since[i] = i - last
    f["bm_min_since_impulse"] = np.minimum(since, 1440)
    hour = pd.to_datetime(f["ts_ms"], unit="ms", utc=True).dt.hour
    f["bm_hour_sin"], f["bm_hour_cos"] = np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24)


def funding_features(f: pd.DataFrame) -> None:
    if "premium" in f:
        f["fd_premium_bps"] = f["premium"] * 1e4
        f["fd_premium_z"] = _z(f["premium"], 1440)
        for n in (15, 60):
            f[f"fd_premium_chg_{n}"] = (f["premium"] - f["premium"].shift(n)) * 1e4
    if "funding" in f:
        f["fd_funding_bps"] = f["funding"] * 1e4
        f["fd_funding_z"] = _z(f["funding"], 1440 * 7, minp=1440)


def cross_asset_features(f: pd.DataFrame, peers: dict[str, pd.DataFrame]) -> None:
    """Peer 1m klines joined on the minute open (same information time as the target's own bar)."""
    lr = np.log(f["close"]).diff()
    sd = lr.rolling(1440, min_periods=240).std()
    for name, k in peers.items():
        if k.empty:
            continue
        pk = k.set_index("ts_ms").reindex(f["ts_ms"])
        pc = pk["close"].to_numpy(dtype=float)
        pl = pd.Series(np.log(pc)).diff()
        psd = pl.rolling(1440, min_periods=240).std()
        pdelta = pd.Series(2 * pk["taker_buy_vol"].to_numpy(dtype=float) - pk["volume"].to_numpy(dtype=float))
        pstd = pdelta.rolling(1440, min_periods=240).std()
        for n in (5, 15, 60):
            own = np.log(f["close"] / f["close"].shift(n)) / (sd * np.sqrt(n) + EPS)
            peer = pd.Series(np.log(pc) - pd.Series(np.log(pc)).shift(n)) / (psd * np.sqrt(n) + EPS)
            f[f"xa_{name}_ret_{n}"] = peer.to_numpy()
            f[f"xa_{name}_rel_{n}"] = (peer - own).to_numpy()
        f[f"xa_{name}_delta_z"] = (pdelta / (pstd + EPS)).to_numpy()


def sd_features_15m(m1: pd.DataFrame) -> pd.DataFrame:
    """Zones on 15m bars built from the 1m frame; one feature row per 15m close."""
    b = m1.assign(ts_utc=pd.to_datetime(m1["ts_ms"], unit="ms", utc=True)).set_index("ts_utc")
    b = b.resample("15min").agg({"open": "first", "high": "max", "low": "min", "close": "last",
                                 "ts_ms": "first"}).dropna(subset=["close"]).reset_index()
    b["ts_open_ms"], b["ts_close_ms"] = b["ts_ms"], b["ts_ms"] + 900_000
    b["tick_volume"], b["spread_mean_points"] = 1, 0.0
    b = add_classical(b).reset_index(drop=True)
    tr = SDTracker(SDParams(impulse_atr=1.0, base_range_atr=1.0))
    rows = []
    for i in range(len(b)):
        tr.step(i, b)
        c, atr = b.at[i, "close"], b.at[i, "atr"]
        fresh = tr.fresh()
        dem = [c - z.proximal for z in fresh if z.kind == DEMAND and z.proximal <= c]
        sup = [z.proximal - c for z in fresh if z.kind == SUPPLY and z.proximal >= c]
        inside = any(z.lo <= c <= z.hi for z in fresh)
        rows.append({"ts_ms": int(b.at[i, "ts_close_ms"]),
                     "sd_dist_demand": (min(dem) / atr) if dem and atr > 0 else np.nan,
                     "sd_dist_supply": (min(sup) / atr) if sup and atr > 0 else np.nan,
                     "sd_bias": sd_bias(tr.zones, c, atr), "sd_inside_fresh": float(inside),
                     "sd_n_fresh": float(len(fresh)), "sd_atr15_bps": atr / c * 1e4 if c else np.nan})
    return pd.DataFrame(rows)


def build_frame(data_root, symbol: str, d0: date, d1: date, extra: bool = False,
                peers: tuple[str, ...] = ("ETHUSDT", "SOLUSDT", "BNBUSDT")) -> pd.DataFrame:
    k = read_cache(data_root, "klines", symbol, d0, d1)
    if k.empty:
        raise SystemExit(f"no futures klines cached for {symbol}")
    f = k.copy()
    f["ts_close_ms"] = f["ts_ms"] + 60_000
    book = read_cache(data_root, "bookDepth", symbol, d0, d1)
    if not book.empty:
        f = _asof(f, book.assign(_book_ts=book["ts_ms"]))
    met = read_cache(data_root, "metrics", symbol, d0, d1)
    if not met.empty:
        f = _asof(f, met)
    if extra:
        prem = read_cache(data_root, "premiumIndexKlines", symbol, d0, d1)
        if not prem.empty:
            # kline rows are stamped with the bar OPEN; the premium is only known at the bar close
            f = _asof(f, prem.assign(ts_ms=prem["ts_ms"] + 60_000))
        fund = read_cache(data_root, "fundingRate", symbol, d0 - timedelta(days=40), d1)
        if not fund.empty:
            f = _asof(f, fund)
    sd = sd_features_15m(k)
    f = _asof(f, sd)
    f = f.sort_values("ts_ms").reset_index(drop=True)
    book_features(f)
    flow_features(f)
    bigmove_features(f)
    if extra:
        funding_features(f)
        cross_asset_features(f, {p[:-4].lower(): read_cache(data_root, "klines", p, d0, d1)
                                 for p in peers if p != symbol})
    return f


def feature_cols(f: pd.DataFrame) -> list[str]:
    return [c for c in f.columns if c.startswith(tuple(GROUPS))]


# ── labels ──────────────────────────────────────────────────────────────────

def barrier_labels(f: pd.DataFrame, horizon: int, tp_sigma: float, sl_sigma: float,
                   direction: int) -> pd.DataFrame:
    """Decision at minute t's close, entry at minute t+1 open. Barriers in units of sigma_H, the
    std of H-minute log returns over the previous day (causal). Same-minute TP and SL -> SL.
    Returns entry, tp/sl prices, outcome (+1 TP, -1 SL, 0 time), exit price, exit offset."""
    c = f["close"].to_numpy()
    o, h, l = f["open"].to_numpy(), f["high"].to_numpy(), f["low"].to_numpy()
    rH = np.log(f["close"] / f["close"].shift(horizon))
    sig = rH.rolling(1440, min_periods=720).std().to_numpy()
    n = len(f)
    entry = np.full(n, np.nan)
    entry[:-1] = o[1:]
    d = float(direction)
    tp = entry * np.exp(d * tp_sigma * sig)
    sl = entry * np.exp(-d * sl_sigma * sig)
    out = np.zeros(n, dtype=np.int8)
    exit_px = np.full(n, np.nan)
    exit_k = np.full(n, horizon, dtype=np.int32)
    done = np.zeros(n, bool)
    for k in range(1, horizon + 1):
        idx = np.arange(n - k)
        hh, ll = np.full(n, np.nan), np.full(n, np.nan)
        hh[idx], ll[idx] = h[idx + k], l[idx + k]
        sl_hit = (ll <= sl) if direction > 0 else (hh >= sl)
        tp_hit = (hh >= tp) if direction > 0 else (ll <= tp)
        new_sl = sl_hit & ~done
        new_tp = tp_hit & ~sl_hit & ~done
        out[new_sl], exit_px[new_sl], exit_k[new_sl] = -1, sl[new_sl], k
        out[new_tp], exit_px[new_tp], exit_k[new_tp] = 1, tp[new_tp], k
        done |= new_sl | new_tp
    end = np.minimum(np.arange(n) + horizon, n - 1)
    rest = ~done
    exit_px[rest] = c[end[rest]]
    valid = np.isfinite(sig) & np.isfinite(entry) & (np.arange(n) + horizon < n)
    return pd.DataFrame({"entry": entry, "tp": tp, "sl": sl, "outcome": out, "exit": exit_px,
                         "exit_k": exit_k, "valid": valid, "sigma": sig})
