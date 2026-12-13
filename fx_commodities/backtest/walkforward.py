"""Walk-forward evaluation with deployment gates (REQUIREMENTS.md §10.3).

Per window: fit the primary on the train slice (purged-CV out-of-fold p_up for
the meta stage), build meta-labelled events, fit the meta model on the early
events, isotonic-calibrate and conformal-calibrate on later held-out events,
then trade the untouched test slice through the SAME decide() as live.
Hyperparameters are FROZEN (never tuned here), so a run costs one trial.

    python -m fx_commodities.backtest.walkforward --synthetic
    python -m fx_commodities.backtest.walkforward --symbol BTCUSD
"""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import Settings, load_settings
from ..execution.risk import size  # noqa: F401  (re-exported for callers)
from ..model.conformal import conformal_quantile, ece, fit_isotonic
from ..model.dataset import (average_uniqueness, build_dataset, purged_kfold_indices,
                             time_decay_weights)
from ..model.ensemble import decide
from ..model.har import HarRV, har_atr, realized_variance
from ..model.frac_diff import ffd_features, select_d
from ..model.kalman import kalman_trend
from ..model.labeling import triple_barrier_labels
from ..model.meta import meta_features, meta_labels, primary_events, train_meta
from ..model.regime import RegimeHMM, variance_ratio_features
from ..model.train import train_primary
from .baseline import DemaBaseline
from .common import costs_for, crypto_costs, load_bars, spec_for, synthetic_bars, synthetic_costs
from .engine import Backtester, Order
from .stats import dsr, ledger_stats, psr, record_trial, sharpe

log = logging.getLogger(__name__)

FEATURES = ["adx", "atr_pct", "d_dema10", "d_dema20", "d_dema95", "dema_slope",
            "ret_1", "ret_5", "ret_20", "vr_10", "kf_velocity_z", "ffd_price_z",
            "mod_sin", "mod_cos", "in_london", "in_ny", "spread_atr"]

F1_EXTRA = ["vwap_z", "d_pdh", "d_pdl", "d_dayopen", "atr_rank", "dow_sin", "dow_cos",
            "spread_z", "rv_ratio"]
F2_EXTRA = ["usd_ret5", "usd_ret20", "usd_disp"]
# Aggressor-side orderflow (needs flow columns from data.orderflow_bars). O1 = single-bar flow,
# O2 = + multi-bar flow persistence / CVD-vs-price divergence / absorption.
O1_EXTRA = ["of_delta_ratio", "of_delta_z", "of_vol_z", "of_big_ratio", "of_size_z"]
O2_EXTRA = ["of_dr_ma3", "of_dr_ma12", "of_cvd_slope", "of_cvd_div", "of_absorb"]
FEATURE_SETS = {"F0": FEATURES, "F1": FEATURES + F1_EXTRA, "F2": FEATURES + F1_EXTRA + F2_EXTRA,
                "O1": FEATURES + O1_EXTRA, "O2": FEATURES + O1_EXTRA + O2_EXTRA}


def add_flow_features(f: pd.DataFrame) -> None:
    """Causal orderflow features, in place. Every rolling stat uses only past bars."""
    eps = 1e-12
    buy, sell = f["buy_vol"], f["sell_vol"]
    tot, delta = buy + sell, buy - sell
    dstd = delta.rolling(200, min_periods=50).std()
    f["of_delta_ratio"] = delta / (tot + eps)
    f["of_delta_z"] = delta / (dstd + eps)
    lv = np.log1p(f["volume"])
    f["of_vol_z"] = (lv - lv.rolling(200, min_periods=50).mean()) / (lv.rolling(200, min_periods=50).std() + eps)
    f["of_big_ratio"] = ((f["big_buy"] - f["big_sell"]) / (f["big_buy"] + f["big_sell"] + eps)).fillna(0.0)
    ls = np.log((f["volume"] / f["n_trades"].clip(lower=1)) + eps)
    f["of_size_z"] = (ls - ls.rolling(200, min_periods=50).mean()) / (ls.rolling(200, min_periods=50).std() + eps)
    f["of_dr_ma3"] = f["of_delta_ratio"].rolling(3).mean()
    f["of_dr_ma12"] = f["of_delta_ratio"].rolling(12).mean()
    cvd = delta.cumsum()
    f["of_cvd_slope"] = (cvd - cvd.shift(12)) / (dstd * np.sqrt(12) + eps)
    r12 = np.log(f["close"] / f["close"].shift(12))
    f["of_cvd_div"] = f["of_cvd_slope"] - r12 / (r12.rolling(500, min_periods=100).std() + eps)
    f["of_absorb"] = f["of_delta_z"] - f["ret_1"]

FROZEN_PARAMS = dict(n_estimators=150, min_child_samples=100)
GATE_PF, GATE_DD_FRAC, GATE_PSR = 1.1, 0.10, 0.95


def build_features(bars: pd.DataFrame, costs, cfg: Settings, rv_window: int = 72) -> pd.DataFrame:
    """Causal feature frame (every column uses only data up to its own bar)."""
    f = bars.reset_index(drop=True).copy()
    c, atr = f["close"], f["atr"]
    f["atr_pct"] = atr / c
    for n in (10, 20, 95):
        f[f"d_dema{n}"] = (c - f[f"dema_{n}"]) / atr
    f["dema_slope"] = (f["dema_10"] - f["dema_10"].shift(3)) / atr
    lr = np.log(c / c.shift(1))
    for k in (1, 5, 20):
        f[f"ret_{k}"] = np.log(c / c.shift(k)) / (atr / c)
    f["vr_10"] = variance_ratio_features(c, q=10, window=200)["vr_10"]
    f["kf_velocity_z"] = kalman_trend(np.log(c), cfg.kalman_q, cfg.kalman_r)["kf_velocity_z"]
    sp = f["spread_mean_points"]
    # live round-trip cost in ATR units: spread + slippage (both sides) + commission
    commission_px = 2 * costs.commission_per_lot_side * costs.point / costs.tick_value_per_lot
    f["cost_px"] = (sp + 2 * costs.slippage_points) * costs.point + commission_px
    f["spread_atr"] = f["cost_px"] / atr          # replaced per window by cost_px / atr_h
    f["atr_h"] = atr                              # replaced per window by HAR-ATR
    f["p_crisis"] = 0.0                           # replaced per window by the HMM
    f["spread_pct"] = sp * costs.point / c * 100
    f["spread_z"] = (sp - sp.rolling(200, min_periods=50).mean()) / sp.rolling(200, min_periods=50).std()
    f["l0_dir"] = np.where(f["cross_up"] & (c > f["dema_95"]), 1,
                           np.where(f["cross_down"] & (c < f["dema_95"]), -1, 0))
    from ..chart_data import session_levels, vwap_bands
    vw, lv = vwap_bands(f), session_levels(f)
    f["vwap_z"] = (c - vw["vwap"]) / atr
    f["d_pdh"], f["d_pdl"] = (c - lv["pdh"]) / atr, (c - lv["pdl"]) / atr
    f["d_dayopen"] = (c - lv["day_open"]) / atr
    f["atr_rank"] = atr.rolling(1000, min_periods=200).rank(pct=True)
    dow = f["ts_utc"].dt.dayofweek
    f["dow_sin"], f["dow_cos"] = np.sin(2 * np.pi * dow / 5), np.cos(2 * np.pi * dow / 5)
    f["rv_ratio"] = lr.rolling(12).std() / lr.rolling(120).std()
    if "buy_vol" in f.columns:
        add_flow_features(f)
    f["_lr"] = lr
    f["_lrv"] = np.log((lr ** 2).rolling(rv_window, min_periods=rv_window // 2).sum() + 1e-12)
    return f


def bars_per_day_of(F: pd.DataFrame) -> float:
    width_ms = float(np.median(F["ts_close_ms"] - F["ts_open_ms"]))
    return 86_400_000.0 / width_ms


def add_regime_and_har(seg: pd.DataFrame, n_train: int, cfg: Settings) -> tuple[pd.DataFrame, dict]:
    """Fit HMM + HAR on seg[:n_train] only; apply CAUSALLY (forward filter, lagged
    HAR forecast) over the whole segment. Failures degrade gracefully and are
    reported: p_crisis=0 / atr_h=atr."""
    seg = seg.copy()
    info = {"hmm_ok": False, "har_ok": False}
    obs = pd.DataFrame({"r": seg["_lr"] * 100, "lrv": seg["_lrv"]})
    valid = obs.notna().all(axis=1).to_numpy()
    tr_valid = valid.copy()
    tr_valid[n_train:] = False
    try:
        hmm = RegimeHMM(cfg.hmm_states).fit(obs.to_numpy()[tr_valid])
        probs = hmm.filtered_probs(obs.to_numpy()[valid])
        seg.loc[valid, "p_crisis"] = probs["p_crisis"].to_numpy()
        info["hmm_ok"] = True
    except Exception as e:                       # noqa: BLE001
        log.warning("HMM unavailable (%s) — p_crisis=0", e)
    try:
        rv = realized_variance(seg.iloc[:n_train])
        har = HarRV().fit(rv)
        fc = har.forecast_series(realized_variance(seg)).dropna()
        seg["atr_h"] = har_atr(seg["atr"], seg, fc, bars_per_day_of(seg))
        info["har_ok"] = True
    except Exception as e:                       # noqa: BLE001
        log.warning("HAR unavailable (%s) — atr_h=atr", e)
    seg["spread_atr"] = seg["cost_px"] / seg["atr_h"]
    return seg, info


def _predict(model, F: pd.DataFrame, feats: list) -> pd.Series:
    ok = F[feats].notna().all(axis=1)
    out = pd.Series(np.nan, index=F.index)
    if ok.any():
        out[ok] = model.predict_proba(F.loc[ok, feats])[:, 1]
    return out


def _sample_touch(meta: pd.DataFrame) -> np.ndarray:
    """Map bar-position t_touch to sample-index space for purging."""
    t0 = meta["t0"].to_numpy()
    return np.searchsorted(t0, meta["t_touch"].to_numpy(), side="right") - 1


def fit_window(train: pd.DataFrame, cfg: Settings, params: dict, min_events: int = 80,
               feats: list | None = None):
    """Returns dict(primary, meta, iso, q_hat, ece, n_events) or None if too thin."""
    feats = feats or FEATURES
    labels = triple_barrier_labels(train, train["atr_h"], cfg.pt_mult, cfg.sl_mult,
                                   cfg.max_hold_bars)
    X, y, w, meta = build_dataset(train, labels, feats)
    if len(X) < 300 or y.nunique() < 2:
        return None
    t_touch_s = _sample_touch(meta)
    oof = pd.Series(np.nan, index=train.index)
    for tr, te in purged_kfold_indices(len(X), t_touch_s, 3, cfg.embargo_pct):
        if len(tr) < 100 or y.iloc[tr].nunique() < 2:
            continue
        m = train_primary(X.iloc[tr], y.iloc[tr], w.iloc[tr], params)
        oof.iloc[X.index[te]] = m.predict_proba(X.iloc[te])[:, 1]
    primary = train_primary(X, y, w, params)

    ev = primary_events(train, oof, cfg.primary_delta, train["l0_dir"])
    ml = meta_labels(train, train["atr_h"], ev, cfg.pt_mult, cfg.sl_mult, cfg.max_hold_bars)
    keep = ml["m"].notna() & train.loc[ev.index, feats].notna().all(axis=1)
    ev, ml = ev[keep.to_numpy()], ml[keep.to_numpy()]
    if len(ev) < min_events:
        return None
    XM = meta_features(train.loc[ev.index, feats], oof, ev)
    pos = ev["pos"].to_numpy()
    u = average_uniqueness(pos, ml["t_touch"].to_numpy()) * time_decay_weights(len(ev))
    n_cal = max(int(len(ev) * 0.3), 30)
    cal_start = len(ev) - n_cal
    fit_mask = ml["t_touch"].to_numpy() < pos[cal_start]       # purge into the cal block
    fit_mask[cal_start:] = False
    if fit_mask.sum() < 40 or ml["m"].iloc[:cal_start][fit_mask[:cal_start]].nunique() < 2:
        return None
    meta_model = train_meta(XM[fit_mask], ml["m"][fit_mask], u[fit_mask], params)
    p_cal = meta_model.predict_proba(XM.iloc[cal_start:])[:, 1]
    m_cal = ml["m"].iloc[cal_start:].to_numpy()
    k = len(p_cal) // 2
    iso = fit_isotonic(p_cal[:k], m_cal[:k])
    p2 = iso.predict(p_cal[k:])
    q_hat = conformal_quantile(p2, m_cal[k:], cfg.conformal_eps)
    return {"primary": primary, "meta": meta_model, "iso": iso, "q_hat": q_hat,
            "ece": ece(p2, m_cal[k:]), "n_events": len(ev)}


class MLStrategy:
    """Replays decide() on a test slice using precomputed model outputs."""
    warmup = 0

    def __init__(self, test: pd.DataFrame, p_up: pd.Series, p_hat: dict, q_hat: float,
                 cfg: Settings, spec, tier: str = "NONE"):
        self.rows = test.to_dict("records")
        self.p_up, self.p_hat, self.q_hat = p_up.to_numpy(), p_hat, q_hat
        self.cfg, self.spec, self.tier = cfg, spec, tier
        self.decisions: list = []

    def on_bar_close(self, i: int, bars: pd.DataFrame) -> Order | None:
        ph = self.p_hat.get(i)
        if ph is None or not np.isfinite(self.p_up[i]):
            return None
        r = self.rows[i]
        d = decide(r, float(self.p_up[i]), ph, self.q_hat, self.spec, self.cfg,
                   l0_dir=int(r["l0_dir"]), tier=self.tier, price=r["close"],
                   atr=r["atr_h"], har_atr=r["atr_h"])
        if d.action == "HOLD":
            return None
        self.decisions.append(d)
        return Order("LONG" if d.direction > 0 else "SHORT", stop_loss=d.sl, target=d.tp,
                     lots=d.lots, tag="ml", meta={"p_hat": d.p_hat, "edge": d.edge})


def _slice_p_hat(fit: dict, test: pd.DataFrame, cfg: Settings, feats: list):
    p_up = _predict(fit["primary"], test, feats)
    ev = primary_events(test, p_up, cfg.primary_delta, test["l0_dir"])
    ev = ev[test.loc[ev.index, feats].notna().all(axis=1).to_numpy()]
    p_hat = {}
    if len(ev):
        XM = meta_features(test.loc[ev.index, feats], p_up, ev)
        raw = fit["meta"].predict_proba(XM)[:, 1]
        p_hat = dict(zip(ev["pos"].to_numpy().tolist(), fit["iso"].predict(raw).tolist()))
    return p_up, p_hat


def _pf(pnl: np.ndarray) -> float:
    gl = -pnl[pnl < 0].sum()
    return float(pnl[pnl > 0].sum() / gl) if gl > 0 else (float("inf") if pnl.sum() > 0 else 0.0)


def evaluate_gates(pnl: np.ndarray, cfg: Settings, n_trials: int = 1,
                   var_sr: float = 0.0) -> dict:
    """The three §10.3 deployment gates + DSR (reported, not gated)."""
    cap = cfg.module_capital
    if len(pnl) < 2:
        return {"n_trades": int(len(pnl)), "pass_all": False, "psr": 0.0, "dsr": 0.0,
                "n_trials": int(n_trials), "gates": {}, "sharpe_per_trade": 0.0}
    ret = pnl / cap
    eq = np.cumsum(pnl)
    dd = float((np.maximum.accumulate(np.concatenate([[0.0], eq]))[1:] - eq).max())
    pf, p = _pf(pnl), psr(ret, 0.0)
    out = {"n_trades": int(len(pnl)), "net_pnl": float(pnl.sum()),
           "profit_factor_after_costs": pf, "max_dd_frac": dd / cap, "psr": p,
           "dsr": dsr(ret, max(n_trials, 1), var_sr), "sharpe_per_trade": sharpe(ret),
           "n_trials": int(n_trials)}
    out["gates"] = {"pf>=1.1": pf >= GATE_PF, "max_dd<=10%": dd / cap <= GATE_DD_FRAC,
                    "psr>=0.95": p >= GATE_PSR}
    out["pass_all"] = all(out["gates"].values())
    return out


def walkforward(bars: pd.DataFrame, cfg: Settings, costs, symbol: str = "SYM",
                train_days: int = 60, test_days: int = 10, bars_per_day: int = 288,
                params: dict | None = None, ledger_path: Path | None = None,
                record: bool = False, min_events: int = 80,
                rv_window: int | None = None, feature_set: str = "F0",
                cross: pd.DataFrame | None = None, score_from_ms: int | None = None) -> dict:
    params = {**FROZEN_PARAMS, **(params or {})}
    spec = spec_for(costs, symbol)
    if rv_window is None:                # ~6h of bars regardless of bar width
        width_min = float(np.median(bars["ts_close_ms"] - bars["ts_open_ms"])) / 60_000
        rv_window = max(6, round(360 / width_min))
    feats = FEATURE_SETS[feature_set]
    F = build_features(bars, costs, cfg, rv_window)
    if cross is not None:                       # causal cross-asset columns, joined on bar open
        F = F.join(cross, on="ts_open_ms")
    train_n, test_n = train_days * bars_per_day, test_days * bars_per_day
    starts = range(0, len(F) - train_n - test_n + 1, test_n)
    windows, all_pnl, base_pnl, trades_meta = [], [], [], []
    for wi, a in enumerate(starts):
        b, c = a + train_n, a + train_n + test_n
        if score_from_ms is not None and int(F["ts_open_ms"].iloc[b]) < score_from_ms:
            continue                       # warm-up window: trains on past data, not scored
        seg, info = add_regime_and_har(F.iloc[a:c].reset_index(drop=True), train_n, cfg)
        tr = seg.iloc[:train_n].reset_index(drop=True)
        te = seg.iloc[train_n:].reset_index(drop=True)
        d = select_d(np.log(tr["close"]), cfg.ffd_adf_alpha)
        ffd = ffd_features(F["close"], d)
        tr = tr.assign(ffd_price_z=ffd["ffd_price_z"].iloc[a:b].to_numpy())
        te = te.assign(ffd_price_z=ffd["ffd_price_z"].iloc[b:c].to_numpy())
        fit = fit_window(tr, cfg, params, min_events, feats)
        if fit is None:
            windows.append({"window": wi, "skipped": "too few events/samples"})
            continue
        p_up, p_hat = _slice_p_hat(fit, te, cfg, feats)
        strat = MLStrategy(te, p_up, p_hat, fit["q_hat"], cfg, spec)
        res = Backtester(te, costs, cfg.max_hold_bars).run(strat)
        pnl = np.array([t.pnl for t in res.trades])
        base = DemaBaseline(cfg.pt_mult, cfg.sl_mult, lots=0.01)
        base.warmup = 0
        bres = Backtester(te, costs, cfg.max_hold_bars).run(base)
        bpnl = np.array([t.pnl for t in bres.trades])
        all_pnl.extend(pnl.tolist())
        base_pnl.extend(bpnl.tolist())
        windows.append({"window": wi, "d": d, **info,
                        "crisis_frac_test": float((te["p_crisis"] > 0.5).mean()), "q_hat": fit["q_hat"], "ece": fit["ece"],
                        "n_train_events": fit["n_events"], "n_trades": len(pnl),
                        "net_pnl": float(pnl.sum()) if len(pnl) else 0.0,
                        "profit_factor": _pf(pnl) if len(pnl) else None})
    n_prev, var_sr = ledger_stats(ledger_path) if ledger_path else (0, 0.0)
    pnl_arr = np.array(all_pnl)
    agg = evaluate_gates(pnl_arr, cfg, n_prev + 1, var_sr)
    report = {"symbol": symbol, "params_frozen": params, "windows": windows,
              "n_windows_run": sum(1 for w in windows if "skipped" not in w),
              "aggregate": agg,
              "baseline_dema_pf": _pf(np.array(base_pnl)) if base_pnl else None,
              "pnl": all_pnl}
    if record and ledger_path and len(pnl_arr) > 1:
        record_trial(ledger_path, f"walkforward_{symbol}", agg["sharpe_per_trade"],
                     {"symbol": symbol})
    return report


def write_report(report: dict, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"walkforward_{report['symbol']}"
    slim = {k: v for k, v in report.items() if k != "pnl"}
    (out_dir / f"{stem}.json").write_text(json.dumps(slim, indent=2, default=str))
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(8, 3))
        ax.plot(np.cumsum(report["pnl"]))
        ax.set_title(f"{report['symbol']} OOS equity (net of costs)")
        fig.savefig(out_dir / f"{stem}.png", dpi=100, bbox_inches="tight")
        plt.close(fig)
    except ImportError:
        log.warning("matplotlib missing — equity PNG skipped")
    return out_dir / f"{stem}.json"


USD_SIGN = {"EURUSD": 1.0, "GBPUSD": 1.0, "XAUUSD": 1.0, "XAGUSD": 1.0, "USDJPY": -1.0}


def cross_asset_features(symbol_bars: dict) -> pd.DataFrame:
    """Causal USD-strength composite: signed mean of trailing returns across the
    universe, plus cross-sectional dispersion. Index = bar open ms."""
    r5, r20 = {}, {}
    for sym, b in symbol_bars.items():
        c = b.set_index("ts_open_ms")["close"]
        c = c[~c.index.duplicated()]
        sgn = USD_SIGN.get(sym, 0.0)
        r5[sym], r20[sym] = sgn * np.log(c / c.shift(5)), sgn * np.log(c / c.shift(20))
    a5, a20 = pd.DataFrame(r5), pd.DataFrame(r20)
    return pd.DataFrame({"usd_ret5": a5.mean(axis=1), "usd_ret20": a20.mean(axis=1),
                         "usd_disp": a5.std(axis=1)})


def run_universe(symbol_bars: dict, cfg: Settings, costs_map: dict, *,
                 ledger_path: Path | None = None, record: bool = False,
                 exp_id: str | None = None, **kw) -> dict:
    """Walk-forward every symbol, then gate the POOLED OOS trades (one trial per
    run). Symbols with per-symbol profit factor < 1.0 are dropped from the live
    universe (REQUIREMENTS §10.3). `kw` goes to walkforward()."""
    fs = kw.get("feature_set", "F0")
    cross = cross_asset_features(symbol_bars) if fs == "F2" else None
    per = {sym: walkforward(bars, cfg, costs_map[sym], sym, cross=cross, **kw)
           for sym, bars in symbol_bars.items()}
    n_prev, var_sr = ledger_stats(ledger_path) if ledger_path else (0, 0.0)
    pooled_pnl = np.array([x for r in per.values() for x in r["pnl"]])
    pooled = evaluate_gates(pooled_pnl, cfg, n_prev + 1, var_sr)
    keep, dropped = [], {}
    for sym, r in per.items():
        pf = r["aggregate"].get("profit_factor_after_costs")
        if pf is not None and pf >= 1.0:
            keep.append(sym)
        else:
            dropped[sym] = pf
    live = {"symbols": keep if pooled["pass_all"] else [], "profitable_symbols": keep,
            "dropped_pf_below_1": dropped, "pooled_gates_pass": pooled["pass_all"]}
    if record and ledger_path and len(pooled_pnl) > 1:
        record_trial(ledger_path, exp_id or "walkforward_" + "+".join(per), pooled["sharpe_per_trade"],
                     {"symbols": list(per)})
    return {"per_symbol": per, "pooled": pooled, "live_universe": live,
            "pooled_pnl": pooled_pnl.tolist()}


def write_universe(rep: dict, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    for r in rep["per_symbol"].values():
        write_report(r, out_dir)
    pooled = {"pooled": rep["pooled"],
              "per_symbol": {s: r["aggregate"] for s, r in rep["per_symbol"].items()}}
    (out_dir / "walkforward_POOLED.json").write_text(json.dumps(pooled, indent=2, default=str))
    (out_dir / "live_universe.json").write_text(json.dumps(rep["live_universe"], indent=2))
    return out_dir / "live_universe.json"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbol", default="BTCUSD", help="one symbol or comma list")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--train-days", type=int, default=60)
    ap.add_argument("--test-days", type=int, default=10)
    ap.add_argument("--fee-bps", type=float, default=5.0)
    ap.add_argument("--no-record", action="store_true", help="do not increment trial ledger")
    a = ap.parse_args()
    cfg = load_settings()
    ledger = None if a.synthetic else cfg.reports_dir / "trials.json"
    record = not a.no_record and ledger is not None
    if a.synthetic:
        sb, cm = {"SYNTH": synthetic_bars(288 * 100)}, {"SYNTH": synthetic_costs()}
        td, sd = 40, 10
    else:
        from ..data.store import Store
        store = Store(cfg.data_root)
        sb = {s: load_bars(store, s) for s in [x.strip().upper() for x in a.symbol.split(",")]}
        cm = {s: costs_for(s, float(b["close"].mean()), a.fee_bps) for s, b in sb.items()}
        td, sd = a.train_days, a.test_days
    rep = run_universe(sb, cfg, cm, ledger_path=ledger, record=record,
                       train_days=td, test_days=sd)
    path = write_universe(rep, cfg.reports_dir)
    print(json.dumps({"pooled": rep["pooled"], "live_universe": rep["live_universe"],
                      "per_symbol_pf": {s: r["aggregate"].get("profit_factor_after_costs")
                                        for s, r in rep["per_symbol"].items()}}, indent=2, default=str))
    print("report:", path)


if __name__ == "__main__":
    main()
