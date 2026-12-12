"""Decision logic (REQUIREMENTS.md §9.1, §9.1b, §0.5). Pure function: the live
loop and the backtest call the identical decide()."""

from __future__ import annotations

from dataclasses import dataclass, field

from ..execution.risk import size


@dataclass
class Decision:
    action: str                    # "BUY" | "SELL" | "HOLD"
    direction: int = 0
    p_hat: float = float("nan")
    p_star: float = float("nan")
    edge: float = float("nan")
    kelly_f: float = 0.0
    lots: float = 0.0
    sl: float | None = None
    tp: float | None = None
    reason: str = ""               # gate that blocked, or "trade"
    digest: dict = field(default_factory=dict)


def breakeven_p(pt: float, sl: float, c_live: float) -> float:
    """p* = (sigma + c)/(pi + sigma), c in ATR units."""
    return (sl + c_live) / (pt + sl)


def _sgn(x) -> int:
    return (x > 0) - (x < 0)


def _g(row, k, default=float("nan")):
    try:
        v = row[k]
    except (KeyError, IndexError):
        return default
    return default if v is None else v


def decide(row, p_up, p_hat_meta, q_hat, spec, cfg, zone_signal=None, *,
           l0_dir: int = 0, l0_hit_rate: float | None = None, tier: str = "T1",
           price: float | None = None, atr: float | None = None,
           har_atr: float | None = None, minutes_since_open: float = 1e9,
           calendar_blocked: bool = False, trades_today: int = 0) -> Decision:
    """`row` maps feature name -> value (dict or Series). Keys used: p_crisis,
    adx, hurst, spread_z, spread_pct, spread_atr (live cost in ATR units),
    ofi_zscore, cvd_slope, pdelta_slope, updown_ratio, vr_10."""
    digest = {k: _g(row, k) for k in ("p_crisis", "adx", "hurst", "spread_z",
                                      "spread_pct", "vr_10")}
    digest.update(conformal_q=q_hat, tier=tier)

    def hold(reason, **kw):
        return Decision("HOLD", reason=reason, digest=digest, **kw)

    # 1. candidates
    d_l1 = _sgn(p_up - 0.5) if abs(p_up - 0.5) >= cfg.primary_delta else 0
    d = l0_dir or d_l1
    if zone_signal is not None:
        zd = 1 if zone_signal.direction == "LONG" else -1
        if d and d != zd:
            return hold("zone_direction_conflict")
        d = d or zd
    if d == 0:
        return hold("no_event")
    l0_only = bool(l0_dir) and d_l1 == 0 and p_hat_meta is None
    source = "L0" if l0_dir else ("ZONE" if zone_signal is not None and not d_l1 else "L1")
    digest["source"] = source

    # 2. gates
    if _g(row, "p_crisis", 0.0) > 0.5:
        return hold("crisis")
    adx, hurst = _g(row, "adx"), _g(row, "hurst")
    if adx == adx and hurst == hurst and adx < 15 and abs(hurst - 0.5) < 0.05:
        return hold("regime_guard_chop")
    if _g(row, "spread_pct", 0.0) > cfg.max_live_spread_pct:
        return hold("regime_guard_spread")
    if _g(row, "spread_z", 0.0) > 3:
        return hold("regime_guard_spread_blowout")
    if minutes_since_open < cfg.skip_min_after_open:
        return hold("regime_guard_session_open")
    if tier == "T1":
        ofi, cvd = _sgn(_g(row, "ofi_zscore", 0.0)), _sgn(_g(row, "cvd_slope", 0.0))
        ok = ofi == d and cvd == d
        digest["ofi_z_or_pdelta"] = _g(row, "ofi_zscore")
    elif tier == "NONE":      # OHLCV-only data: no orderflow exists; gate not applicable
        ok = True
    else:
        pd_s, ud = _sgn(_g(row, "pdelta_slope", 0.0)), _sgn(_g(row, "updown_ratio", 1.0) - 1)
        ok = pd_s == d and ud == d
        digest["ofi_z_or_pdelta"] = _g(row, "pdelta_slope")
    if not ok:
        return hold("orderflow_disagrees")
    if calendar_blocked:
        return hold("news_blackout")
    if trades_today >= cfg.max_trades_per_day:
        return hold("max_trades_per_day")

    # 3. meta decision
    if p_hat_meta is None:
        if l0_hit_rate is None:
            return hold("no_probability")
        p_hat = l0_hit_rate
    else:
        p_hat = p_hat_meta
    c_live = _g(row, "spread_atr", 0.0)
    p_star = breakeven_p(cfg.pt_mult, cfg.sl_mult, c_live)
    edge = p_hat - p_star
    digest.update(p_hat=p_hat, p_star=p_star, edge=edge)
    if edge < cfg.edge_margin:
        return hold("edge_margin", p_hat=p_hat, p_star=p_star, edge=edge)
    if p_hat_meta is not None and (1.0 - p_hat) > q_hat:
        return hold("conformal_abstain", p_hat=p_hat, p_star=p_star, edge=edge)

    # 4. sizing + levels
    lots, kelly_f, _ = size(p_hat, spec, cfg, har_atr or atr or 0.0, l0_only=l0_only or p_hat_meta is None)
    digest["kelly_f"] = kelly_f
    if lots <= 0:
        return hold("size_below_min", p_hat=p_hat, p_star=p_star, edge=edge, kelly_f=kelly_f)
    sl = tp = None
    if price is not None and atr:
        sl = price - d * cfg.sl_mult * atr
        tp = price + d * cfg.pt_mult * atr
    if zone_signal is not None:
        sl = zone_signal.stop_loss
    return Decision("BUY" if d > 0 else "SELL", d, p_hat, p_star, edge, kelly_f, lots,
                    sl, tp, "trade", digest)
