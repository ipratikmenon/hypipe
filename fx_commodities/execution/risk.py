"""Kelly sizing (REQUIREMENTS.md §9.3)."""

from __future__ import annotations

import math


def kelly_fraction(p_hat: float, pt: float, sl: float) -> float:
    """f* = (p(b+1)-1)/b with b = pt/sl. <=0 => no trade."""
    b = pt / sl
    return (p_hat * (b + 1) - 1) / b


def size(p_hat: float, spec, cfg, har_atr: float, *, l0_only: bool = False
         ) -> tuple[float, float, float]:
    """Returns (lots, kelly_f, risk_frac). lots=0 means no trade."""
    f_star = kelly_fraction(p_hat, cfg.pt_mult, cfg.sl_mult)
    cap = cfg.risk_per_trade_pct / 100.0
    if l0_only:
        risk_frac = 0.25 * cap
    else:
        risk_frac = min(cfg.kelly_fraction * f_star, cap)
    if f_star <= 0 or risk_frac <= 0 or har_atr <= 0:
        return 0.0, f_star, 0.0
    stop_value = (cfg.sl_mult * har_atr / spec.tick_size) * spec.tick_value
    raw = cfg.module_capital * risk_frac / stop_value
    lots = math.floor(raw / spec.volume_step + 1e-9) * spec.volume_step
    lots = min(lots, spec.volume_max, cfg.max_lots)
    if lots < spec.volume_min:
        return 0.0, f_star, risk_frac
    return round(lots, 8), f_star, risk_frac
