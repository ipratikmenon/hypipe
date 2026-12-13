"""Supply/demand retest strategy.

Entry (decided on a CLOSED bar, filled at the next open by the engine):
  LONG  when a FRESH demand zone is touched for the first time and the bar rejects it:
        low <= proximal, close back above proximal, close > open, low not through distal.
  SHORT is the mirror on fresh supply.
Stop: beyond the distal edge by sl_buf x ATR.  Target: tp_r x risk, capped at the nearest
opposing FRESH zone's proximal edge; the trade is skipped if the capped reward/risk < min_rr.
Skipped too: stop too wide/narrow, or round-trip cost > cost_frac of the risk distance.
Optional trend filter: 'dema' requires close on the trend side of DEMA-95.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from ..features.supply_demand import DEMAND, SUPPLY, SDParams, SDTracker
from .engine import Order


@dataclass(frozen=True)
class SDRules:
    tp_r: float = 2.0
    min_rr: float = 1.2
    sl_buf: float = 0.1               # x ATR beyond distal
    stop_min_atr: float = 0.3
    stop_max_atr: float = 2.5
    cost_frac: float = 0.25           # skip if round-trip cost > this x risk distance
    trend: str = "none"               # none | dema
    lots: float = 0.01


class SupplyDemandStrategy:
    def __init__(self, costs, sd: SDParams = SDParams(), rules: SDRules = SDRules()):
        self.sd, self.rules = sd, rules
        self.tracker = SDTracker(sd)
        self.warmup = 110
        self._commission_px = 2 * costs.commission_per_lot_side * costs.point / costs.tick_value_per_lot
        self._costs = costs
        self.n_signals = self.n_skipped = 0
        self._next = 0

    def _cost_px(self, row) -> float:
        c = self._costs
        return (row["spread_mean_points"] + 2 * c.slippage_points) * c.point + self._commission_px

    def on_bar_close(self, i: int, bars: pd.DataFrame) -> Order | None:
        # the tracker must see every bar, including warm-up ones
        row = bars.iloc[i]
        for j in range(self._next, i):          # the engine skips bars while a trade is open
            self.tracker.step(j, bars)
        self._next = i + 1
        touched = self.tracker.step(i, bars)
        r = self.rules
        atr = row["atr"]
        if not (atr > 0) or i < self.warmup:
            return None
        for z, fresh in touched:
            if not fresh:
                continue
            long = z.kind == DEMAND
            if long:
                ok = row["low"] >= z.distal and row["close"] > z.proximal and row["close"] > row["open"]
            else:
                ok = row["high"] <= z.distal and row["close"] < z.proximal and row["close"] < row["open"]
            if not ok:
                continue
            if r.trend == "dema":
                side = row["close"] > row["dema_95"]
                if side != long:
                    continue
            d = 1.0 if long else -1.0
            entry = row["close"]
            sl = z.distal - d * r.sl_buf * atr
            risk = d * (entry - sl)
            if not (r.stop_min_atr * atr <= risk <= r.stop_max_atr * atr):
                self.n_skipped += 1
                continue
            if self._cost_px(row) > r.cost_frac * risk:
                self.n_skipped += 1
                continue
            tp = entry + d * r.tp_r * risk
            opp = [q.proximal for q in self.tracker.fresh(SUPPLY if long else DEMAND)
                   if d * (q.proximal - entry) > 0]
            if opp:
                nearest = min(opp) if long else max(opp)
                if d * (tp - nearest) > 0:
                    tp = nearest
            if d * (tp - entry) < r.min_rr * risk:
                self.n_skipped += 1
                continue
            self.n_signals += 1
            return Order("LONG" if long else "SHORT", stop_loss=sl, target=tp, lots=r.lots,
                         tag="sd_retest", meta={"zone": z.kind, "risk": risk})
        return None
