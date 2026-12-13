"""Supply & demand zones (base -> impulse), causal and streaming.

A DEMAND zone is a short, quiet base (1..base_max small-range bars) that price left
with a strong up-impulse bar closing above the whole base; SUPPLY is the mirror. The
zone is only known once the impulse bar has CLOSED (no lookahead). Boundaries follow
the usual convention: distal = the extreme of the base, proximal = the near edge of
the base bodies (the side price returns to first).

A zone is "fresh" until price first trades into it; it dies when a bar closes through
its distal edge, or when it gets older than max_age bars. `sd_bias` summarises where
price sits between the nearest fresh demand and supply.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

DEMAND, SUPPLY = "demand", "supply"


@dataclass(frozen=True)
class SDParams:
    base_max: int = 3
    base_range_atr: float = 0.7       # every base bar's range <= this x ATR
    impulse_atr: float = 1.5          # impulse body >= this x ATR
    zone_max_atr: float = 1.5         # skip zones wider than this x ATR
    max_age: int = 300                # bars before a fresh zone expires


@dataclass
class SDZone:
    kind: str
    proximal: float
    distal: float
    created_i: int
    touches: int = 0
    dead: bool = False

    @property
    def lo(self) -> float:
        return min(self.proximal, self.distal)

    @property
    def hi(self) -> float:
        return max(self.proximal, self.distal)

    @property
    def mid(self) -> float:
        return (self.proximal + self.distal) / 2


@dataclass
class SDTracker:
    params: SDParams = field(default_factory=SDParams)
    zones: list[SDZone] = field(default_factory=list)
    _cache: tuple = field(default=(None, None), repr=False)

    def _arrays(self, bars: pd.DataFrame):
        if self._cache[0] is not bars:
            self._cache = (bars, {k: bars[k].to_numpy() for k in ("open", "high", "low", "close", "atr")})
        return self._cache[1]

    def detect(self, i: int, bars: pd.DataFrame) -> SDZone | None:
        """Look for a base->impulse ending at closed bar i."""
        p = self.params
        A = self._arrays(bars)
        o, h, l, c, atr = A["open"], A["high"], A["low"], A["close"], A["atr"]
        if i < p.base_max + 1 or not (atr[i - 1] > 0):
            return None
        a = atr[i - 1]                                  # ATR known before the impulse bar
        body = c[i] - o[i]
        if abs(body) < p.impulse_atr * a:
            return None
        up = body > 0
        k = 0
        while k < p.base_max and (h[i - 1 - k] - l[i - 1 - k]) <= p.base_range_atr * a:
            k += 1
        if k == 0:
            return None
        lo_i, hi_i = i - k, i - 1
        b_hi, b_lo = h[lo_i:hi_i + 1].max(), l[lo_i:hi_i + 1].min()
        bodies_top = np.maximum(o[lo_i:hi_i + 1], c[lo_i:hi_i + 1]).max()
        bodies_bot = np.minimum(o[lo_i:hi_i + 1], c[lo_i:hi_i + 1]).min()
        if up and c[i] > b_hi:
            z = SDZone(DEMAND, proximal=bodies_top, distal=b_lo, created_i=i)
        elif (not up) and c[i] < b_lo:
            z = SDZone(SUPPLY, proximal=bodies_bot, distal=b_hi, created_i=i)
        else:
            return None
        if z.hi - z.lo > p.zone_max_atr * a or z.hi - z.lo <= 0:
            return None
        if any(not q.dead and q.kind == z.kind and q.lo <= z.hi and q.hi >= z.lo for q in self.zones):
            return None                                 # overlaps a live zone of the same kind
        return z

    def step(self, i: int, bars: pd.DataFrame) -> list[tuple[SDZone, bool]]:
        """Advance with closed bar i. Returns [(zone, was_fresh)] for zones this bar touched
        (first touch only has was_fresh=True). New zones are added AFTER touches are scored,
        so a zone can never be touched by its own impulse bar."""
        A = self._arrays(bars)
        row = {k: A[k][i] for k in ("open", "high", "low", "close")}
        touched = []
        for z in self.zones:
            if z.dead:
                continue
            if i - z.created_i > self.params.max_age:
                z.dead = True
                continue
            if z.kind == DEMAND:
                broke, hit = row["close"] < z.distal, row["low"] <= z.proximal
            else:
                broke, hit = row["close"] > z.distal, row["high"] >= z.proximal
            if hit:
                touched.append((z, z.touches == 0))
                z.touches += 1
            if broke:
                z.dead = True
        new = self.detect(i, bars)
        if new is not None:
            self.zones.append(new)
        self.zones = [z for z in self.zones if not z.dead][-60:]
        return touched

    def fresh(self, kind: str | None = None) -> list[SDZone]:
        return [z for z in self.zones if not z.dead and z.touches == 0
                and (kind is None or z.kind == kind)]


def sd_bias(zones: list[SDZone], price: float, atr: float) -> float:
    """+1 = price sits right on fresh demand with no supply nearby (long bias);
    -1 = mirror; 0 = balanced or no fresh zones. Distances measured in ATR."""
    if not (atr > 0):
        return 0.0
    dem = [price - z.proximal for z in zones if z.kind == DEMAND and not z.dead and z.touches == 0 and z.proximal <= price]
    sup = [z.proximal - price for z in zones if z.kind == SUPPLY and not z.dead and z.touches == 0 and z.proximal >= price]
    dd = min(dem) / atr if dem else np.inf
    ds = min(sup) / atr if sup else np.inf
    if np.isinf(dd) and np.isinf(ds):
        return 0.0
    if np.isinf(ds):
        return float(1.0 / (1.0 + dd))
    if np.isinf(dd):
        return float(-1.0 / (1.0 + ds))
    return float((ds - dd) / (ds + dd + 1e-12))
