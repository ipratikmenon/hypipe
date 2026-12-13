import numpy as np
import pandas as pd

from fx_commodities.backtest.common import synthetic_costs
from fx_commodities.backtest.sd_strategy import SDRules, SupplyDemandStrategy
from fx_commodities.features.supply_demand import (DEMAND, SUPPLY, SDParams, SDTracker,
                                                  sd_bias)


def frame(rows, atr=1.0):
    df = pd.DataFrame(rows, columns=["open", "high", "low", "close"])
    df["atr"] = atr
    df["spread_mean_points"] = 0.0
    df["ts_open_ms"] = np.arange(len(df)) * 900_000
    df["ts_close_ms"] = df["ts_open_ms"] + 900_000
    df["dema_95"] = df["close"].mean()
    return df


def flat(n, p=100.0):
    return [(p, p + 0.2, p - 0.2, p)] * n


def demand_pattern():
    # quiet base around 100, then +2 ATR impulse closing above the base
    return flat(10) + [(100, 100.3, 99.8, 100.1), (100.1, 100.4, 99.9, 100.2), (100.2, 102.4, 100.1, 102.3)]


def test_demand_zone_detected_only_after_impulse_close():
    bars = frame(demand_pattern())
    t = SDTracker(SDParams())
    for i in range(len(bars) - 1):
        t.step(i, bars)
    assert not t.zones                                   # impulse bar not seen yet
    t.step(len(bars) - 1, bars)
    z = t.zones[0]
    assert z.kind == DEMAND and z.distal < z.proximal <= 100.3 and z.touches == 0


def test_supply_mirror_and_wide_zone_rejected():
    rows = [(200 - o + 0, 200 - l, 200 - h, 200 - c) for o, h, l, c in demand_pattern()]
    bars = frame(rows)
    t = SDTracker()
    for i in range(len(bars)):
        t.step(i, bars)
    assert t.zones and t.zones[0].kind == SUPPLY
    wide = frame(flat(10) + [(100, 103, 98, 101)] * 1 + [(101, 104.5, 100.5, 104.4)])   # base range 5 ATR
    t2 = SDTracker()
    for i in range(len(wide)):
        t2.step(i, wide)
    assert not t2.zones


def test_first_touch_only_and_break_kills():
    rows = demand_pattern() + [(102.3, 102.5, 100.2, 100.4)]          # retest: touches the zone
    bars = frame(rows + [(100.4, 100.6, 99.0, 99.0)])                    # then closes through distal
    t = SDTracker()
    seen = [t.step(i, bars) for i in range(len(bars))]
    first = seen[len(demand_pattern())]
    assert len(first) == 1 and first[0][1] is True                       # fresh touch
    assert t.zones == [] or all(z.dead for z in t.zones) or not t.fresh()
    assert t.fresh() == []


def test_strategy_enters_on_rejection_with_sane_orders():
    base = demand_pattern() + [(102.3, 102.4, 101.5, 102.0), (102.0, 102.1, 101.0, 101.2)]
    touch = (100.6, 100.9, 99.95, 100.8)       # dips into zone, closes back above proximal, bullish
    bars = frame(base + [touch] + flat(5, 100.7))
    bars["dema_95"] = 0.0
    s = SupplyDemandStrategy(synthetic_costs(), SDParams(), SDRules(cost_frac=10.0))
    s.warmup = 0
    orders = [s.on_bar_close(i, bars) for i in range(len(bars))]
    o = [x for x in orders if x][0]
    assert o.direction == "LONG" and o.stop_loss < 100.0 < o.target and o.meta["risk"] > 0


def test_no_lookahead_catchup_and_bias():
    bars = frame(demand_pattern() + flat(4, 103.0))
    s = SupplyDemandStrategy(synthetic_costs())
    s.warmup = 0
    s.on_bar_close(len(bars) - 1, bars)                  # engine may skip bars; tracker catches up
    assert s.tracker.zones
    zs = s.tracker.zones
    assert sd_bias(zs, price=102.5, atr=1.0) > 0 and sd_bias([], 100, 1.0) == 0.0
