import numpy as np
import pandas as pd

from fx_commodities.backtest.maker_sim import MakerRules, simulate
from fx_commodities.features.supply_demand import SDParams


def make(n15_prefix, tail_1m):
    """15m flat series + demand pattern, with a custom 1m tail after the zone forms."""
    rows15 = [(100, 100.2, 99.8, 100)] * 10 + [(100, 100.3, 99.8, 100.1), (100.1, 100.4, 99.9, 100.2),
                                               (100.2, 102.4, 100.1, 102.3)]
    b = pd.DataFrame(rows15, columns=["open", "high", "low", "close"])
    b["atr"] = 1.0
    b["ts_open_ms"] = np.arange(len(b)) * 900_000
    b["ts_close_ms"] = b["ts_open_ms"] + 900_000
    t0 = int(b["ts_close_ms"].iloc[-1])
    ts = t0 + np.arange(len(tail_1m)) * 60_000
    m = pd.DataFrame(tail_1m, columns=["open", "high", "low", "close"])
    m.insert(0, "ts_ms", ts)
    return b, m


R = MakerRules(tp_r=2.0, tick=0.1, max_hold_bars=4)
SD = SDParams()


def test_limit_needs_trade_through_and_tp_is_maker():
    # zone proximal = 100.2, distal = 99.8, SL = 99.7, risk = 0.5, TP = 101.2
    b, m = make(None, [(102, 102.2, 100.2, 101)] + [(101, 101.1, 100.0, 100.5),   # low 100.0 <= 100.1 -> fill
                                                     (100.5, 101.5, 100.4, 101.4)])  # next bar: high >= 101.3 -> TP
    t = simulate(b, m, SD, R)
    assert len(t) == 1 and t.iloc[0]["reason"] == "TP" and t.iloc[0]["wait_min"] == 1
    assert abs(t.iloc[0]["R_gross"] - 2.0) < 1e-9
    assert t.iloc[0]["R_maker"] > t.iloc[0]["R_taker"]          # maker beats taker pricing


def test_touch_without_trading_through_does_not_fill():
    b, m = make(None, [(102, 102.2, 100.15, 101), (101, 101.4, 100.15, 101.3)] * 3)
    assert simulate(b, m, SD, R).empty                           # low 100.15 > 100.2 - 0.1


def test_same_bar_stop_and_target_is_stop_and_stop_is_taker():
    b, m = make(None, [(102, 102.2, 101.0, 101.5), (101.5, 101.6, 100.0, 100.5),
                       (100.5, 101.6, 99.6, 100.0)])             # fill bar ok; next bar hits both SL & TP
    t = simulate(b, m, SD, R)
    assert t.iloc[0]["reason"] == "SL" and t.iloc[0]["R_gross"] < -1.0   # slipped a tick through SL


def test_bar_through_whole_zone_is_fill_then_stop_not_a_skip():
    b, m = make(None, [(102, 102.2, 99.0, 99.2)])               # trades through entry AND stop in one bar
    t = simulate(b, m, SD, R)
    assert len(t) == 1 and t.iloc[0]["reason"] == "SL" and t.iloc[0]["R_gross"] < -1.0


def test_target_cannot_hit_on_the_fill_bar():
    b, m = make(None, [(102, 102.2, 101.0, 101.5), (101.5, 101.6, 100.0, 101.5), (101.5, 101.35, 101.0, 101.2)])
    t = simulate(b, m, SD, R)       # fill bar high 101.6 >= TP 101.3 would be an optimistic same-bar win
    assert t.iloc[0]["reason"] == "TP" and t.iloc[0]["ts_exit_ms"] > t.iloc[0]["ts_entry_ms"]
