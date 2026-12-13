import warnings
from datetime import date

import numpy as np
import pandas as pd
import pytest

from fx_commodities.backtest.common import load_flow_bars, synthetic_bars
from fx_commodities.backtest.walkforward import (FEATURE_SETS, add_flow_features,
                                                 walkforward)
from fx_commodities.config import load_settings
from fx_commodities.backtest.common import synthetic_costs
from fx_commodities.data import orderflow_bars as ob

warnings.filterwarnings("ignore")


def _ticks(n=3000, seed=0, day_ms=1_700_006_400_000):
    r = np.random.default_rng(seed)
    return pd.DataFrame({"ts_ms": day_ms + np.sort(r.integers(0, 3_600_000, n)),
                         "last": 100 + r.normal(0, 0.1, n).cumsum(),
                         "volume": r.exponential(1.0, n),
                         "side": r.choice([-1, 1, 0], n, p=[0.45, 0.45, 0.1])})


def test_flow_bars_identities():
    t = _ticks()
    b = ob.flow_bars_1m(t, big_threshold=2.0)
    tr = t[t.side != 0]
    assert np.isclose(b["buy_vol"].sum() + b["sell_vol"].sum(), tr["volume"].sum())
    assert np.isclose(b["buy_vol"].sum(), tr.loc[tr.side > 0, "volume"].sum())
    assert (b["big_buy"] <= b["buy_vol"] + 1e-12).all()
    assert b["n_trades"].sum() == len(tr) and (b["high"] >= b["low"]).all()


def test_big_threshold_is_prior_day_only(tmp_path):
    for d, seed in ((date(2023, 11, 14), 1), (date(2023, 11, 15), 2)):
        t = _ticks(5000, seed, int(pd.Timestamp(d, tz="UTC").timestamp() * 1000))
        out = tmp_path / "ticks" / "symbol=K" / f"date={d}"
        out.mkdir(parents=True)
        t.assign(symbol_key="K", bid=t["last"], ask=t["last"]).to_parquet(out / "part-a.parquet")
    ob.build_day(tmp_path, "K", date(2023, 11, 14))
    ob.build_day(tmp_path, "K", date(2023, 11, 15))
    d1 = ob.read_flow_1m(tmp_path, "K", date(2023, 11, 14), date(2023, 11, 14))
    d2 = ob.read_flow_1m(tmp_path, "K", date(2023, 11, 15), date(2023, 11, 15))
    assert d1["big_buy"].sum() == 0 and d2["big_buy"].sum() > 0     # day 1 has no prior day
    assert ob.build_day(tmp_path, "K", date(2023, 11, 14)) == -1    # cached, idempotent
    fb = load_flow_bars(tmp_path, "K", 15, date(2023, 11, 14), date(2023, 11, 15))
    assert {"buy_vol", "atr", "dema_10"} <= set(fb.columns)


def _flow_frame(n=600, seed=0):
    r = np.random.default_rng(seed)
    b = synthetic_bars(n, seed=seed)
    v = r.exponential(10, n)
    b["buy_vol"], b["sell_vol"] = v * r.uniform(0.2, 0.8, n), v * r.uniform(0.2, 0.8, n)
    b["volume"] = b["buy_vol"] + b["sell_vol"]
    b["n_trades"] = r.integers(5, 50, n)
    b["big_buy"], b["big_sell"] = b["buy_vol"] * 0.1, b["sell_vol"] * 0.1
    b["ret_1"] = np.log(b["close"] / b["close"].shift(1))
    return b


def test_flow_features_are_causal():
    full = _flow_frame().copy()
    part = full.iloc[:400].copy()
    add_flow_features(full)
    add_flow_features(part)
    cols = FEATURE_SETS["O2"][-10:]
    a, b = full[cols].iloc[:400].fillna(0).to_numpy(), part[cols].fillna(0).to_numpy()
    assert np.allclose(a, b)
    assert set(FEATURE_SETS["F0"]) < set(FEATURE_SETS["O1"]) < set(FEATURE_SETS["O2"])


def test_score_from_skips_warmup_windows():
    bars = synthetic_bars(288 * 70, seed=0)
    cfg = load_settings()
    allw = walkforward(bars, cfg, synthetic_costs(), "SYN", train_days=40, test_days=10)
    cut = int(bars["ts_open_ms"].iloc[288 * 50 + 5])
    part = walkforward(bars, cfg, synthetic_costs(), "SYN", train_days=40, test_days=10,
                       score_from_ms=cut)
    assert len(part["windows"]) < len(allw["windows"])
