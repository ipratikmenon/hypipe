import numpy as np
import pandas as pd
import pytest

from fx_commodities.backtest.common import synthetic_bars
from fx_commodities.chart_data import (build_chart_payload, cvd_proxy, session_levels,
                                       volume_profile, vwap_bands)


def _bars(n=900):
    return synthetic_bars(n, seed=3)


def test_vwap_resets_daily_and_bands_ordered():
    b = _bars()
    v = vwap_bands(b)
    first_of_day = b.groupby(b["ts_utc"].dt.strftime("%Y-%m-%d")).head(1).index
    tp = (b["high"] + b["low"] + b["close"]) / 3
    assert v["vwap"].loc[first_of_day[1]] == pytest.approx(tp.loc[first_of_day[1]])
    assert (v["up2"] >= v["up1"]).all() and (v["dn2"] <= v["dn1"]).all()
    assert (v["up1"] >= v["vwap"] - 1e-9).all()


def test_vwap_is_causal():
    b = _bars()
    full = vwap_bands(b)["vwap"].iloc[:400]
    part = vwap_bands(b.iloc[:400])["vwap"]
    assert np.allclose(full, part)


def test_session_levels_use_previous_day_only():
    b = _bars()
    lv = session_levels(b)
    days = b["ts_utc"].dt.strftime("%Y-%m-%d")
    d1 = days.unique()[1]
    prev = b[days == days.unique()[0]]
    row = lv[days == d1].iloc[0]
    assert row["pdh"] == prev["high"].max() and row["pdl"] == prev["low"].min()
    assert lv[days == days.unique()[0]]["pdh"].isna().all()


def test_cvd_proxy_sign_and_reset():
    df = pd.DataFrame({"open": [1, 1], "high": [2, 2], "low": [0, 0], "close": [2, 0],
                       "tick_volume": [10, 10],
                       "ts_utc": pd.to_datetime(["2026-01-01 10:00", "2026-01-01 10:05"], utc=True)})
    c = cvd_proxy(df)
    assert c["delta"].iloc[0] == pytest.approx(10) and c["delta"].iloc[1] == pytest.approx(-10)
    assert c["cvd"].iloc[1] == pytest.approx(0)


def test_volume_profile_conserves_volume_and_finds_poc():
    df = pd.DataFrame({"open": [10, 10, 10], "high": [11, 11, 20], "low": [9, 9, 10],
                       "close": [10.5, 10.5, 15], "tick_volume": [100, 100, 10]})
    p = volume_profile(df, bins=22)
    assert sum(p["volume"]) == pytest.approx(210)
    assert 9 <= p["poc"] <= 11 and p["val"] <= p["poc"] <= p["vah"]
    assert volume_profile(df.iloc[0:0])["poc"] is None


def test_payload_is_json_safe_and_labels_proxies():
    import json
    b = _bars(400)
    p = build_chart_payload(b, "SYN", 5)
    s = json.dumps(p)                       # no NaN leaking into JSON
    assert "NaN" not in s and len(p["t"]) == 400 and p["proxies"] == ["delta", "cvd"]
    assert len(p["overlays"]["vwap"]) == 400
