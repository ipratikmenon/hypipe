from datetime import date

import numpy as np
import pandas as pd
import pytest

from fx_commodities.model import predictor as pr


def _frame(n=6000, seed=0):
    r = np.random.default_rng(seed)
    c = 100 * np.exp(np.cumsum(r.normal(0, 1e-3, n)))
    f = pd.DataFrame({"ts_ms": 1_700_000_000_000 // 60_000 * 60_000 + np.arange(n) * 60_000,
                      "open": c, "high": c * 1.0005, "low": c * 0.9995, "close": c})
    f["ob_a"], f["fl_b"], f["bm_c"] = r.normal(size=n), r.normal(size=n), r.normal(size=n)
    return f


def _art():
    import lightgbm as lgb
    from sklearn.isotonic import IsotonicRegression
    f = _frame()
    cols = ["ob_a", "fl_b", "bm_c"]
    y = (f["ob_a"] > 0).astype(int)
    m = lgb.LGBMClassifier(n_estimators=20, verbose=-1).fit(f[cols], y)
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(m.predict_proba(f[cols])[:, 1], y)
    mdl = {"booster": m.booster_, "iso": iso, "base_rate": 0.3}
    return {"spec": {"symbol": "BTCUSDT", "horizon": 60, "tp_sigma": 1.0, "sl_sigma": 1.0, "extra": False,
                     "train_end": "2026-07-31", "train_months": 6}, "cols": cols, "models": {1: mdl, -1: mdl}}


def test_group_sums():
    g = pr.group_sums({"ob_a": 0.5, "ob_b": -0.2, "fl_x": 1.0, "xa_eth_ret_5": 0.1})
    assert g["order book"] == pytest.approx(0.3) and g["flow"] == 1.0 and g["cross-asset"] == 0.1


def test_holdout_is_refused_before_any_data_is_read(monkeypatch):
    monkeypatch.setattr(pr, "build_frame", lambda *a, **k: pytest.fail("must not read data"))
    ts = int(pd.Timestamp("2026-08-01T00:00", tz="UTC").timestamp() * 1000)
    with pytest.raises(pr.SealedHoldout):
        pr.predict_at(".", _art(), ts)


def test_training_cannot_reach_holdout():
    with pytest.raises(pr.SealedHoldout):
        pr.train_panel(".", pr.PanelSpec(train_end=date(2026, 8, 1)))


def test_prediction_ignores_future_bars_and_explains(monkeypatch):
    f = _frame()
    art = _art()
    monkeypatch.setattr(pr, "HOLDOUT_START", date(2100, 1, 1))
    ts = int(f["ts_ms"].iloc[4000])
    monkeypatch.setattr(pr, "build_frame", lambda *a, **k: f.copy())
    a = pr.predict_at(".", art, ts)
    g = f.copy()
    g.loc[4001:, ["ob_a", "fl_b", "bm_c", "close", "open", "high", "low"]] *= 3.0     # perturb the future
    monkeypatch.setattr(pr, "build_frame", lambda *a, **k: g.copy())
    b = pr.predict_at(".", art, ts)
    assert a["sides"]["long"]["p_target_first"] == b["sides"]["long"]["p_target_first"]
    assert a["lean"] in ("long", "short") and len(a["sides"]["long"]["top"]) == 3 and a["sides"]["long"]["top"][0]["feature"] == "ob_a"
    assert a["sides"]["long"]["tp"] > a["close"] > a["sides"]["long"]["sl"]
    assert a["sides"]["short"]["tp"] < a["close"] < a["sides"]["short"]["sl"]
    with pytest.raises(KeyError):
        pr.predict_at(".", art, ts + 30_000)                      # not a minute boundary present in cache
