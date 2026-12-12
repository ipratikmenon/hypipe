import numpy as np
import pandas as pd
import pytest

from fx_commodities.model.conformal import allow_bet, conformal_quantile, ece, fit_isotonic
from fx_commodities.model.meta import (meta_features, meta_labels, primary_events,
                                       train_meta)
from fx_commodities.model.train import (feature_gain_report, load_model, save_model,
                                        train_primary)


def _xy(n=2000, seed=0):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({"a": rng.normal(size=n), "b": rng.normal(size=n)})
    y = pd.Series((X["a"] + 0.3 * rng.normal(size=n) > 0).astype(int))
    return X, y


def test_train_primary_learns_and_reports(tmp_path):
    X, y = _xy()
    m = train_primary(X, y, np.ones(len(y)), {"n_estimators": 60, "min_child_samples": 20})
    acc = ((m.predict_proba(X)[:, 1] > 0.5) == y).mean()
    assert acc > 0.8
    rep = feature_gain_report(m)
    assert rep.iloc[0]["feature"] == "a" and rep.iloc[0]["alert"]  # dominant -> leak alert
    cal = fit_isotonic(m.predict_proba(X)[:, 1], y)
    save_model(m, cal, {"acc": float(acc)}, tmp_path / "m")
    m2, _, meta = load_model(tmp_path / "m")
    assert meta["acc"] == pytest.approx(acc)
    assert np.allclose(m2.predict_proba(X)[:, 1], m.predict_proba(X)[:, 1])


def _bars(closes, spread=0.1):
    c = np.asarray(closes, float)
    return pd.DataFrame({"close": c, "high": c + spread, "low": c - spread})


def test_primary_events_and_meta_labels_directional():
    # up-trend then down-trend
    closes = list(np.linspace(100, 110, 20)) + list(np.linspace(110, 100, 20))
    bars = _bars(closes)
    atr = pd.Series(1.0, index=bars.index)
    p_up = pd.Series(0.5, index=bars.index)
    p_up.iloc[2], p_up.iloc[25] = 0.9, 0.1
    ev = primary_events(bars, p_up, 0.03, pd.Series(0, index=bars.index))
    assert list(ev["direction"]) == [1, -1] and set(ev["source"]) == {"L1"}
    ml = meta_labels(bars, atr, ev, pt=1.0, sl=2.0, max_hold=8)
    assert list(ml["m"]) == [1.0, 1.0]       # long wins in uptrend, short in downtrend
    wrong = ev.copy()
    wrong["direction"] = [-1, 1]
    assert list(meta_labels(bars, atr, wrong, 1.0, 2.0, 8)["m"]) == [0.0, 0.0]


def test_l0_cross_overrides_and_features():
    bars = _bars(np.linspace(100, 101, 10))
    p_up = pd.Series(0.5, index=bars.index)
    cross = pd.Series(0, index=bars.index)
    cross.iloc[3] = -1
    ev = primary_events(bars, p_up, 0.03, cross)
    assert ev.iloc[0]["source"] == "L0" and ev.iloc[0]["direction"] == -1
    mf = meta_features(pd.DataFrame({"a": 1.0}, index=ev.index), p_up, ev)
    assert {"p_up", "p_conf", "direction", "source_l0"} <= set(mf.columns)


def test_meta_precision_beats_primary_on_events():
    rng = np.random.default_rng(3)
    n = 4000
    X = pd.DataFrame({"ctx": rng.normal(size=n)})
    # primary proposes bets on everything; they only work when ctx > 0
    m = pd.Series((X["ctx"] + 0.2 * rng.normal(size=n) > 0).astype(int))
    base_precision = m.mean()
    mdl = train_meta(X, m, np.ones(n), {"n_estimators": 80})
    p = mdl.predict_proba(X)[:, 1]
    chosen = p > 0.7
    assert chosen.sum() > 100 and m[chosen].mean() > base_precision + 0.2


def test_ece_and_isotonic():
    rng = np.random.default_rng(4)
    p_true = rng.uniform(size=20000)
    y = (rng.uniform(size=20000) < p_true).astype(int)
    assert ece(p_true, y) < 0.05
    over = np.clip(p_true * 0.5 + 0.5, 0, 1)         # overconfident/miscalibrated
    assert ece(over, y) > 0.1
    iso = fit_isotonic(over, y)
    assert ece(iso.predict(over), y) < 0.05


def test_conformal_coverage_on_exchangeable_data():
    """Split-conformal guarantees MARGINAL coverage: the (1-eps) prediction set
    contains the true class for >= 1-eps of fresh exchangeable samples. It does
    NOT bound the error rate among 'allowed' bets (see allow_bet docstring)."""
    rng = np.random.default_rng(5)
    eps = 0.2
    def draw(n):
        p = rng.uniform(0.3, 1.0, n)
        return p, (rng.uniform(size=n) < p).astype(int)
    p_cal, y_cal = draw(5000)
    q = conformal_quantile(p_cal, y_cal, eps)
    p, y = draw(10000)
    alpha = np.where(y == 1, 1 - p, p)
    assert (alpha <= q).mean() >= 1 - eps - 0.02
    assert any(allow_bet(x, q) for x in p) and not allow_bet(0.0, q)
