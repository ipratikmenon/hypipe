import numpy as np
import pandas as pd
import pytest
from datetime import datetime, timezone
from types import SimpleNamespace

from fx_commodities.broker.base import SymbolSpec
from fx_commodities.config import Settings as Config
from fx_commodities.execution.risk import kelly_fraction, size
from fx_commodities.features.calendar import in_blackout, load_events
from fx_commodities.model.drift import DriftMonitor, psi
from fx_commodities.model.ensemble import breakeven_p, decide
from fx_commodities.model.kalman import kalman_trend

SPEC = SymbolSpec("EURUSD", 5, 1e-5, 1e-5, 1.0, 100000, 0.01, 10, 0.01, 0, 10, 0, 0, 2,
                  ("IOC",), 0)


def test_kalman_velocity_converges_and_causal():
    rng = np.random.default_rng(0)
    y = pd.Series(np.arange(400.0) + rng.normal(0, 0.1, 400))
    out = kalman_trend(y, q=1e-4, r=1e-2)
    assert out["kf_velocity"].iloc[-1] == pytest.approx(1.0, abs=0.1)
    part = kalman_trend(y.iloc[:250], q=1e-4, r=1e-2)
    assert np.allclose(out["kf_level"].iloc[:250], part["kf_level"])


def test_psi_and_monitor():
    rng = np.random.default_rng(1)
    a = rng.normal(size=5000)
    assert psi(a, rng.normal(size=5000)) < 0.05
    assert psi(a, rng.normal(2, 1, 5000)) > 0.25
    train = pd.DataFrame({f"f{i}": rng.normal(size=2000) for i in range(8)})
    mon = DriftMonitor(train, cal_probs=rng.uniform(size=500), eps=0.2)
    same = pd.DataFrame({c: rng.normal(size=500) for c in train})
    assert mon.evaluate(same)["level"] == "OK"
    shifted = same + 3
    assert mon.evaluate(shifted)["level"] == "BLOCK"
    r = mon.evaluate(same, allowed_outcomes=[0] * 50)
    assert r["level"] == "BLOCK"


def test_calendar(tmp_path):
    f = tmp_path / "cal.json"
    f.write_text('[{"ts_utc":"2026-07-03T12:30:00Z","currencies":["USD"],"title":"NFP"}]')
    ev = load_events(f)
    t = datetime(2026, 7, 3, 12, 20, tzinfo=timezone.utc)
    assert in_blackout(ev, "EURUSD", t, 15) and not in_blackout(ev, "EURUSD", t, 5)
    assert not in_blackout([], "EURUSD", t, 15)


def test_kelly_and_size():
    cfg = Config()
    assert kelly_fraction(0.5, 0.8, 1.6) < 0          # below breakeven 2/3
    assert kelly_fraction(0.8, 0.8, 1.6) > 0
    assert size(0.5, SPEC, cfg, 0.001)[0] == 0.0
    lots, f, rf = size(0.9, SPEC, cfg, 0.001)
    assert 0 < lots <= cfg.max_lots and rf <= cfg.risk_per_trade_pct / 100


def _row(**kw):
    r = dict(p_crisis=0.1, adx=25, hurst=0.6, spread_z=0.0, spread_pct=0.01,
             spread_atr=0.02, ofi_zscore=1.0, cvd_slope=1.0, pdelta_slope=1.0,
             updown_ratio=1.5, vr_10=1.0)
    r.update(kw)
    return r


def _go(row=None, p_up=0.7, p_hat=0.85, q=0.3, **kw):
    kw.setdefault("price", 1.1)
    kw.setdefault("atr", 0.001)
    return decide(row or _row(), p_up, p_hat, q, SPEC, Config(), **kw)


def test_decide_trade_and_digest():
    d = _go()
    assert d.action == "BUY" and d.lots > 0 and d.reason == "trade"
    assert d.sl < 1.1 < d.tp
    assert {"p_hat", "p_star", "edge", "kelly_f", "conformal_q", "p_crisis"} <= set(d.digest)
    assert breakeven_p(0.8, 1.6, 0.0) == pytest.approx(2 / 3)
    s = _go(p_up=0.2, row=_row(ofi_zscore=-1, cvd_slope=-1))
    assert s.action == "SELL" and s.sl > 1.1 > s.tp


@pytest.mark.parametrize("kw,reason", [
    (dict(row=_row(p_crisis=0.8)), "crisis"),
    (dict(row=_row(adx=10, hurst=0.51)), "regime_guard_chop"),
    (dict(row=_row(spread_pct=0.5)), "regime_guard_spread"),
    (dict(row=_row(spread_z=4)), "regime_guard_spread_blowout"),
    (dict(row=_row(ofi_zscore=-1)), "orderflow_disagrees"),
    (dict(calendar_blocked=True), "news_blackout"),
    (dict(trades_today=99), "max_trades_per_day"),
    (dict(minutes_since_open=1), "regime_guard_session_open"),
    (dict(p_hat=0.6), "edge_margin"),
    (dict(q=0.1), "conformal_abstain"),
    (dict(p_up=0.5), "no_event"),
])
def test_each_gate_blocks(kw, reason):
    d = _go(**kw)
    assert d.action == "HOLD" and d.reason == reason


def test_t0_gate_and_l0_only_path():
    t0 = _go(row=_row(pdelta_slope=-1), tier="T0")
    assert t0.reason == "orderflow_disagrees"
    d = decide(_row(), 0.5, None, 0.0, SPEC, Config(), l0_dir=1, l0_hit_rate=0.85,
               price=1.1, atr=0.001)
    assert d.action == "BUY" and d.digest["source"] == "L0"
    big = _go()
    assert d.lots <= big.lots


def test_zone_conflict_and_stop():
    z = SimpleNamespace(direction="SHORT", stop_loss=1.2)
    assert _go(zone_signal=z).reason == "zone_direction_conflict"
    z2 = SimpleNamespace(direction="LONG", stop_loss=1.05)
    assert _go(zone_signal=z2).sl == 1.05
