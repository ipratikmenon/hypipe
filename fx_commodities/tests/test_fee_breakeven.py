import numpy as np
import pandas as pd
import pytest

from fx_commodities.backtest.fee_breakeven import analyse, breakeven


def _trades(n=400, seed=1):
    r = np.random.default_rng(seed)
    tp = r.random(n) < 0.4
    gross = np.where(tp, 40.0, -38.0) + r.normal(0, 2, n)
    return pd.DataFrame({"t": np.arange(n), "outcome": np.where(tp, 1, -1), "gross_bps": gross})


def test_breakeven_zeroes_net_pnl():
    tr = _trades()
    be = breakeven(tr, taker_bps=5.0)
    g, tp = tr["gross_bps"].to_numpy(), tr["outcome"].to_numpy() == 1
    f = be["maker_bps"]
    net = g - f - np.where(tp, f, 5.0 + 0.5)
    assert net.mean() == pytest.approx(0, abs=1e-9)
    f = be["all_legs_bps"]
    assert (g - 2 * f - 0.5 * (~tp)).mean() == pytest.approx(0, abs=1e-9)


def test_analyse_reports_ci_and_half_years():
    tr = _trades()
    ts = (pd.Timestamp("2024-01-01", tz="UTC").value // 10**6) + np.arange(400) * 86_400_000 // 2
    out = analyse(tr, ts)
    lo, hi = out["gross_ci95"]
    assert lo < out["gross_bps"] < hi and out["half_years"] >= 2
