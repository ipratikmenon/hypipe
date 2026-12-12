"""Phase 3 Definition of Done (PHASE3_PLAN Step 15), on synthetic data."""

import sys
import warnings

import numpy as np
import pandas as pd

from fx_commodities.backtest import walkforward as wf
from fx_commodities.backtest.common import synthetic_bars
from fx_commodities.config import load_settings
from fx_commodities.model.har import oos_r2_vs_random_walk
from fx_commodities.model.labeling import label_stats, triple_barrier_labels

warnings.filterwarnings("ignore")


def test_labels_balanced_sanely():
    b = synthetic_bars(3000, seed=5)
    lab = triple_barrier_labels(b, b["atr"], 0.8, 1.6, 60)
    s = label_stats(lab)
    assert s["n"] > 2500
    assert 0.2 < s["frac_up"] < 0.8 and s["frac_down"] > 0.1


def test_har_beats_random_walk_on_garch_like_rv():
    rng = np.random.default_rng(0)
    n, lv = 600, np.zeros(600)
    for t in range(1, n):                      # persistent log-vol + noise
        lv[t] = 0.95 * lv[t - 1] + rng.normal(0, 0.15)
    rv = pd.Series(np.exp(lv + rng.normal(0, 0.3, n)) * 1e-4,
                   index=pd.date_range("2024-01-01", periods=n, tz="UTC"))
    r = oos_r2_vs_random_walk(rv)
    assert r["r2_har"] > r["r2_rw"]


def test_walkforward_synthetic_cli_end_to_end(tmp_path, monkeypatch, capsys):
    from dataclasses import replace
    cfg = replace(load_settings(), reports_dir=tmp_path)
    monkeypatch.setattr(wf, "load_settings", lambda: cfg)
    monkeypatch.setattr(sys, "argv", ["walkforward", "--synthetic"])
    wf.main()
    out = capsys.readouterr().out
    assert "report:" in out
    import json
    rep = json.loads((tmp_path / "walkforward_SYNTH.json").read_text())
    assert (tmp_path / "walkforward_SYNTH.png").exists()
    assert rep["n_windows_run"] >= 6
    a = rep["aggregate"]
    for k in ("profit_factor_after_costs", "max_dd_frac", "psr", "dsr", "gates", "pass_all"):
        assert k in a
    run = [w for w in rep["windows"] if "skipped" not in w]
    assert np.median([w["ece"] for w in run]) < 0.05      # calibration gate
