import json
import warnings

import numpy as np
import pytest

from fx_commodities.backtest.common import synthetic_bars, synthetic_costs
from fx_commodities.backtest.run_baseline import run_baseline
from fx_commodities.backtest.walkforward import (evaluate_gates, walkforward,
                                                 write_report)
from fx_commodities.config import load_settings

warnings.filterwarnings("ignore")
CFG = load_settings()
FAST = dict(train_days=20, test_days=5, bars_per_day=100, min_events=40,
            params={"n_estimators": 60, "min_child_samples": 50})


@pytest.fixture(scope="module")
def good():
    return walkforward(synthetic_bars(100 * 60, seed=1), CFG, synthetic_costs(), "SYN", **FAST)


def test_profitable_synthetic_passes_all_gates(good):
    a = good["aggregate"]
    assert good["n_windows_run"] >= 6
    assert a["n_trades"] > 50 and a["pass_all"], a
    assert a["psr"] >= 0.95 and a["profit_factor_after_costs"] >= 1.1


def test_random_walk_fails(tmp_path):
    rep = walkforward(synthetic_bars(100 * 60, seed=2, drift_sd=0.0), CFG, synthetic_costs(),
                      "RND", **FAST)
    assert not rep["aggregate"]["pass_all"]


def test_report_fields_and_files(good, tmp_path):
    for k in ("symbol", "windows", "aggregate", "baseline_dema_pf", "params_frozen"):
        assert k in good
    w = next(w for w in good["windows"] if "skipped" not in w)
    assert {"d", "q_hat", "ece", "n_trades"} <= set(w)
    p = write_report(good, tmp_path)
    assert json.loads(p.read_text())["aggregate"]["gates"]
    assert (tmp_path / "walkforward_SYN.png").exists()


def test_trial_ledger_increments_and_deflates(tmp_path):
    ledger = tmp_path / "trials.json"
    kw = dict(FAST, ledger_path=ledger, record=True)
    b = synthetic_bars(100 * 40, seed=3)
    r1 = walkforward(b, CFG, synthetic_costs(), "L", **kw)
    r2 = walkforward(b, CFG, synthetic_costs(), "L", **kw)
    assert json.loads(ledger.read_text())["count"] == 2
    assert r1["aggregate"]["n_trials"] == 1 and r2["aggregate"]["n_trials"] == 2


def test_evaluate_gates_edge_cases():
    assert evaluate_gates(np.array([1.0]), CFG)["pass_all"] is False
    losing = evaluate_gates(np.array([-1.0, 2.0, -3.0, -1.0] * 20), CFG)
    assert not losing["gates"]["pf>=1.1"]


def test_run_baseline_smoke():
    b = synthetic_bars(100 * 20, seed=4)
    rep = run_baseline(b, CFG, synthetic_costs(), confirmed=True)
    assert rep["dema_baseline"]["n_trades"] > 0
    assert "confirmation_study" in rep and "zone_confirmed" in rep


def test_run_universe_drops_unprofitable_and_pools(tmp_path):
    from fx_commodities.backtest.walkforward import run_universe, write_universe
    sb = {"GOOD": synthetic_bars(100 * 60, seed=1),
          "RND": synthetic_bars(100 * 60, seed=2, drift_sd=0.0)}
    cm = {k: synthetic_costs() for k in sb}
    ledger = tmp_path / "t.json"
    rep = run_universe(sb, CFG, cm, ledger_path=ledger, record=True, **FAST)
    assert set(rep["per_symbol"]) == {"GOOD", "RND"}
    assert "GOOD" in rep["live_universe"]["profitable_symbols"]
    assert "RND" in rep["live_universe"]["dropped_pf_below_1"]
    assert json.loads(ledger.read_text())["count"] == 1      # one trial per universe run
    p = write_universe(rep, tmp_path / "out")
    assert json.loads(p.read_text())["profitable_symbols"] == rep["live_universe"]["profitable_symbols"]
    assert (tmp_path / "out" / "walkforward_POOLED.json").exists()
    assert (tmp_path / "out" / "walkforward_GOOD.json").exists()


def test_windows_report_hmm_and_har_status(good):
    w = next(w for w in good["windows"] if "skipped" not in w)
    assert w["hmm_ok"] and "crisis_frac_test" in w and "har_ok" in w
