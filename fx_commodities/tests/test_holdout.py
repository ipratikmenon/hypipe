import json
import warnings
from pathlib import Path

import pytest

from fx_commodities.backtest.common import synthetic_bars, synthetic_costs
from fx_commodities.backtest.grid import cells, load_grid, spec_hash
from fx_commodities.backtest.holdout import HoldoutRefused, check_allowed, run_holdout
from fx_commodities.backtest.walkforward import FEATURE_SETS, cross_asset_features
from fx_commodities.config import load_settings

warnings.filterwarnings("ignore")
SPEC = load_grid(Path("evolve/grids/G-002.json"))


def test_g002_spec_cells_and_ranges():
    cs = cells(SPEC)
    assert len(cs) == 6 and {c["feature_set"] for c in cs} == {"F0", "F1", "F2"}
    assert cs[0]["cell_id"].startswith("G-002/F0/")
    assert SPEC["data_range"]["end"] < SPEC["holdout_range"]["start"]


def _dev(verdict="CANDIDATE", selected="G-002/F1/B@15m"):
    return {"grid": "G-002", "spec_hash": spec_hash(SPEC), "verdict": verdict, "selected": selected}


def test_holdout_refuses_without_candidate_or_on_hash_mismatch(tmp_path):
    led = tmp_path / "t.json"
    with pytest.raises(HoldoutRefused):
        check_allowed(SPEC, _dev("NULL", None), led)
    with pytest.raises(HoldoutRefused):
        check_allowed(SPEC, {**_dev(), "spec_hash": "deadbeef"}, led)
    assert check_allowed(SPEC, _dev(), led)["cell_id"] == "G-002/F1/B@15m"


def test_holdout_runs_once_only(tmp_path):
    led = tmp_path / "t.json"
    bars = synthetic_bars(288 * 70, seed=0)
    spec = {**SPEC, "symbols": ["SYN"], "fixed": {**SPEC["fixed"], "train_days": 40, "test_days": 10}}
    spec["n_cells"] = 6
    spec["axes"] = {**SPEC["axes"], "bar_minutes": [5, 15, 30]}   # modify BEFORE hashing
    dev = {"grid": "G-002", "spec_hash": spec_hash(spec), "verdict": "CANDIDATE",
           "selected": "G-002/F1/B@30m"}
    r = run_holdout(spec, dev, load_settings(), lambda s, m: bars, lambda s, b: synthetic_costs(), led)
    assert "passed" in r and r["cell"] == "G-002/F1/B@30m"
    assert json.loads(led.read_text())["trials"][-1]["exp_id"].startswith("HOLDOUT/G-002")
    with pytest.raises(HoldoutRefused):
        run_holdout(spec, dev, load_settings(), lambda s, m: bars, lambda s, b: synthetic_costs(), led)


def test_feature_sets_nest_and_cross_asset_is_causal():
    assert set(FEATURE_SETS["F0"]) < set(FEATURE_SETS["F1"]) < set(FEATURE_SETS["F2"])
    a, b = synthetic_bars(500, seed=1), synthetic_bars(500, seed=2)
    full = cross_asset_features({"EURUSD": a, "USDJPY": b})
    part = cross_asset_features({"EURUSD": a.iloc[:300], "USDJPY": b.iloc[:300]})
    import numpy as np
    assert np.allclose(full["usd_ret20"].iloc[:300].fillna(0), part["usd_ret20"].fillna(0))
