import json
import warnings
from pathlib import Path

import pytest

from fx_commodities.backtest.common import synthetic_bars, synthetic_costs
from fx_commodities.backtest.grid import cells, load_grid, run_grid, spec_hash
from fx_commodities.config import load_settings

warnings.filterwarnings("ignore")
SPEC = Path("evolve/grids/G-001.json")


def test_registered_spec_is_consistent():
    spec = load_grid(SPEC)
    cs = cells(spec)
    assert len(cs) == 6 and len({c["cell_id"] for c in cs}) == 6
    assert {c["bar_minutes"] for c in cs} == {5, 15, 30}
    assert spec_hash(spec) == spec_hash(json.loads(SPEC.read_text()))


def test_bad_n_cells_rejected(tmp_path):
    spec = json.loads(SPEC.read_text())
    spec["n_cells"] = 7
    p = tmp_path / "g.json"
    p.write_text(json.dumps(spec))
    with pytest.raises(ValueError):
        load_grid(p)


def test_run_grid_counts_all_trials_and_applies_rule(tmp_path):
    spec = {"id": "G-T", "symbols": ["SYN"], "n_cells": 2,
            "axes": {"bar_minutes": [5], "geometry": {"A": {"pt": 0.8, "sl": 1.6, "max_hold": 60},
                                                      "B": {"pt": 1.5, "sl": 1.5, "max_hold": 60}}},
            "fixed": {"train_days": 40, "test_days": 10}}
    bars = synthetic_bars(288 * 70, seed=0)
    ledger = tmp_path / "t.json"
    ledger.write_text(json.dumps({"trials": [], "count": 5}))
    rep = run_grid(spec, load_settings(), lambda s, m: bars, lambda s, b: synthetic_costs(),
                   ledger_path=ledger, record=True)
    assert rep["n_trials_total"] == 7                       # 5 prior + 2 cells
    assert json.loads(ledger.read_text())["count"] == 7
    assert len(rep["cells"]) == 2 and rep["verdict"] in ("CANDIDATE", "NULL")
    for c in rep["cells"]:
        assert c["pooled"]["n_trials"] == 7
        assert c["qualifies"] == (c["pooled"]["pass_all"] and c["pooled"]["dsr"] >= 0.5)
    assert (rep["selected"] is None) == (rep["verdict"] == "NULL")
