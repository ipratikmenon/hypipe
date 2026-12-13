import json
from datetime import date

import pandas as pd

from fx_commodities import paper_forward as pf
from fx_commodities.data import backfill_binance_um as bu

SPEC = json.load(open("evolve/grids/G-014.json", encoding="utf-8"))


def _res(n, maker, ci_lo=1.0, through="2026-12-20"):
    return {"through": through, "thresholds": {"0.5": {"trades": n, "maker_bps": maker, "gross_ci95": [ci_lo, 9.0]}}}


def test_verdict_rules():
    assert pf.verdict(SPEC, _res(10, -50))["state"] == "RUNNING"          # too few trades to stop
    assert pf.verdict(SPEC, _res(60, -5.1))["state"] == "STOP"
    assert pf.verdict(SPEC, _res(60, -4.9))["state"] == "RUNNING"
    assert pf.verdict(SPEC, _res(150, 1.0, ci_lo=0.5))["state"] == "CANDIDATE"
    assert pf.verdict(SPEC, _res(150, 1.0, ci_lo=-0.5))["state"] == "RUNNING"   # CI must exclude zero
    assert pf.verdict(SPEC, _res(10, 0.0, through="2027-06-12"))["state"] == "EXPIRED"


def test_signal_log_is_append_only_and_flags_drift(tmp_path):
    log = tmp_path / "s.jsonl"
    t = {"ts_ms": 1, "dir": 1, "p": 0.6}
    assert pf.append_signals(log, {"trades": [t]}, "a") == []
    assert pf.append_signals(log, {"trades": [t, {"ts_ms": 2, "dir": -1, "p": 0.55}]}, "b") == []
    assert len(log.read_text().splitlines()) == 2                       # old line not rewritten
    drift = pf.append_signals(log, {"trades": [{**t, "p": 0.7}]}, "c")
    assert drift and drift[0]["stored"] == 0.6 and len(log.read_text().splitlines()) == 2


def test_panel_spec_matches_spec_and_is_frozen_name():
    ps = pf.panel_spec(SPEC)
    assert ps.horizon == 240 and ps.tag == "fwd" and ps.name.endswith("_fwd") and ps.train_end == date(2026, 11, 30)


def test_read_cache_merges_daily_files_for_open_month(tmp_path):
    def put(stamp, ts):
        p = bu.cache_path(tmp_path, "klines", "X", stamp)
        p.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"ts_ms": ts, "close": 1.0}).to_parquet(p)
    day = int(pd.Timestamp("2026-12-12", tz="UTC").timestamp() * 1000)
    put("2026-12-12", [day, day + 60_000])
    put("2026-12-13", [day + 86_400_000])
    got = bu.read_cache(tmp_path, "klines", "X", date(2026, 12, 12), date(2026, 12, 13))
    assert len(got) == 3 and got["ts_ms"].is_monotonic_increasing
    assert len(bu.read_cache(tmp_path, "klines", "X", date(2026, 12, 12), date(2026, 12, 12))) == 2
