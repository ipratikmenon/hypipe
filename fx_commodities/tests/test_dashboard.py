import json
from dataclasses import replace

import pytest
from fastapi.testclient import TestClient

from common.journal import Journal
from fx_commodities.config import load_settings
from fx_commodities.dashboard import create_app


@pytest.fixture
def client(tmp_path):
    cfg = replace(load_settings(), journal_path=tmp_path / "j.db",
                  reports_dir=tmp_path / "rep", data_root=tmp_path / "data")
    (tmp_path / "rep").mkdir()
    (tmp_path / "rep" / "walkforward_X.json").write_text(json.dumps({"aggregate": {"pass_all": False}}))
    (tmp_path / "rep" / "trials.json").write_text(json.dumps({"trials": [], "count": 7}))
    (tmp_path / "rep" / "broken.json").write_text("{not json")
    j = Journal(cfg.journal_path)
    j.log_event("INFO", "signal", symbol="EURUSD", p_hat=0.8)
    j.set_halt("2000-01-01", "test")
    j.close()
    return TestClient(create_app(cfg))


def test_index_served(client):
    r = client.get("/")
    assert r.status_code == 200 and "control room" in r.text.lower()


def test_state_assembles_journal_and_reports(client):
    st = client.get("/api/state").json()
    assert st["signals"][0]["p_hat"] == 0.8
    assert st["reports"]["walkforward_X"]["aggregate"]["pass_all"] is False
    assert "broken" not in st["reports"] and st["trial_count"] == 7
    assert st["open_positions"] == []


def test_state_without_journal(tmp_path):
    cfg = replace(load_settings(), journal_path=tmp_path / "none.db",
                  reports_dir=tmp_path / "nope")
    st = TestClient(create_app(cfg)).get("/api/state").json()
    assert st["journal"] is None and st["reports"] == {}


def test_ohlcv_validation_and_empty(client):
    assert client.get("/api/ohlcv", params={"symbol": "FOO"}).status_code == 404
    assert client.get("/api/ohlcv", params={"symbol": "EURUSD", "to": "bad"}).status_code == 400
    assert client.get("/api/ohlcv", params={"symbol": "EURUSD"}).json()["candles"] == []


def test_ohlcv_returns_candles():
    from fx_commodities.data.store import Store
    cfg = replace(load_settings(), data_root=__import__("pathlib").Path("fx_commodities/starter_data"))
    r = TestClient(create_app(cfg)).get("/api/ohlcv", params={"symbol": "BTCUSD", "frm": "2026-07-09", "to": "2026-07-10"}).json()
    assert len(r["candles"]) > 100 and {"time", "open", "close"} <= set(r["candles"][0])
