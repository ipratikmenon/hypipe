from datetime import date
from unittest.mock import patch

import pandas as pd
import pytest

from fx_commodities.backtest.common import costs_for, spec_for
from fx_commodities.data import backfill_dukascopy as bd
from fx_commodities.data.store import Store

BID = "timestamp,open,high,low,close,volume\n1751961600000,1.1000,1.1004,1.0998,1.1002,12.5\n1751961660000,1.1002,1.1003,1.1001,1.1001,3.0\n"
ASK = "timestamp,open,high,low,close,volume\n1751961600000,1.1001,1.1005,1.0999,1.1003,12.5\n1751961660000,1.1003,1.1004,1.1002,1.1002,3.0\n"


def _csv(tmp_path, name, text):
    p = tmp_path / name
    p.write_text(text)
    return p


def test_parse_and_merge_mid_and_spread(tmp_path):
    bid = bd.parse_csv(_csv(tmp_path, "b.csv", BID))
    ask = bd.parse_csv(_csv(tmp_path, "a.csv", ASK))
    assert bid["ts"].iloc[0] == 1751961600            # ms -> s
    m = bd.merge_bid_ask(bid, ask, 1e-5)
    assert m["close"].iloc[0] == pytest.approx(1.10025)
    assert list(m["spread_points"]) == [10, 10] and m["tick_volume"].iloc[0] == 12500


def test_crossed_quotes_dropped(tmp_path):
    bad = ASK.replace("1.1003,12.5", "1.0990,12.5")    # ask close < bid close
    m = bd.merge_bid_ask(bd.parse_csv(_csv(tmp_path, "b.csv", BID)),
                         bd.parse_csv(_csv(tmp_path, "a.csv", bad)), 1e-5)
    assert len(m) == 1


def test_iso_timestamps_parse(tmp_path):
    t = BID.replace("1751961600000", "2025-07-08T08:00:00Z").replace("1751961660000", "2025-07-08T08:01:00Z")
    assert bd.parse_csv(_csv(tmp_path, "iso.csv", t))["ts"].iloc[0] == 1751961600


def test_backfill_writes_store_and_dedupes(tmp_path):
    files = {"bid": _csv(tmp_path, "bid.csv", BID), "ask": _csv(tmp_path, "ask.csv", ASK)}
    store = Store(tmp_path / "data")
    with patch.object(bd, "run_cli", lambda i, s, e, side, d: files[side]):
        assert bd.backfill(store, "EURUSD", date(2025, 7, 8), date(2025, 7, 9)) == 2
        assert bd.backfill(store, "EURUSD", date(2025, 7, 8), date(2025, 7, 9)) == 0   # idempotent
    df = store.read_ohlcv("EURUSD", date(2025, 7, 8), date(2025, 7, 8))
    assert len(df) == 2 and df["spread_points"].iloc[0] == 10


def test_unknown_symbol_and_costs():
    with pytest.raises(SystemExit):
        bd.backfill(None, "FOO", date(2025, 1, 1), date(2025, 1, 2))
    c = costs_for("EURUSD", 1.1)
    assert c.point == 1e-5 and c.commission_per_lot_side == 3.5
    assert spec_for(c, "EURUSD").volume_min == 0.01
    assert costs_for("BTCUSD", 60000).commission_per_lot_side == pytest.approx(30.0)


def test_xauusdt_perp_is_mapped_with_crypto_costs():
    from fx_commodities.data.backfill_public import OKX_MAP
    assert OKX_MAP["XAUUSDT"] == "XAU-USDT-SWAP"
    assert costs_for("XAUUSDT", 3700.0).commission_per_lot_side == pytest.approx(3700 * 5 / 1e4)
