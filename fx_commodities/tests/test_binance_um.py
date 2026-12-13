from datetime import date

import pandas as pd

from fx_commodities.data import backfill_binance_um as um

BOOK = b"""timestamp,percentage,depth,notional
2026-12-01 00:00:02,-1.00,10,1
2026-12-01 00:00:02,-0.20,2,1
2026-12-01 00:00:02,0.20,3,1
2026-12-01 00:00:02,1.00,12,1
2026-12-01 00:00:32,-1.00,11,1
2026-12-01 00:00:32,1.00,9,1
"""


def test_book_depth_wide_and_sides():
    w = um.parse_book_depth(BOOK)
    assert list(w["ts_ms"]) == [1796083202000, 1796083232000]
    r0 = w.iloc[0]
    assert r0["bid_1"] == 10 and r0["ask_1"] == 12 and r0["bid_0.2"] == 2 and r0["ask_0.2"] == 3
    assert pd.isna(w.iloc[1]["bid_0.2"])                    # level missing in that snapshot


def test_klines_header_optional_and_taker_volume():
    row = b"1672531200000,16537.5,16538,16534.3,16538,170.576,1672531259999,2820697.4,946,103.782,1716164.8,0\n"
    a = um.parse_klines(b"open_time,open,high,low,close,volume,close_time,quote_volume,count,"
                        b"taker_buy_volume,taker_buy_quote_volume,ignore\n" + row)
    b = um.parse_klines(row)
    assert a.equals(b) and a.iloc[0]["taker_buy_vol"] == 103.782 and a.iloc[0]["n_trades"] == 946


def test_metrics_columns():
    raw = (b"create_time,symbol,sum_open_interest,sum_open_interest_value,count_toptrader_long_short_ratio,"
           b"sum_toptrader_long_short_ratio,count_long_short_ratio,sum_taker_long_short_vol_ratio\n"
           b"2026-12-01 00:00:00,BTCUSDT,105980.04,6315011685.8,3.98,2.10,3.39,0.37\n")
    m = um.parse_metrics(raw)
    assert m.iloc[0]["oi"] == 105980.04 and m.iloc[0]["taker_ls_vol"] == 0.37


def test_stamps_daily_and_monthly():
    assert um.stamps("klines", date(2025, 11, 20), date(2026, 1, 5)) == ["2025-11", "2025-12", "2026-01"]
    assert len(um.stamps("bookDepth", date(2026, 1, 30), date(2026, 2, 2))) == 4
