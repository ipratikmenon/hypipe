from fx_commodities.data.backfill_binance_klines import csv_to_candles, month_range

ROW_MS = b"1504224000000,4261.48,4261.48,4261.48,4261.48,1.77,1504224059999,7.5,3,0.5,2.1,0\n"
ROW_US = b"1751328000000000,100,101,99,100.5,12.7,1751328059999999,1,42,1,1,0\n"


def test_csv_to_candles_handles_ms_and_microseconds():
    a = csv_to_candles(ROW_MS)[0]
    b = csv_to_candles(ROW_US)[0]
    assert a.ts == 1504224000 and a.tick_volume == 3 and a.real_volume == 1
    assert b.ts == 1751328000 and b.high == 101 and b.tick_volume == 42 and b.real_volume == 12


def test_month_range_crosses_year():
    assert list(month_range("2025-11", "2026-02")) == ["2025-11", "2025-12", "2026-01", "2026-02"]
