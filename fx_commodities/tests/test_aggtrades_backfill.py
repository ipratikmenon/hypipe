import hashlib
import io
import zipfile
from datetime import date

from fx_commodities.data import backfill_aggtrades as bf
from fx_commodities.data.store import Store

CSV = (b"agg_trade_id,price,quantity,first_trade_id,last_trade_id,transact_time,is_buyer_maker\n"
       b"1,100.5,0.2,1,1,1700000000000,true\n2,100.6,0.3,2,3,1700000001000,false\n")


def test_csv_to_ticks_side_and_headerless():
    t = bf.csv_to_ticks(CSV, "BTCUSDT-PERP").to_pandas()
    assert t["side"].tolist() == [-1, 1] and t["last"].tolist() == [100.5, 100.6]
    assert (t["bid"] == t["ask"]).all() and t["volume"].tolist() == [0.2, 0.3]
    t2 = bf.csv_to_ticks(CSV.split(b"\n", 1)[1], "K").to_pandas()      # no header
    assert len(t2) == 2


def test_sha256_check(tmp_path):
    p = tmp_path / "a.zip"
    p.write_bytes(b"hello")
    good = hashlib.sha256(b"hello").hexdigest() + "  a.zip"
    assert bf.sha256_ok(p, good) and not bf.sha256_ok(p, "0" * 64 + "  a.zip")


def test_backfill_day_idempotent_and_readable(tmp_path, monkeypatch):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("x.csv", CSV)
    zbytes = buf.getvalue()

    def fake_download(url, dest):
        dest.write_bytes(zbytes)
        return True

    class R:
        text = hashlib.sha256(zbytes).hexdigest() + "  x"
        def raise_for_status(self): pass

    monkeypatch.setattr(bf, "_download", fake_download)
    monkeypatch.setattr(bf.requests, "get", lambda *a, **k: R())
    work = tmp_path / "w"; work.mkdir()
    day = date(2023, 11, 14)
    assert bf.backfill_day(tmp_path, "BTCUSDT", day, work).startswith("ok:2")
    assert bf.backfill_day(tmp_path, "BTCUSDT", day, work) == "skip"
    df = Store(tmp_path).read_ticks("BTCUSDT-PERP", day, day)
    assert len(df) == 2 and df["side"].tolist() == [-1, 1]
    assert not list(work.iterdir())                      # zip cleaned up
