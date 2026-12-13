import numpy as np
import pandas as pd

from fx_commodities.model import book_frame as bf


def synth(n=3000, seed=0):
    r = np.random.default_rng(seed)
    c = 100 * np.exp(np.cumsum(r.normal(0, 5e-4, n)))
    o = np.r_[c[0], c[:-1]]
    f = pd.DataFrame({"ts_ms": np.arange(n) * 60_000 + 1_700_000_000_000, "open": o,
                      "high": np.maximum(o, c) * 1.0003, "low": np.minimum(o, c) * 0.9997, "close": c,
                      "volume": r.exponential(10, n)})
    f["taker_buy_vol"] = f["volume"] * r.uniform(0.3, 0.7, n)
    f["ts_close_ms"] = f["ts_ms"] + 60_000
    for p in ("0.2", "1", "2", "5"):
        f[f"bid_{p}"] = r.exponential(10, n) * float(p)
        f[f"ask_{p}"] = r.exponential(10, n) * float(p)
    for k in ("taker_ls_vol", "top_ls_positions", "ls_accounts", "oi"):
        f[k] = r.uniform(0.5, 2, n)
    return f


def _features(f):
    f = f.copy()
    bf.book_features(f)
    bf.flow_features(f)
    bf.bigmove_features(f)
    return f


def test_features_are_causal():
    full = synth()
    a = _features(full)
    b = _features(full.iloc[:2000])
    cols = bf.feature_cols(a)
    assert len(cols) > 25
    x, y = a[cols].iloc[:2000].to_numpy(), b[cols].to_numpy()
    assert np.allclose(np.nan_to_num(x), np.nan_to_num(y))


def test_asof_join_never_uses_a_later_snapshot():
    left = pd.DataFrame({"ts_close_ms": [60_000, 120_000, 180_000]})
    right = pd.DataFrame({"ts_ms": [30_000, 119_999, 120_001], "v": [1, 2, 3]})
    out = bf._asof(left, right)
    # the 120_000 close must NOT see the 120_001 snapshot; the 180_000 close may
    assert out["v"].tolist() == [1, 2, 3]


def test_barrier_labels_tp_sl_and_tie_goes_to_stop():
    f = synth(2000, 1)
    lab = bf.barrier_labels(f, 15, tp_sigma=0.3, sl_sigma=1.0, direction=1)
    v = lab[lab["valid"]]
    assert v["outcome"].isin([-1, 0, 1]).all() and (v["tp"] > v["entry"]).all() and (v["sl"] < v["entry"]).all()
    assert (v["outcome"] == 1).mean() > (v["outcome"] == -1).mean()      # small target hits more often
    # construct a same-minute tie: next bar spans both barriers
    g = f.copy()
    i = 1800
    e = g.at[i + 1, "open"]
    g.loc[i + 1, ["high", "low"]] = [e * 1.2, e * 0.8]
    t = bf.barrier_labels(g, 15, 0.3, 1.0, 1)
    assert t.at[i, "outcome"] == -1 and t.at[i, "exit_k"] == 1


def test_short_labels_mirror():
    f = synth(2000, 2)
    lab = bf.barrier_labels(f, 15, 1.0, 1.0, -1)
    v = lab[lab["valid"]]
    assert (v["tp"] < v["entry"]).all() and (v["sl"] > v["entry"]).all()


def test_cross_asset_and_funding_features_are_causal():
    import numpy as np
    import pandas as pd
    from fx_commodities.model.book_frame import cross_asset_features, funding_features

    rng = np.random.default_rng(3)
    n = 3000
    ts = np.arange(n) * 60_000

    def klines(seed):
        r = np.random.default_rng(seed)
        c = 100 * np.exp(np.cumsum(r.normal(0, 1e-3, n)))
        v = r.uniform(1, 2, n)
        return pd.DataFrame({"ts_ms": ts, "close": c, "volume": v, "taker_buy_vol": v * r.uniform(0.3, 0.7, n)})

    own, peer = klines(1), klines(2)

    def frame(peer_df, prem):
        f = own.copy()
        f["premium"] = prem
        f["funding"] = 1e-4
        cross_asset_features(f, {"eth": peer_df})
        funding_features(f)
        return f

    prem = rng.normal(0, 1e-4, n)
    a = frame(peer, prem)
    peer2, prem2 = peer.copy(), prem.copy()
    peer2.loc[2000:, ["close", "volume", "taker_buy_vol"]] *= 1.7        # perturb only the future
    prem2[2000:] += 5e-4
    b = frame(peer2, prem2)
    cols = [c for c in a.columns if c.startswith(("xa_", "fd_"))]
    assert cols and any(c.startswith("xa_eth_rel") for c in cols)
    pd.testing.assert_frame_equal(a.loc[:1999, cols], b.loc[:1999, cols])


def test_premium_klines_available_only_at_bar_close(tmp_path):
    import pandas as pd
    from fx_commodities.model import book_frame as bf

    ts = [0, 60_000, 120_000]
    kl = pd.DataFrame({"ts_ms": ts, "open": 1.0, "high": 1.0, "low": 1.0, "close": 1.0,
                       "volume": 1.0, "n_trades": 1, "taker_buy_vol": 0.5})
    prem = pd.DataFrame({"ts_ms": ts, "premium": [0.1, 0.2, 0.3]})
    calls = {"klines": kl, "premiumIndexKlines": prem}
    orig = bf.read_cache
    bf.read_cache = lambda root, ds, sym, d0, d1: calls.get(ds, pd.DataFrame())
    try:
        from datetime import date
        f = bf.build_frame(tmp_path, "X", date(2024, 1, 1), date(2024, 1, 2), extra=True, peers=())
    finally:
        bf.read_cache = orig
    # bar 0 closes at 60_000: it may see premium of bar 0 (known at its close), never bar 1's
    assert f.loc[0, "premium"] == 0.1 and f.loc[1, "premium"] == 0.2
