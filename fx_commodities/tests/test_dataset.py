import numpy as np
import pandas as pd
import pytest

from fx_commodities.model.dataset import (average_uniqueness, build_dataset,
                                          purged_kfold_indices, time_decay_weights)
from fx_commodities.model.frac_diff import ffd_weights, frac_diff, select_d


def test_ffd_weights_d_half():
    w = ffd_weights(0.5, tol=1e-12)[:4]
    assert w == pytest.approx([1, -0.5, -0.125, -0.0625])


def test_frac_diff_d1_is_first_difference():
    s = pd.Series(np.cumsum(np.random.default_rng(0).normal(size=50)))
    fd = frac_diff(s, 1.0)
    assert fd.iloc[5] == pytest.approx(s.iloc[5] - s.iloc[4])


def test_frac_diff_no_lookahead():
    s = pd.Series(np.cumsum(np.random.default_rng(1).normal(size=300)))
    full = frac_diff(s, 0.4)
    part = frac_diff(s.iloc[:200], 0.4)
    pd.testing.assert_series_equal(full.iloc[:200], part)


def test_select_d():
    rng = np.random.default_rng(2)
    assert select_d(pd.Series(rng.normal(size=2000))) == 0.1
    assert select_d(pd.Series(np.cumsum(rng.normal(size=2000)))) < 1.0


def test_uniqueness_extremes():
    assert average_uniqueness(np.array([0, 5, 10]), np.array([2, 7, 12])) == pytest.approx([1, 1, 1])
    assert average_uniqueness(np.array([0, 0]), np.array([3, 3])) == pytest.approx([0.5, 0.5])


def test_time_decay():
    w = time_decay_weights(5)
    assert w[0] == 0.5 and w[-1] == 1.0 and np.all(np.diff(w) > 0)


def test_purged_has_no_window_overlap_but_naive_leaks():
    n, hold = 200, 10
    t_touch = np.minimum(np.arange(n) + hold, n - 1)
    folds = purged_kfold_indices(n, t_touch, 5, embargo_pct=0.01)
    assert len(folds) == 5
    for train, test in folds:
        lo, hi = test[0], t_touch[test].max()
        assert not np.any((train <= hi) & (t_touch[train] >= lo))
        assert len(set(train) & set(test)) == 0
    # naive: train rows just before the test block have windows reaching into it
    test = np.arange(40, 80)
    naive_train = np.setdiff1d(np.arange(n), test)
    assert np.any((naive_train <= 80 + hold) & (t_touch[naive_train] >= 40))


def test_build_dataset_drops_nan_and_weights():
    f = pd.DataFrame({"a": [np.nan, 1, 2, 3, 4, 5], "b": np.arange(6.0)})
    lab = pd.DataFrame({"y": [1, -1, 0, 1, np.nan, 1], "t_touch": [2, 3, 4, 5, -1, 5]})
    X, y, w, meta = build_dataset(f, lab, ["a", "b"])
    assert list(X.index) == [1, 2, 3, 5]
    assert list(y) == [0, 0, 1, 1]
    assert len(w) == 4 and (w > 0).all()
