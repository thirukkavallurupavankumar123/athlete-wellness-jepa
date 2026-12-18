"""Unit checks of arms 1-3 (protocol §8 check 9); run in the supplementary environment. Synthetic data except the
real-calendar member / feature checks (no model is fitted on real data here)."""
import numpy as np
import pandas as pd
import pytest

from v2 import data as D
from v2.data.normalize import FoldScaler
from v2.models.v1_front import to_inputs
from v2.stage_dc.run_dc import recovered_raw7, rolling_median_7d

from paper.supp_baselines import features as FT
from paper.supp_baselines import tabular as T


@pytest.fixture(scope="module")
def fd():
    return D.load_fold(D.load(), D.fold("2021-Q3"), history=28)


def test_med7_equals_rolling_median_7d_and_history_recovery(fd):
    for ws in (fd.train, fd.eval):
        h = FT.raw_history(ws, fd.scaler)
        assert np.array_equal(h[:, -7:], recovered_raw7(ws, fd.scaler), equal_nan=True)
        assert np.array_equal(FT.members(ws, fd.scaler)["med7"], rolling_median_7d(ws, fd.scaler))


def test_ewm_weights_and_member_by_hand():
    w = FT.ewm_weights(7)
    assert w[-1] == 1.0 and np.isclose(w[-8], 0.5) and len(w) == 28 and np.all(np.diff(w) > 0)
    sc = FoldScaler(np.zeros(10), np.ones(10), pd.DataFrame(np.full((1, 7), 2.0), index=["a"],
                    columns=["readiness", "fatigue", "sleep_duration", "sleep_quality", "stress", "soreness", "mood"]),
                    np.datetime64("2021-01-01"))

    class WS:
        athlete_id = np.array(["a", "b"])
        well_val = np.zeros((2, 28, 7), np.float32)
        well_mask = np.zeros((2, 28, 7), np.float32)
    ws = WS()
    ws.well_val[0, -1], ws.well_mask[0, -1] = 4, 1          # u-1 = 4
    ws.well_val[0, -4], ws.well_mask[0, -4] = 1, 1          # u-4 = 1
    m = FT.members(ws, sc)
    w3 = FT.ewm_weights(3)
    assert np.allclose(m["ewm3"][0], (4 * w3[-1] + 1 * w3[-4]) / (w3[-1] + w3[-4]))
    assert np.all(m["med3"][0] == 4) and np.all(m["med7"][0] == 2.5)
    assert np.all(m["ewm14"][1] == 0) and np.all(m["med3"][1] == 0)      # athlete b unknown -> population mean 0
    f2 = FT.f2(ws, sc, pd.DataFrame(np.full((1, 7), 0.7), index=["a"], columns=sc.athlete_means.columns)).reshape(2, 7, 3, 2)
    assert np.allclose(f2[0, :, 0, 0], 2.5) and np.allclose(f2[0, :, 0, 1], 1.5)    # median 2.5, SD of {1, 4} = 1.5
    assert np.allclose(f2[1, :, :, 1], 1.0) and np.allclose(f2[1, :, :, 0], 0.0)    # population fallbacks


def test_features_shape_order_and_no_nan(fd):
    ws = fd.eval.subset(np.arange(len(fd.eval)) < 300)
    ath = FT.athlete_sd(D.load(), np.ones(len(D.load()), bool))
    X = FT.features(ws, fd.scaler, ath)
    assert X.shape == (300, 420) and np.isfinite(X).all()
    assert np.array_equal(X[:, :378], to_inputs(ws, 14).reshape(300, 378).astype(float))
    assert np.array_equal(X[:, 378:], FT.f2(ws, fd.scaler, ath))


def _synthetic(n=600, p=30, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, p))
    y = X[:, 0] - 0.5 * X[:, 1] + rng.normal(scale=0.5, size=n)
    w = rng.uniform(0.5, 1.5, n)
    return X, y, w


def test_elastic_net_deterministic():
    X, y, w = _synthetic()
    a = T.en_fit_predict(X[:400], y[:400], w[:400], X[400:], 0.01, 0.5)
    b = T.en_fit_predict(X[:400], y[:400], w[:400], X[400:], 0.01, 0.5)
    assert np.array_equal(a[0], b[0]) and a[1] == b[1]


def test_lightgbm_deterministic_single_thread_and_refit_rounds():
    X, y, w = _synthetic()
    p = T.lgb_params(1, 7, 20)
    assert p["num_threads"] == 1 and p["deterministic"] and p["objective"] == "regression_l1"
    a = T.lgb_inner(X[:300], y[:300], w[:300], X[300:450], y[300:450], w[300:450], p)
    b = T.lgb_inner(X[:300], y[:300], w[:300], X[300:450], y[300:450], w[300:450], p)
    assert np.array_equal(a[0], b[0]) and a[1] == b[1] and 1 <= a[1] <= T.LGB_MAX_ROUNDS
    r1 = T.lgb_refit(X[:450], y[:450], w[:450], X[450:], p, a[1])
    r2 = T.lgb_refit(X[:450], y[:450], w[:450], X[450:], p, a[1])
    assert np.array_equal(r1[0], r2[0]) and r1[1] == a[1]
    c = T.lgb_inner(X[:300], y[:300], w[:300], X[300:450], y[300:450], w[300:450], T.lgb_params(2, 7, 20))
    assert not np.array_equal(a[0], c[0])                  # the seed reaches bagging


def test_selection_tie_rules():
    en = {(a, l1): 0.5 for a in T.EN_ALPHAS for l1 in T.EN_L1}
    assert min(en, key=lambda k: (en[k], -k[0], -k[1])) == (0.1, 0.9)
    lg = {(lv, m): 0.5 for lv in T.LGB_LEAVES for m in T.LGB_MIN_DATA}
    assert min(lg, key=lambda k: (lg[k], k[0], -k[1])) == (7, 100)
    sc = {m: np.zeros(7) for m in FT.MEMBERS}
    assert min(FT.MEMBERS, key=lambda m: (sc[m][0], FT.MEMBERS.index(m))) == "med3"
