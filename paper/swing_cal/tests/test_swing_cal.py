"""Pre-fit unit checks for SWING_CAL (no fit, no swing label or coverage on real forecasts)."""
import itertools

import numpy as np
import pandas as pd
import pytest

from paper.swing_cal import lib as L


def brute_auc(s, y, w=None):
    w = np.ones(len(s)) if w is None else np.asarray(w, float)
    num = den = 0.0
    for i, j in itertools.product(np.flatnonzero(y), np.flatnonzero(~y)):
        num += w[i] * w[j] * (1.0 if s[i] > s[j] else 0.5 if s[i] == s[j] else 0.0)
        den += w[i] * w[j]
    return num / den


def test_auroc_ties_and_empty():
    rng = np.random.default_rng(0)
    s = rng.integers(0, 4, 60).astype(float); y = rng.random(60) < .4
    assert L.auroc(s, y) == pytest.approx(brute_auc(s, y), abs=1e-12)
    assert L.auroc([1, 2], [False, False]) != L.auroc([1, 2], [False, False])      # NaN
    assert L.auroc([1, 2, 3], [False, True, True]) == 1.0


def test_weighted_pair_counts_match_brute_force():
    rng = np.random.default_rng(1)
    n, A = 80, 6
    s = rng.integers(0, 5, n).astype(float); y = rng.random(n) < .35; a = rng.integers(0, A, n)
    C, P, N = L.pair_counts(s, y, a, A)
    assert L.weighted_auroc(C, P, N, np.ones(A))[0] == pytest.approx(L.auroc(s, y), abs=1e-12)
    m = rng.integers(0, 3, A).astype(float)
    assert L.weighted_auroc(C, P, N, m)[0] == pytest.approx(brute_auc(s, y, m[a]), abs=1e-12)


def test_swing_labels_strict_and_training_threshold():
    s_tr = np.array([[0.], [0.], [1.], [1.], [1.], [2.]])
    lab, tau = L.swing_labels(s_tr, np.array([[1.], [1.5], [2.]]))
    assert tau[0] == 1.0 and lab[:, 0].tolist() == [False, True, True]


def test_cell_inclusion():
    assert L.cell_included(np.array([.049, .05, .5, .95, .951])).tolist() == [False, True, True, True, False]


def test_within_athlete_eligibility():
    ids = np.array(["a"] * 10 + ["b"] * 12)
    lab = np.array([True] * 5 + [False] * 5 + [True] * 4 + [False] * 8)
    s = np.r_[np.arange(10)[::-1], np.arange(12)].astype(float)
    v = L.within_athlete(s, lab, ids, ["a", "b", "c"])
    assert v[0] == 1.0 and np.isnan(v[1]) and np.isnan(v[2])


def test_weighted_mean_draws_and_nanmean():
    v = np.array([0.6, np.nan, 0.8])
    M = np.array([[1, 5, 1], [0, 1, 2], [0, 1, 0]])
    d = L.weighted_mean_draws(v, M)
    assert d[0] == pytest.approx(0.7) and d[1] == pytest.approx(0.8) and np.isnan(d[2])
    assert L.nanmean_stack([np.array([1., np.nan]), np.array([3., np.nan])]).tolist()[0] == 2.0


def test_conformal_quantile_and_coverage():
    r = np.arange(1, 10, dtype=float)                       # n = 9
    assert L.conformal_quantile(r, 0.2) == 8.0              # ceil(10 * 0.8) = 8
    assert L.conformal_quantile(r, 0.1) == 9.0              # ceil(10 * 0.9) = 9
    assert L.conformal_quantile(r[:3], 0.1) == float("inf")
    assert L.covered([3, 4, 5], [4, 4, 4], 1.0).tolist() == [True, True, True]
    assert L.covered([2.9], [4], 1.0).tolist() == [False]
    rng = np.random.default_rng(2)
    covs = []
    for _ in range(300):
        cal, ev = rng.normal(size=200), rng.normal(size=200)
        covs.append(L.covered(ev, 0.0, L.conformal_quantile(np.abs(cal), 0.1)).mean())
    assert np.mean(covs) >= 0.89


def test_sd7_fallbacks():
    class WS:
        athlete_id = np.array(["a", "b", "c"])
        def last(self, h):
            return self
    class SC:
        wellness_scale = np.full(7, 2.0)
        wellness_mean = np.zeros(7)
    ws = WS()
    raw = np.full((3, 7, 7), np.nan)
    raw[0, :2, :] = [[1.0] * 7, [3.0] * 7]                 # 2 observations -> SD 1
    raw[1, 0, :] = 5.0                                      # 1 observation -> athlete SD
    import paper.swing_cal.lib as mod
    orig = mod.recovered_raw7
    mod.recovered_raw7 = lambda w, s: raw
    try:
        ath = pd.DataFrame({t: [0.7, np.nan] for t in range(7)}, index=["b", "c"])
        out = L.sd7(ws, SC(), ath)
    finally:
        mod.recovered_raw7 = orig
    assert np.allclose(out[0], 1.0) and np.allclose(out[1], 0.7) and np.allclose(out[2], 2.0)


def test_labels():
    assert L.coverage_label(0.82, [0.80, 0.84], 0.8) == "calibrated"
    assert L.coverage_label(0.74, [0.70, 0.78], 0.8) == "under-covers"
    assert L.coverage_label(0.74, [0.70, 0.81], 0.8) == "inconclusive"
    assert L.coverage_label(0.86, [0.84, 0.88], 0.8) == "over-covers"
    assert L.a1_label(0.02, [0.01, 0.03], [0.01, 0.02, 0.03, -0.01]) == "V2 flags swings better than the 7-day SD (robust)"
    assert L.a1_label(0.02, [0.01, 0.03], [0.01, 0.02, -0.03, -0.01]) == "favourable to V2, not robust"
    assert L.a1_label(-0.02, [-0.03, -0.01], [-1, -1, -1, 1]) == "7-day SD better (robust)"
    assert L.a1_label(0.0, [-0.01, 0.01], [1, 1, 1, 1]) == "inconclusive"


def test_athlete_train_sd():
    from v2.data.calendar import WELLNESS
    day = pd.DataFrame({"athlete_id": ["a"] * 3 + ["b"], "date": pd.to_datetime(["2020-01-01", "2020-01-02", "2020-02-01", "2020-01-01"])})
    for t in WELLNESS:
        day[t] = [1.0, 3.0, 100.0, 2.0]
    sd = L.athlete_train_sd(day, np.datetime64("2020-01-31"))
    assert sd.loc["a", "readiness"] == 1.0 and np.isnan(sd.loc["b", "readiness"])
