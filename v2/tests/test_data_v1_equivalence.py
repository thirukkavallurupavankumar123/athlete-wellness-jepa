"""V2 data vs the frozen V1 builders on the development data (V1 code imported here ONLY to check equivalence).

For every split (four quarters + dev): identical target keys and counts (robustness_dev EXPECTED), identical
normaliser / target SDs, identical 7-day mean, and the last 7 history days of the V2 window reproduce V1's
[N,7,26] inputs (gaps via log1p(days)/log1p(28) == V1's bounded gap).
"""
import numpy as np
import pytest

from v2.data import calendar as C
from v2.data import fold, load_fold

EXPECTED = {  # experiments/robustness_dev/run.py EXPECTED (train, inner_fit, inner_slice, eval, eval_athletes)
    "2020-Q4": (4672, 3362, 1114, 1950, 35), "2021-Q1": (6759, 5824, 759, 2556, 41),
    "2021-Q2": (9150, 7657, 1278, 2397, 42), "2021-Q3": (11563, 10261, 1110, 2830, 47),
    "dev": (11775, 10453, 1128, 2607, 47)}


@pytest.fixture(scope="module")
def v1_day():
    import devdata
    day, _ = devdata.load_calendar()
    return day


def _v1_split(v1_day, name):
    from experiments.robustness_dev import run
    from synth_v0.calendar_baselines import MeanReference, history_predictions
    from synth_v0.calendar_features import DayStandardizer, gather_windows
    from synth_v0.calendar_pipeline import build_window_manifest
    cfg = run.split_cfg(run.DEV if name == "dev" else name)
    man = build_window_manifest(v1_day, cfg)
    tr = man[man.cohort_inclusive & man.split.eq("train")].reset_index(drop=True)
    ev = man[man.cohort_inclusive & man.split.eq("val")].reset_index(drop=True)
    sc = DayStandardizer.fit(v1_day, cfg)
    wtr, wev = gather_windows(v1_day, tr, sc, cfg), gather_windows(v1_day, ev, sc, cfg)
    fit = MeanReference.fit(v1_day, cfg)
    means = MeanReference(fit.athlete_means, sc.wellness_mean.copy(), fit.fit_ids)
    r7 = {k: history_predictions(w, means)[0]["rolling_mean_7d"] for k, w in (("train", wtr), ("eval", wev))}
    it, iv = run.inner_masks(wtr.target_date, cfg.train_end)
    return sc, {"train": wtr, "eval": wev}, r7, it, iv


def test_calendar_gaps_equal_v1(real_day, v1_day):
    v = v1_day.sort_values(["athlete_id", "date"], kind="mergesort").reset_index(drop=True)
    assert np.array_equal(v.athlete_id.to_numpy(str), real_day.athlete_id.to_numpy(str))
    for mod in ("training", "wellness"):
        assert np.array_equal(v[f"{mod}_seen"].to_numpy(bool), real_day[f"{mod}_seen"].to_numpy(bool))
        assert np.array_equal(v[f"days_since_{mod}"].to_numpy(int), real_day[f"days_since_{mod}"].to_numpy(int))
        assert np.allclose(np.log1p(real_day[f"days_since_{mod}"].to_numpy(float)) / np.log1p(28),
                           v[f"bounded_log_gap_{mod}"].to_numpy(float), atol=1e-15)


@pytest.mark.parametrize("name", ["2020-Q4", "2021-Q1", "2021-Q2", "2021-Q3", "dev"])
def test_fold_equals_v1(real_day, v1_day, name):
    fd = load_fold(real_day, fold(name))
    sc1, w1, r7, it, iv = _v1_split(v1_day, name)
    # counts
    got = (len(fd.train), int(fd.inner_fit.sum()), int(fd.inner_slice.sum()), len(fd.eval), len(set(fd.eval.athlete_id)))
    assert got == EXPECTED[name]
    assert np.array_equal(fd.inner_fit, it) and np.array_equal(fd.inner_slice, iv)
    # normaliser and target SDs
    assert np.allclose(fd.scaler.mean, sc1.mean, rtol=0, atol=1e-12)
    assert np.allclose(fd.scaler.scale, sc1.scale, rtol=0, atol=1e-12)
    for seg in ("train", "eval"):
        a, b = getattr(fd, seg), w1[seg]
        # identical keys in identical order
        assert np.array_equal(a.athlete_id, b.athlete_id.astype(str))
        assert np.array_equal(a.target_date, b.target_date.astype("datetime64[D]"))
        assert np.allclose(a.y_raw, b.y_raw, atol=0) and np.allclose(a.y_std, b.y_standardized, rtol=0, atol=1e-12)
        assert np.allclose(a.baseline_raw, r7[seg], rtol=0, atol=1e-12)
        # last 7 days reproduce V1 inputs
        l7 = a.last(7)
        assert np.allclose(l7.train_val, b.training[..., :3], atol=1e-6)
        assert np.array_equal(l7.train_mask, b.training[..., 3:].astype(np.float32))
        assert np.allclose(l7.well_val, b.wellness[..., :7], atol=1e-6)
        assert np.array_equal(l7.well_mask, b.wellness[..., 7:].astype(np.float32))
        assert np.array_equal(l7.flags, b.metadata[..., :4].astype(np.float32))
        assert np.allclose(l7.gap_log / np.log1p(28), b.metadata[..., 4:], atol=1e-6)
        assert not l7.not_yet_seen.any()                 # V1 eligibility guarantees 7 calendar rows


def test_28_day_histories_reach_before_first_record(real_day):
    fd = load_fold(real_day, fold("2021-Q3"))
    n_tr = int(fd.train.not_yet_seen.any(1).sum())
    n_ev = int(fd.eval.not_yet_seen.any(1).sum())
    assert (n_tr, n_ev) == (633, 69)                     # v2/AUDIT.md section 8
    nys = fd.train.not_yet_seen
    assert np.all(fd.train.well_mask[nys] == 0) and np.all(fd.train.flags[nys] == 0)
    # not-yet-seen positions are always a prefix of the history
    first_seen = (~nys).argmax(1)
    assert np.all(nys.sum(1) == first_seen)


def test_v2_data_code_does_not_import_v1():
    import pathlib
    import re
    root = pathlib.Path(__file__).resolve().parents[1] / "data"
    for f in root.glob("*.py"):
        text = f.read_text()
        assert not re.search(r"^\s*(from|import)\s+(synth_v0|synth_v1|experiments|diagnostics|retro|final)", text, re.M), f
