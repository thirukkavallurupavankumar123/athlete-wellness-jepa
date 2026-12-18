"""Unit tests of the V2 data module on synthetic calendars."""
import numpy as np
import pandas as pd
import pytest

import devdata
from v2.data import calendar as C
from v2.data.folds import Fold, fold
from v2.data.normalize import FoldScaler
from v2.data.windows import PB_SD_FLOOR, build, eligible_targets

from .conftest import make_calendar

FULL = (5, 4, 7.5, 3, 2, 3, 4)
SESSION = (1, 60, 5)


def _scaler(day):
    return FoldScaler.fit(day, np.datetime64("2021-09-30"))


# ---------------------------------------------------------------- date guard
def test_guard_refuses_test_period_calendar():
    day = pd.DataFrame({c: [np.nan] for c in C.VALUES})
    for c in C.MASKS:
        day[c] = False
    day["athlete_id"], day["team"], day["date"] = "TeamA-x", "TeamA", pd.Timestamp("2021-10-01")
    day["training_observed"], day["wellness_observed"] = False, False
    with pytest.raises(devdata.TestPeriodRefused):
        C.prepare(day)


def test_guard_refuses_test_period_folds():
    with pytest.raises(devdata.TestPeriodRefused):
        Fold("x", np.datetime64("2021-09-01"), np.datetime64("2021-10-01"), np.datetime64("2021-12-31"))
    with pytest.raises(ValueError):          # purge shorter than 7 days
        Fold("x", np.datetime64("2021-06-30"), np.datetime64("2021-07-05"), np.datetime64("2021-09-30"))


def test_fold_definitions():
    f = fold("2021-Q1")
    assert f.train_end == np.datetime64("2020-12-24") and f.eval_start == np.datetime64("2021-01-01")
    assert f.inner_start == np.datetime64("2020-11-13") and f.inner_fit_end == np.datetime64("2020-11-05")
    d = fold("dev")
    assert d.train_end == np.datetime64("2021-06-30") and d.eval_start == np.datetime64("2021-07-08")


# ---------------------------------------------------------------- eligibility
def test_eligibility_rules():
    days = [{"well": FULL} for _ in range(7)] + [
        {"well": FULL[:6] + (None,)},                     # 7: partial target -> ineligible
        {"well": FULL}]                                    # 8: eligible
    day = make_calendar({"TeamA-a": days})
    rows = eligible_targets(day)
    assert list(rows) == [8]                               # rows 0..6 lack 7 preceding rows; 7 incomplete
    # no wellness in u-7..u-1 -> ineligible even with complete target
    days = [{"train": SESSION} for _ in range(10)] + [{"well": FULL}]
    assert len(eligible_targets(make_calendar({"TeamA-b": days}))) == 0


# ---------------------------------------------------------------- leakage
def test_no_day_u_or_future_leakage():
    rng = np.random.default_rng(0)
    days = [{"train": SESSION, "well": tuple(rng.integers(1, 10, 7))} for _ in range(40)]
    day = make_calendar({"TeamA-a": days})
    u = 35
    sc = _scaler(day)
    a = build(day, [u], sc)
    day2 = day.copy()
    for r in range(u, len(day2)):                          # change day u and everything after it
        for v in C.VALUES:
            day2.loc[r, v] = day2.loc[r, v] + 3.0
    b = build(day2, [u], sc)
    for k in ("train_val", "train_mask", "well_val", "well_mask", "flags", "gap_log", "not_yet_seen", "pb_dev",
              "pb_mean", "pb_sd", "pb_count", "baseline_raw", "baseline_std"):
        assert np.array_equal(getattr(a, k), getattr(b, k)), k
    assert not np.array_equal(a.y_raw, b.y_raw)
    # the history ends at u-1: its last wellness equals row u-1
    assert np.allclose(a.well_val[0, -1], sc.standardize(day[C.VALUES].to_numpy(float)[u - 1])[3:])


# ---------------------------------------------------------------- missing vs real zero
def test_missing_vs_real_zero():
    days = [{"train": SESSION, "well": FULL} for _ in range(30)]
    days[20] = {"train": (1, 0, 0), "well": FULL}           # a reported zero-duration session
    days[21] = {"train": None, "well": FULL}                # no session record (unknown)
    day = make_calendar({"TeamA-a": days})
    sc = _scaler(day)
    w = build(day, [29], sc)
    zero, miss = 20 - 29 + 28, 21 - 29 + 28                 # history positions
    assert w.train_mask[0, zero].tolist() == [1, 1, 1] and w.flags[0, zero, 0] == 1
    assert w.train_mask[0, miss].tolist() == [0, 0, 0] and w.flags[0, miss, 0] == 0
    assert np.allclose(w.train_val[0, zero, 1:], (np.array([0., 0.]) - sc.mean[1:3]) / sc.scale[1:3])
    assert np.all(w.train_val[0, miss] == 0)
    # the two days are distinguishable from the inputs alone
    assert not np.array_equal(np.r_[w.train_val[0, zero], w.train_mask[0, zero]],
                              np.r_[w.train_val[0, miss], w.train_mask[0, miss]])


# ---------------------------------------------------------------- all-missing days
def test_all_missing_days_and_gaps():
    days = [{"train": SESSION, "well": FULL} for _ in range(8)] + [{} for _ in range(30)] + [{"well": FULL}]
    day = make_calendar({"TeamA-a": days})                 # rows 0..7 full, 8..37 empty, 38 target
    sc = _scaler(day)
    w = build(day, [38], sc)                               # history = rows 10..37, all empty
    assert w.well_mask[0].sum() == 0 and w.train_mask[0].sum() == 0
    assert np.all(w.flags[0, :, :2] == 0) and np.all(w.flags[0, :, 2:] == 1)       # observed 0, seen 1
    for k in range(2):
        gaps = np.expm1(w.gap_log[0, :, k]).round().astype(int)
        assert gaps.tolist() == [min(i, 28) for i in range(3, 31)]               # row 10 is 3 days after row 7
    assert np.all(w.not_yet_seen[0] == 0)
    assert np.all(w.pb_fallback[0]) and np.all(w.pb_count[0] == 0)
    # baseline falls back to the athlete's training mean (raw)
    assert np.allclose(w.baseline_raw[0], np.array(FULL, float))


# ---------------------------------------------------------------- not yet seen
def test_not_yet_seen_positions():
    days = [{"train": SESSION, "well": FULL} for _ in range(11)]
    day = make_calendar({"TeamA-a": days})
    w = build(day, [10], _scaler(day))                     # 10 calendar rows before u
    nys = w.not_yet_seen[0]
    assert nys.tolist() == [True] * 18 + [False] * 10
    assert np.all(w.well_mask[0, :18] == 0) and np.all(w.train_mask[0, :18] == 0)
    assert np.all(w.flags[0, :18] == 0) and np.all(w.well_val[0, :18] == 0) and np.all(w.pb_dev[0, :18] == 0)
    assert np.allclose(w.gap_log[0, :18], np.log1p(28))
    assert np.all(w.flags[0, 18:] == 1) and np.allclose(w.gap_log[0, 18:], 0)
    # two athletes: histories never cross athletes
    day2 = make_calendar({"TeamA-a": days, "TeamB-b": days})
    w2 = build(day2, [21], _scaler(day2))
    assert w2.athlete_id[0] == "TeamB-b" and w2.not_yet_seen[0].sum() == 18


# ---------------------------------------------------------------- personal baseline
def test_personal_baseline_fallback_floor_and_count():
    const = [{"train": SESSION, "well": FULL} for _ in range(30)]
    varied = [{"train": (1, 30 + 5 * i, 3 + i % 5), "well": tuple((np.arange(7) + i) % 9 + 1)} for i in range(30)]
    day = make_calendar({"TeamA-a": const, "TeamB-b": varied})
    sc = _scaler(day)
    w = build(day, [29], sc)                               # constant athlete: SD 0 -> floor
    assert np.all(w.pb_count[0] == 28) and not w.pb_fallback[0].any()
    assert np.allclose(w.pb_sd[0], PB_SD_FLOOR)
    assert np.allclose(w.pb_dev[0], 0)                     # value == personal mean everywhere
    # fewer than 7 observed days -> population values (mean 0, sd 1): deviation equals the standardized value
    sparse = [{"train": SESSION, "well": FULL}] + [{} for _ in range(20)] + [{"well": FULL} for _ in range(9)]
    day3 = make_calendar({"TeamA-c": sparse, "TeamB-b": varied})
    sc3 = _scaler(day3)
    w3 = build(day3, [29], sc3)                            # wellness obs in u-28..u-1: rows 1..28 -> 8 obs
    assert w3.pb_count[0, 3:].tolist() == [8] * 7 and not w3.pb_fallback[0, 3:].any()
    assert w3.pb_count[0, :3].tolist() == [0] * 3 and w3.pb_fallback[0, :3].all()
    w4 = build(day3, [25], sc3)                            # window rows 0..24: wellness on 0, 21..24
    assert w4.pb_count[0, 3:].tolist() == [5] * 7 and w4.pb_fallback[0, 3:].all()
    obs = w4.well_mask[0].astype(bool)
    assert np.allclose(w4.pb_dev[0, :, 3:][obs], w4.well_val[0][obs])
