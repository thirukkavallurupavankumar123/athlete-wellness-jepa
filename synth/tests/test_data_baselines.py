import numpy as np
import pandas as pd
import pytest

from synth_v0.baselines import locf
from synth_v0.config import WELLNESS_VARS, DataConfig
from synth_v0.data import (
    assign_time_split,
    build_athlete_day_table,
    build_windows,
    fit_scaler,
    gather_windows,
    make_day_features,
)
from synth_v0.metrics import evaluate

W = list(WELLNESS_VARS)


def toy():
    """One athlete, 10 days. Wellness on days 0,1,2,5,6,7,8,9 (gap on 3,4).
    Sessions on days 0,2 (two sessions),6."""
    d = pd.date_range("2021-01-01", periods=10)
    well_days = [0, 1, 2, 5, 6, 7, 8, 9]
    well = pd.DataFrame({"athlete_id": "a", "date": d[well_days]})
    for k, v in enumerate(W):
        well[v] = np.array(well_days, float) % 5 + 1 + (0 if v != "readiness" else 2)
    sess = pd.DataFrame({
        "athlete_id": ["a", "a", "a", "a"],
        "date": [d[0], d[2], d[2], d[6]],
        "duration_min": [60, 60, 30, 90],
        "rpe": [5, 6, 3, 7],
    })
    return sess, well


def test_calendar_days_are_preserved_not_shifted():
    sess, well = toy()
    cfg = DataConfig(history_days=7)
    day, _ = build_athlete_day_table(sess, well, cfg)
    assert len(day) == 10                                           # all calendar days exist
    assert list(day["well_present"]) == [True, True, True, False, False, True, True, True, True, True]
    hist, tgt, meta = build_windows(day, cfg)
    # target day 7 -> history days 0..6 exactly, including the empty days 3,4
    i = int(np.where(tgt == 7)[0][0])
    assert list(hist[i]) == [0, 1, 2, 3, 4, 5, 6]
    # early target (day 2) is left-padded, not shifted
    j = int(np.where(tgt == 2)[0][0])
    assert list(hist[j][-2:]) == [0, 1] and all(hist[j][:-2] == len(day))
    # targets 3,4 have no wellness -> not windows
    assert 3 not in tgt and 4 not in tgt


def test_training_daily_aggregation_and_days_since():
    sess, well = toy()
    day, _ = build_athlete_day_table(sess, well, DataConfig(rest_day_max_gap=7))
    r2 = day.iloc[2]
    assert r2["session_count"] == 2 and r2["total_duration"] == 90
    assert r2["dw_mean_rpe"] == pytest.approx((60 * 6 + 30 * 3) / 90)
    assert list(day["days_since_last_training"][:7]) == [0, 1, 0, 1, 2, 3, 0]
    # wellness gap = days since PREVIOUS report (strictly before)
    assert day.iloc[5]["days_since_prev_wellness"] == 3
    assert day.iloc[6]["days_since_prev_wellness"] == 1


def test_rest_day_policy():
    sess, well = toy()
    literal, _ = build_athlete_day_table(sess, well, DataConfig(rest_day_max_gap=0))
    rest, _ = build_athlete_day_table(sess, well, DataConfig(rest_day_max_gap=2))
    assert literal["train_present"].tolist() == literal["has_session"].tolist()
    # day 5 is 3 days after last session -> masked under gap=2; day 4 (2 days) present
    assert bool(rest.iloc[4]["train_present"]) and not bool(rest.iloc[5]["train_present"])


def test_scaler_uses_train_rows_only():
    sess, well = toy()
    cfg = DataConfig()
    day, _ = build_athlete_day_table(sess, well, cfg)
    mask = (day["date"] <= "2021-01-05").to_numpy()
    s1 = fit_scaler(day, mask)
    day2 = day.copy()
    day2.loc[~mask, "fatigue"] = 1000.0
    s2 = fit_scaler(day2, mask)
    assert s1.stats["fatigue"] == s2.stats["fatigue"]


def test_features_masks_and_target_gap():
    sess, well = toy()
    cfg = DataConfig()
    day, _ = build_athlete_day_table(sess, well, cfg)
    sc = fit_scaler(day, np.ones(len(day), bool))
    f = make_day_features(day, sc, cfg)
    assert f.xw.shape == (11, 15) and f.xt.shape == (11, 5)
    assert np.all(f.xw[3] == 0) and not f.mw[3]                    # missing day is masked & zero
    assert np.all(f.xw[f.pad] == 0) and not f.mt[f.pad]
    # target encoder input differs from context input only in the gap feature
    assert np.allclose(f.xw_target[:10, :14][f.mw[:10]], f.xw[:10, :14][f.mw[:10]])
    assert np.allclose(f.xw_target[:10, 14], f.xw_target[0, 14])


def test_time_split_purge():
    cfg = DataConfig()
    td = pd.Series(pd.to_datetime(["2021-06-30", "2021-07-01", "2021-07-07", "2021-07-08",
                                   "2021-10-03", "2021-10-08", "2022-01-01"]))
    assert list(assign_time_split(td, cfg)) == ["train", "purged", "purged", "val", "purged", "test", "out"]


def test_locf():
    h = np.full((1, 7, 7), np.nan)
    h[0, 2, :] = 3.0
    h[0, 4, 0] = 5.0
    out = locf(h)
    assert out[0, 0] == 5.0 and out[0, 1] == 3.0


def test_metrics_sanity():
    rng = np.random.default_rng(0)
    n = 400
    ath = np.repeat(["a", "b", "c", "d"], n // 4)
    y = rng.normal(size=(n, 7))
    persist = y + rng.normal(size=(n, 7))
    am = np.zeros((n, 7))
    perfect = evaluate(y, y, ath, np.ones(7), persist, am)
    const = evaluate(y, np.zeros((n, 7)), ath, np.ones(7), persist, am)
    assert perfect.iloc[-1]["skill_vs_persistence"] == pytest.approx(1.0)
    assert perfect.iloc[-1]["within_corr"] == pytest.approx(1.0)
    assert const.iloc[-1]["within_corr"] == pytest.approx(0.0)
    assert const.iloc[-1]["within_r2"] == pytest.approx(0.0)


def test_synthetic_end_to_end_windows():
    from synth_v0.synthetic import make_synthetic
    s, w, a = make_synthetic(n_athletes=6, seed=1)
    cfg = DataConfig()
    day, dq = build_athlete_day_table(s, w, cfg, a)
    hist, tgt, meta = build_windows(day, cfg)
    meta["split"] = assign_time_split(meta["target_date"], cfg)
    sc = fit_scaler(day, (day["date"] <= cfg.train_end).to_numpy())
    f = make_day_features(day, sc, cfg)
    sel = (meta["split"] == "train").to_numpy()
    wa = gather_windows(f, hist, tgt, meta, sc, sel)
    assert wa.xt.shape[1:] == (7, 5) and wa.xw.shape[1:] == (7, 15)
    assert not np.isnan(wa.y_raw).any()                            # complete targets
    assert np.isfinite(wa.xt).all() and np.isfinite(wa.xw).all()


