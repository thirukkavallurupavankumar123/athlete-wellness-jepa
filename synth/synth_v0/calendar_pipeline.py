"""Causal, unscaled athlete days and explicit calendar-window manifests.

This is the reviewed data contract. It is deliberately independent of the
legacy 5/15-dimensional neural runner; normalization/model integration follows
only after this pipeline has been verified.
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from .soccermon import NativeSubjective, WELLNESS

TRAINING_VALUES = ["session_count", "reported_duration_min", "duration_weighted_rpe"]
TRAINING_MASKS = ["session_count_valid", "duration_valid", "rpe_valid"]
WELLNESS_MASKS = [f"obs_{v}" for v in WELLNESS]
METADATA = ["training_observed", "wellness_observed", "training_seen", "wellness_seen",
            "bounded_log_gap_training", "bounded_log_gap_wellness"]


def _iso_day(value):
    if not isinstance(value, str) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
        raise ValueError(f"Expected YYYY-MM-DD split date: {value!r}")
    return pd.to_datetime(value, format="%Y-%m-%d", errors="raise")


@dataclass(frozen=True)
class CalendarConfig:
    history_days: int = 7
    train_start: str = "2020-01-01"
    train_end: str = "2021-06-30"
    val_start: str = "2021-07-01"
    val_end: str = "2021-09-30"
    test_start: str = "2021-10-01"
    test_end: str = "2021-12-31"
    purge_days: int | None = None  # defaults to H, never an independent stale7
    days_since_cap: int = 28

    def __post_init__(self):
        for name in ["history_days", "days_since_cap"]:
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.purge_days is not None and (isinstance(self.purge_days, bool) or
            not isinstance(self.purge_days, int) or self.purge_days < self.history_days):
            raise ValueError("purge_days must be at least history_days")
        bounds = [_iso_day(getattr(self, name)) for name in
                  ["train_start", "train_end", "val_start", "val_end", "test_start", "test_end"]]
        a, b, c, d, e, f = bounds
        if not (a <= b < c <= d < e <= f):
            raise ValueError("Split date ranges must be ordered and nonoverlapping")
        if c + pd.Timedelta(days=self.purge) > d or e + pd.Timedelta(days=self.purge) > f:
            raise ValueError("Purge leaves no validation/test target dates")

    @property
    def purge(self):
        return self.history_days if self.purge_days is None else self.purge_days

    def to_dict(self):
        return {**asdict(self), "effective_purge_days": self.purge}


def _report_gap(day, observed, cap):
    last = day["date"].where(observed).groupby(day.athlete_id, sort=False).ffill()
    seen = last.notna()
    gap = (day.date - last).dt.days
    capped = gap.fillna(cap).clip(upper=cap).astype("int32")
    return seen, gap, capped, np.log1p(capped) / np.log1p(cap)


def build_calendar_days(source: NativeSubjective, cfg: CalendarConfig) -> tuple[pd.DataFrame, dict, pd.DataFrame]:
    """Build first-evidence→export-end calendar rows; unknown exposure stays NaN."""
    s, w = source.sessions.copy(), source.wellness.copy()
    keys = ["athlete_id", "date"]
    if w.duplicated(keys).any():
        raise ValueError("Duplicate wellness keys; conflicts are never silently averaged")
    if (w[WELLNESS].notna().any(axis=1) & ~w.wellness_reported).any():
        raise ValueError("Usable wellness values require a source report")
    s["_pair"] = s.duration_valid & s.rpe_valid
    s["_missing_positive_rpe"] = s.duration_valid & s.duration_min.gt(0) & ~s.rpe_valid
    s["_dr"] = (s.duration_min * s.rpe).where(s._pair)
    s["_dv"] = s.duration_min.where(s._pair)
    grouped = s.groupby(keys, sort=True)
    aggregates = grouped.agg(
        source_record_count=("source_record", "size"),
        duration_count=("duration_min", "count"),
        valid_pair_count=("_pair", "sum"),
        rpe_count=("rpe", "count"),
        rpe_mean=("rpe", "mean"),
        missing_positive_rpe=("_missing_positive_rpe", "sum"),
    )
    aggregates["_duration_sum"] = grouped.duration_min.sum(min_count=1)
    aggregates["_dr"] = grouped._dr.sum(min_count=1)
    aggregates["_dv"] = grouped._dv.sum(min_count=1)
    aggregates["session_count"] = aggregates.source_record_count.astype(float)
    aggregates["session_count_valid"] = True
    aggregates["duration_valid"] = aggregates.duration_count.eq(aggregates.source_record_count)
    # A zero-duration record has zero weight; missing RPE there is harmless.
    aggregates["rpe_valid"] = (aggregates.duration_valid & aggregates.missing_positive_rpe.eq(0)
                               & (aggregates._duration_sum.gt(0) | aggregates.rpe_count.gt(0)))
    ratio = aggregates._dr / aggregates._dv.replace(0, np.nan)
    ratio = ratio.where(aggregates._dv.gt(0), aggregates.rpe_mean)
    aggregates["reported_duration_min"] = aggregates._duration_sum.where(aggregates.duration_valid)
    aggregates["duration_weighted_rpe"] = ratio.where(aggregates.rpe_valid)
    aggregates["reported_duration_partial_sum"] = aggregates._duration_sum
    aggregates["duration_weighted_rpe_partial"] = ratio
    aggregates["zero_duration_day"] = aggregates.duration_valid & aggregates._duration_sum.eq(0)
    keep = ["source_record_count", *TRAINING_VALUES, *TRAINING_MASKS, "zero_duration_day",
            "reported_duration_partial_sum", "duration_weighted_rpe_partial"]
    aggregates = aggregates[keep].reset_index()
    evidence = pd.concat([s[keys], w.loc[w.wellness_reported, keys]], ignore_index=True)
    starts = evidence.groupby("athlete_id").date.min()
    pieces = []
    for aid in sorted(starts.index):
        pieces.append(pd.DataFrame({"athlete_id": aid, "date": pd.date_range(starts[aid], source.export_dates.max())}))
    if not pieces:
        raise ValueError("No observed session/wellness reports in export")
    day = pd.concat(pieces, ignore_index=True)
    day = day.merge(source.athletes, on="athlete_id", validate="many_to_one")
    day = day.merge(aggregates, on=keys, how="left", validate="one_to_one")
    day = day.merge(w, on=keys, how="left", validate="one_to_one")
    day = day.sort_values(keys).reset_index(drop=True)
    day.insert(0, "day_index", np.arange(len(day), dtype="int64"))
    day["source_record_count"] = day.source_record_count.fillna(0).astype("int32")
    day["training_observed"] = day.source_record_count.gt(0)
    for c in [*TRAINING_MASKS, "zero_duration_day", "wellness_reported"]:
        day[c] = day[c].fillna(False).astype(bool)
    for v in WELLNESS:
        day[f"obs_{v}"] = day[v].notna()
    day["wellness_observed"] = day[WELLNESS_MASKS].any(axis=1)
    day["wellness_complete"] = day[WELLNESS_MASKS].all(axis=1)
    for modality, flag in [("training", day.training_observed), ("wellness", day.wellness_observed)]:
        seen, uncapped, capped, bounded = _report_gap(day, flag, cfg.days_since_cap)
        day[f"{modality}_seen"] = seen
        day[f"days_since_{modality}_uncapped"] = uncapped
        day[f"days_since_{modality}"] = capped
        day[f"bounded_log_gap_{modality}"] = bounded
    day["both_missing"] = ~day.training_observed & ~day.wellness_observed
    # QA only: empty JSON collection sums to0, not a claim of zero real exposure.
    srpe = grouped.supplied_srpe.sum(min_count=1).rename("json_srpe_sum")
    srpe_valid = grouped.supplied_srpe.count().eq(grouped.size()).rename("json_srpe_complete")
    comparison = source.daily_load.merge(pd.concat([srpe, srpe_valid], axis=1).reset_index(), on=keys, how="left")
    absent = comparison.json_srpe_complete.isna()
    comparison.loc[absent, "json_srpe_sum"] = 0.
    comparison["json_srpe_complete"] = comparison.json_srpe_complete.fillna(True).astype(bool)
    comparison["difference"] = (comparison.supplied_daily_load - comparison.json_srpe_sum).where(comparison.json_srpe_complete)
    discrepancies = comparison.loc[comparison.difference.abs().gt(1e-6)].copy()
    quality = {**source.quality, "roster_athletes": len(source.athletes),
               "calendar_athletes": day.athlete_id.nunique(), "calendar_days": len(day),
               "athletes_without_evidence": sorted(set(source.athletes.athlete_id) - set(day.athlete_id)),
               "session_days": int(day.training_observed.sum()),
               "wellness_days": int(day.wellness_observed.sum()),
               "complete_wellness_days": int(day.wellness_complete.sum()),
               "partial_wellness_days": int((day.wellness_observed & ~day.wellness_complete).sum()),
               "unusable_wellness_reports": int((day.wellness_reported & ~day.wellness_observed).sum()),
               "unknown_training_days": int((~day.training_observed).sum()),
               "zero_duration_days": int(day.zero_duration_day.sum()),
               "supplied_load_discrepancy_cells": len(discrepancies)}
    validate_calendar_days(day)
    return day, quality, discrepancies


def validate_calendar_days(day):
    if day.empty or not day.index.equals(pd.RangeIndex(len(day))):
        raise ValueError("Calendar table must be nonempty with RangeIndex")
    if not np.array_equal(day.day_index.to_numpy(), np.arange(len(day))):
        raise ValueError("day_index must be the stable row index")
    if day.duplicated(["athlete_id", "date"]).any():
        raise ValueError("Duplicate athlete-day")
    for _, g in day.groupby("athlete_id", sort=False):
        dates = g.date.to_numpy(dtype="datetime64[D]")
        if not np.all(np.diff(dates) == np.timedelta64(1, "D")):
            raise ValueError("Calendar rows must include every day in chronological order")
    absent = ~day.training_observed
    if not day.loc[absent, TRAINING_VALUES].isna().all().all() or day.loc[absent, TRAINING_MASKS].any().any():
        raise ValueError("Unreported training must remain unknown, never observed zero/rest")
    if not day.training_observed.eq(day.source_record_count.gt(0)).all():
        raise ValueError("Training availability differs from source records")
    if not day.wellness_observed.eq(day[WELLNESS].notna().any(axis=1)).all():
        raise ValueError("Wellness availability differs from valid values")
    if not np.array_equal(day[TRAINING_VALUES].notna().to_numpy(), day[TRAINING_MASKS].to_numpy()):
        raise ValueError("Training validity masks differ from complete aggregates")
    if not np.array_equal(day[WELLNESS].notna().to_numpy(), day[WELLNESS_MASKS].to_numpy()):
        raise ValueError("Wellness feature masks differ from valid values")
    if not day.wellness_complete.eq(day[WELLNESS].notna().all(axis=1)).all():
        raise ValueError("Wellness completeness differs from valid values")


def assign_calendar_split(dates: pd.Series, cfg: CalendarConfig) -> np.ndarray:
    dates = pd.to_datetime(dates)
    result = np.full(len(dates), "out", dtype=object)
    result[dates.between(cfg.train_start, cfg.train_end).to_numpy()] = "train"
    for split, start, end in [("val", cfg.val_start, cfg.val_end), ("test", cfg.test_start, cfg.test_end)]:
        in_range = dates.between(start, end).to_numpy()
        result[in_range] = split
        result[in_range & (dates < _iso_day(start) + pd.Timedelta(days=cfg.purge)).to_numpy()] = "purged"
    return result


def build_window_manifest(day: pd.DataFrame, cfg: CalendarConfig) -> pd.DataFrame:
    """All complete-target H-position windows, with two explicit cohort flags."""
    validate_calendar_days(day)
    H = cfg.history_days
    hist, target = [], []
    for _, group in day.groupby("athlete_id", sort=False):
        ids = group.day_index.to_numpy()
        candidates = np.flatnonzero(group.wellness_complete.to_numpy())
        candidates = candidates[candidates >= H]
        if len(candidates):
            hist.append(ids[candidates[:, None] + np.arange(-H, 0)[None, :]])
            target.append(ids[candidates])
    h = np.concatenate(hist) if hist else np.empty((0, H), dtype="int64")
    t = np.concatenate(target) if target else np.empty(0, dtype="int64")
    windows = day.iloc[t][["athlete_id", "team", "date"]].reset_index(drop=True).rename(columns={"date": "target_date"})
    windows["target_day_index"] = t
    windows["window_id"] = [f"{aid}|{date:%Y-%m-%d}|H{H}" for aid, date in zip(windows.athlete_id, windows.target_date)]
    windows["history_start"] = day.date.to_numpy()[h[:, 0]]
    windows["history_end"] = day.date.to_numpy()[h[:, -1]]
    for i in range(H):
        windows[f"history_{i+1:02d}_day_index"] = h[:, i]
        windows[f"history_{i+1:02d}_date"] = day.date.to_numpy()[h[:, i]]
    windows["n_training_days"] = day.training_observed.to_numpy()[h].sum(axis=1)
    windows["n_wellness_days"] = day.wellness_observed.to_numpy()[h].sum(axis=1)
    windows["n_complete_wellness_days"] = day.wellness_complete.to_numpy()[h].sum(axis=1)
    windows["n_empty_days"] = day.both_missing.to_numpy()[h].sum(axis=1)
    windows["cohort_inclusive"] = windows.n_wellness_days.gt(0)
    windows["cohort_training_present"] = windows.cohort_inclusive & windows.n_training_days.gt(0)
    windows["cohort_no_training_history"] = windows.cohort_inclusive & windows.n_training_days.eq(0)
    windows["split"] = assign_calendar_split(windows.target_date, cfg)
    validate_window_manifest(day, windows, cfg)
    return windows


def validate_window_manifest(day, windows, cfg):
    """Check each source row/date/ID, target eligibility, counts and purge."""
    validate_calendar_days(day)
    H = cfg.history_days
    if windows.window_id.duplicated().any() or windows.duplicated(["athlete_id", "target_date"]).any():
        raise ValueError("Duplicate forecast keys")
    h = windows[[f"history_{i+1:02d}_day_index" for i in range(H)]].to_numpy()
    t = windows.target_day_index.to_numpy()
    if not np.issubdtype(h.dtype, np.integer) or not np.issubdtype(t.dtype, np.integer):
        raise ValueError("Manifest indices must be integers")
    if (h < 0).any() or (h >= len(day)).any() or (t < 0).any() or (t >= len(day)).any():
        raise ValueError("Manifest index outside calendar table; padding is forbidden")
    ids = day.athlete_id.to_numpy()
    dates = day.date.to_numpy(dtype="datetime64[D]")
    target_dates = windows.target_date.to_numpy(dtype="datetime64[D]")
    if not np.all(ids[h] == windows.athlete_id.to_numpy()[:, None]) or not np.all(ids[t] == windows.athlete_id):
        raise ValueError("History/target crosses athlete IDs")
    if not np.array_equal(windows.team, day.team.to_numpy()[t]):
        raise ValueError("Manifest team differs from explicit source ID metadata")
    canonical_ids = [f"{aid}|{date:%Y-%m-%d}|H{H}" for aid, date in zip(windows.athlete_id, windows.target_date)]
    if list(windows.window_id) != canonical_ids:
        raise ValueError("Window identity disagrees with athlete/date/history")
    expected = target_dates[:, None] + np.arange(-H, 0).astype("timedelta64[D]")[None, :]
    if not np.array_equal(dates[h], expected) or not np.array_equal(dates[t], target_dates):
        raise ValueError("History is not the exact preceding H calendar dates")
    if not np.all(day.wellness_complete.to_numpy()[t]):
        raise ValueError("Incomplete future wellness cannot be a V0 target")
    for i in range(H):
        if not np.array_equal(windows[f"history_{i+1:02d}_date"].to_numpy(dtype="datetime64[D]"), expected[:, i]):
            raise ValueError("Serialized history dates differ from source indices")
    if not np.array_equal(windows.history_start.to_numpy(dtype="datetime64[D]"), expected[:, 0]) or not np.array_equal(windows.history_end.to_numpy(dtype="datetime64[D]"), expected[:, -1]):
        raise ValueError("History endpoints differ from source dates")
    nt = day.training_observed.to_numpy()[h].sum(1)
    nw = day.wellness_observed.to_numpy()[h].sum(1)
    if not np.array_equal(nt, windows.n_training_days) or not np.array_equal(nw, windows.n_wellness_days):
        raise ValueError("Availability counts differ from history records")
    if not np.array_equal(windows.n_empty_days, day.both_missing.to_numpy()[h].sum(1)) or not np.array_equal(windows.n_complete_wellness_days, day.wellness_complete.to_numpy()[h].sum(1)):
        raise ValueError("Completeness/empty-day counts differ from history records")
    for key, values in [("cohort_inclusive", nw > 0), ("cohort_training_present", (nw > 0) & (nt > 0)), ("cohort_no_training_history", (nw > 0) & (nt == 0))]:
        if not np.array_equal(windows[key], values):
            raise ValueError(f"Invalid cohort flag: {key}")
    if not np.array_equal(windows.split, assign_calendar_split(windows.target_date, cfg)):
        raise ValueError("Split labels disagree with target dates/purge")
    for split, start in [("train", cfg.train_start), ("val", cfg.val_start), ("test", cfg.test_start)]:
        selection = windows.split.eq(split).to_numpy()
        if selection.any() and (expected[selection, 0] < np.datetime64(start)).any():
            raise ValueError(f"{split} history crosses its date boundary")


def cohort_counts(windows):
    rows = []
    for split in ["train", "val", "test", "purged", "out"]:
        g = windows.loc[windows.split.eq(split)]
        for cohort in ["inclusive", "training_present", "no_training_history"]:
            c = g.loc[g[f"cohort_{cohort}"]]
            rows.append({"split": split, "cohort": cohort, "windows": len(c), "athletes": c.athlete_id.nunique(),
                         "first_target": c.target_date.min(), "last_target": c.target_date.max()})
    return pd.DataFrame(rows)


def athlete_folds(athletes, k=5):
    if k < 3 or athletes.athlete_id.duplicated().any():
        raise ValueError("Need >=3 folds and unique athlete IDs")
    allocation = {}
    for _, group in athletes.groupby("team"):
        ids = sorted(group.athlete_id, key=lambda aid: hashlib.sha256(("synth-v0-heldout-0|" + aid).encode()).hexdigest())
        allocation.update({aid: i % k for i, aid in enumerate(ids)})
    return [{"fold": f, "train": sorted(a for a, v in allocation.items() if v not in [f, (f+1) % k]),
             "val": sorted(a for a, v in allocation.items() if v == (f+1) % k),
             "test": sorted(a for a, v in allocation.items() if v == f)} for f in range(k)]


def intersect_athlete_fold(windows, fold):
    sets = {key: set(fold[key]) for key in ["train", "val", "test"]}
    if any(sets[a] & sets[b] for a, b in [("train", "val"), ("train", "test"), ("val", "test")]):
        raise ValueError("Athlete fold sets overlap")
    result = np.full(len(windows), "out", dtype=object)
    for split in ["train", "val", "test"]:
        select = windows.split.eq(split) & windows.athlete_id.isin(sets[split])
        result[select.to_numpy()] = split
    result[windows.split.eq("purged").to_numpy()] = "purged"
    return result


def training_day_mask(day, cfg, fold=None):
    """Future scalers must use this unique-day mask, never complete windows."""
    mask = day.date.between(cfg.train_start, cfg.train_end)
    if fold is not None:
        mask &= day.athlete_id.isin(fold["train"])
    return mask.to_numpy()
