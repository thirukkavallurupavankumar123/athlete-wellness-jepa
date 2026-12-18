"""PMData folds, fold scalers and window sets (protocol §3.3, §4.2, §5).

V2's Fold / FoldScaler / load_fold hard-code TRAIN_START = 2020-01-01; PMData starts in November 2019. These classes keep
V2's definitions with an optional lower bound (None for PMData). With train_start = V2's TRAIN_START and the V2 inner
slice (42 days) they are bit-identical to V2 on the SoccerMon development calendar (tests/test_pmdata_checks.py).
Every scaler (the 10 calendar values and the 6 Fitbit features) is fitted on the fold's training-side calendar rows only.
"""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

import devdata
from v2.data.calendar import MASKS, VALUES, WELLNESS
from v2.data.normalize import FoldScaler
from v2.data.windows import FoldData, build, eligible_targets

from .calendar import FITBIT

DAY = np.timedelta64(1, "D")
PURGE_DAYS, INNER_GAP, PM_INNER_DAYS, H = 7, 8, 21, 14
CLIP = 5.0


@dataclass(frozen=True)
class PMFold:
    """kind "A": rolling origin (train_end, eval_start, eval_end). kind "B": leave-participants-out (test group,
    study end E; training side = the other participants, inner slice = their last inner_days days up to E)."""
    name: str
    kind: str
    train_end: np.datetime64 = None
    eval_start: np.datetime64 = None
    eval_end: np.datetime64 = None
    test_ids: tuple = ()
    inner_days: int = PM_INNER_DAYS
    train_start: np.datetime64 = None
    inner_gap: int = INNER_GAP

    def __post_init__(self):
        if self.kind == "A":
            devdata.guard_dates([self.train_end, self.eval_start, self.eval_end], f"fold {self.name}")
            if not (self.train_end < self.eval_start <= self.eval_end):
                raise ValueError("fold dates out of order")
            if self.eval_start - self.train_end - DAY < np.timedelta64(PURGE_DAYS, "D"):
                raise ValueError("purge shorter than 7 days")
        elif self.kind == "B":
            devdata.guard_dates([self.train_end], f"fold {self.name}")
            if not self.test_ids:
                raise ValueError("fold B needs a test group")
        else:
            raise ValueError(self.kind)

    @property
    def inner_start(self):
        return self.train_end - np.timedelta64(self.inner_days - 1, "D")

    @property
    def inner_fit_end(self):
        return self.inner_start - np.timedelta64(self.inner_gap, "D")

    def segments(self, target_dates, athlete_ids):
        d = devdata.guard_dates(target_dates, f"fold {self.name} targets")
        ids = np.asarray(athlete_ids).astype(str)
        if self.kind == "A":
            lo = np.ones(len(d), bool) if self.train_start is None else d >= self.train_start
            train = lo & (d <= self.train_end)
            ev = (d >= self.eval_start) & (d <= self.eval_end)
        else:
            test = np.isin(ids, list(self.test_ids))
            train, ev = ~test & (d <= self.train_end), test & (d <= self.train_end)
        return {"train": train, "eval": ev, "inner_fit": train & (d <= self.inner_fit_end),
                "inner_slice": train & (d >= self.inner_start)}

    def train_rows(self, day):
        """Calendar rows on the training side (scalers and fallbacks are fitted on these only)."""
        d = day["date"].to_numpy().astype("datetime64[D]")
        if self.kind == "A":
            lo = np.ones(len(d), bool) if self.train_start is None else d >= self.train_start
            return lo & (d <= self.train_end)
        return ~np.isin(day["athlete_id"].to_numpy(str), list(self.test_ids)) & (d <= self.train_end)


def fit_scaler(day, rows, train_end):
    """FoldScaler.fit's definitions on an explicit training-row mask (no TRAIN_START)."""
    r = day.loc[rows]
    if r.empty:
        raise ValueError("no training calendar rows")
    x = r[VALUES].to_numpy(float)
    if not np.array_equal(np.isfinite(x), r[MASKS].to_numpy(bool)):
        raise ValueError("mask/value mismatch")
    if (np.isfinite(x).sum(0) == 0).any():
        raise ValueError("a feature has no training observation")
    mean, sd = np.nanmean(x, 0), np.nanstd(x, 0, ddof=0)
    return FoldScaler(mean, np.where(sd < 1e-6, 1.0, sd), r.groupby("athlete_id")[WELLNESS].mean(),
                      np.datetime64(train_end, "D"))


def load_fold(day, fold, history=H):
    rows = eligible_targets(day)
    dates, ids = day["date"].to_numpy()[rows], day["athlete_id"].to_numpy(str)[rows]
    seg = fold.segments(dates, ids)
    scaler = fit_scaler(day, fold.train_rows(day), fold.train_end)
    tr = build(day, rows[seg["train"]], scaler, history)
    ev = build(day, rows[seg["eval"]], scaler, history)
    s2 = fold.segments(tr.target_date, tr.athlete_id)
    return FoldData(fold, scaler, tr, ev, s2["inner_fit"], s2["inner_slice"])


# ---------------------------------------------------------------- Fitbit (M1)
def align_fitbit(day, fb):
    """Fitbit frame -> [n_rows, 6] raw values aligned to the prepared calendar's row order (NaN = not valid)."""
    key = lambda a, d: pd.Series(a).astype(str) + "|" + pd.to_datetime(pd.Series(d)).dt.strftime("%Y-%m-%d")  # noqa: E731
    f = fb.set_index(key(fb.athlete_id.to_numpy(), fb.date.to_numpy()).to_numpy())[FITBIT]
    out = f.reindex(key(day.athlete_id.to_numpy(), day.date.to_numpy()).to_numpy()).to_numpy(float)
    if len(out) != len(day) or len(f) != len(day):
        raise ValueError("Fitbit frame does not match the calendar")
    return out


@dataclass
class FitbitScaler:
    mean: np.ndarray
    scale: np.ndarray
    n_train: np.ndarray = field(default=None)

    @classmethod
    def fit(cls, raw, rows):
        x = raw[rows]
        n = np.isfinite(x).sum(0)
        with np.errstate(all="ignore"):
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                mean, sd = np.nanmean(x, 0), np.nanstd(x, 0, ddof=0)
        mean = np.where(n > 0, mean, 0.0)
        sd = np.where((n > 0) & (sd >= 1e-6), sd, 1.0)
        return cls(mean, sd, n)

    def transform(self, raw):
        """-> (standardized values clipped to [-5, 5], 0 where not valid; masks)."""
        m = np.isfinite(raw)
        z = np.clip((raw - self.mean) / self.scale, -CLIP, CLIP)
        return np.where(m, z, 0.0), m


def fitbit_windows(day, rows, z, m, history=H):
    """[N, H, 12] = 6 standardized values + 6 masks for history days u-H..u-1 (0 before the first record)."""
    rows = np.asarray(rows, np.int64)
    pos = day["pos"].to_numpy()
    off = np.arange(-history, 0)
    valid = off[None, :] >= -pos[rows][:, None]
    safe = np.where(valid, rows[:, None] + off[None, :], 0)
    vals = np.where(valid[..., None], z[safe], 0.0)
    masks = m[safe] & valid[..., None]
    return np.concatenate([vals, masks.astype(float)], -1).astype(np.float32)
