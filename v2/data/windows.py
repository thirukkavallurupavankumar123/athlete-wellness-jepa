"""V2 windows: V1's eligible target set with H-day calendar histories (default 28).

Eligibility (V1, DECISIONS 2): day u has all seven answers observed; the athlete has >= 7 calendar rows before u;
>= 1 wellness-observed day in u-7..u-1. Purge and history length are independent (DECISIONS 1).

History positions u-H..u-1 keep their calendar slot. Positions before the athlete's first record are "not yet
seen": values 0 (placeholder), all masks / observed / seen flags 0, gap placeholder log1p(28), not_yet_seen = 1.
Day u is never an input; it supplies only the target.
"""
from dataclasses import dataclass, fields

import numpy as np

import devdata

from .calendar import GAP_CAP, MASKS, VALUES
from .folds import Fold
from .normalize import FoldScaler, rolling_mean_7d

ELIG_HISTORY = 7       # V1 eligibility: >= 7 preceding calendar rows, >= 1 wellness day in u-7..u-1
PB_DAYS = 28           # personal-baseline window u-28..u-1 (DECISIONS 3)
PB_MIN_OBS = 7
PB_SD_FLOOR = 0.25


def eligible_targets(day):
    """Row indices of all eligible target days (any date; split assignment is done by Fold.segments)."""
    pos = day["pos"].to_numpy()
    wo = day["wellness_observed"].to_numpy(bool)
    complete = day["wellness_complete"].to_numpy(bool)
    cand = np.flatnonzero(complete & (pos >= ELIG_HISTORY))
    recent = np.zeros(len(cand), bool)
    for k in range(1, ELIG_HISTORY + 1):
        recent |= wo[cand - k]          # pos >= 7 guarantees same athlete
    return cand[recent]


@dataclass
class WindowSet:
    # inputs (history oldest -> newest, position H-1 = day u-1)
    train_val: np.ndarray       # [N,H,3] standardized, 0 where missing
    train_mask: np.ndarray      # [N,H,3]
    well_val: np.ndarray        # [N,H,7]
    well_mask: np.ndarray       # [N,H,7]
    flags: np.ndarray           # [N,H,4] training_observed, wellness_observed, training_seen, wellness_seen
    gap_log: np.ndarray         # [N,H,2] log1p(days since, capped 28); placeholder log1p(28) when unseen
    gap_days: np.ndarray        # [N,H,2] the integer days since (capped 28; 28 when unseen)
    not_yet_seen: np.ndarray    # [N,H]
    pb_dev: np.ndarray          # [N,H,10] (z - personal mean) / personal sd, 0 where missing
    pb_mean: np.ndarray         # [N,10] standardized units
    pb_sd: np.ndarray           # [N,10]
    pb_count: np.ndarray        # [N,10] observed days in u-28..u-1
    pb_fallback: np.ndarray     # [N,10] True when count < 7 (population values used)
    baseline_raw: np.ndarray    # [N,7] V1 7-day mean with fallbacks
    baseline_std: np.ndarray    # [N,7]
    # targets and keys
    y_raw: np.ndarray           # [N,7]
    y_std: np.ndarray           # [N,7]
    athlete_id: np.ndarray
    team: np.ndarray
    target_date: np.ndarray     # datetime64[D]
    row: np.ndarray             # calendar row index of day u

    def __len__(self):
        return len(self.y_raw)

    def subset(self, mask):
        return WindowSet(**{f.name: getattr(self, f.name)[mask] for f in fields(self)})

    def last(self, h):
        """Same windows with only the last h history days (personal-baseline stats stay over 28 days)."""
        out = {f.name: getattr(self, f.name) for f in fields(self)}
        for k in ("train_val", "train_mask", "well_val", "well_mask", "flags", "gap_log", "gap_days", "not_yet_seen", "pb_dev"):
            out[k] = out[k][:, -h:]
        return WindowSet(**out)

    @property
    def keys(self):
        return np.array([f"{a}|{d}" for a, d in zip(self.athlete_id, self.target_date.astype(str))])


def build(day, rows, scaler: FoldScaler, history=28):
    """Gather windows for target rows `rows` of the prepared calendar `day`."""
    if history < ELIG_HISTORY or history > PB_DAYS:
        raise ValueError("history must be 7..28 days")
    rows = np.asarray(rows, np.int64)
    pos = day["pos"].to_numpy()
    if (pos[rows] < ELIG_HISTORY).any():
        raise ValueError("ineligible target rows")
    W = max(history, PB_DAYS)
    off = np.arange(-W, 0)
    idx = rows[:, None] + off[None, :]                       # [N, W]
    valid = off[None, :] >= -pos[rows][:, None]              # position inside the athlete's calendar
    safe = np.where(valid, idx, 0)

    x = day[VALUES].to_numpy(float)[safe]                    # [N, W, 10]
    m = day[MASKS].to_numpy(bool)[safe] & valid[..., None]
    x = np.where(m, x, np.nan)
    z = scaler.standardize(x)
    zf = np.where(m, z, 0.0)
    flags = np.stack([day[c].to_numpy(bool)[safe] for c in
                      ("training_observed", "wellness_observed", "training_seen", "wellness_seen")], -1) & valid[..., None]
    gaps = np.stack([day[c].to_numpy()[safe] for c in ("days_since_training", "days_since_wellness")], -1)
    gaps = np.where(flags[..., 2:4], np.minimum(gaps, GAP_CAP), GAP_CAP)
    gap_log = np.log1p(gaps.astype(float))

    # personal baseline over u-28..u-1 in standardized units
    zp, mp = z[:, -PB_DAYS:], m[:, -PB_DAYS:]
    cnt = mp.sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        mu = np.where(cnt > 0, np.nansum(np.where(mp, zp, 0.0), 1) / np.maximum(cnt, 1), 0.0)
        var = np.where(cnt > 0, (np.where(mp, (zp - mu[:, None]) ** 2, 0.0)).sum(1) / np.maximum(cnt, 1), 0.0)
    fb = cnt < PB_MIN_OBS
    pmean = np.where(fb, 0.0, mu)
    psd = np.where(fb, 1.0, np.maximum(np.sqrt(var), PB_SD_FLOOR))
    dev = np.where(m, (z - pmean[:, None]) / psd[:, None], 0.0)

    athletes = day["athlete_id"].to_numpy(str)[rows]
    base = rolling_mean_7d(x[:, -7:, 3:], athletes, scaler)
    y = day[VALUES[3:]].to_numpy(float)[rows]
    if not np.isfinite(y).all():
        raise ValueError("incomplete target")
    target_date = devdata.guard_dates(day["date"].to_numpy()[rows], "targets")
    devdata.guard_dates(day["date"].to_numpy()[safe[valid]], "history")
    sl = slice(W - history, W)
    f32 = lambda a: np.ascontiguousarray(a[:, sl], np.float32)
    return WindowSet(
        train_val=f32(zf[..., :3]), train_mask=f32(m[..., :3]), well_val=f32(zf[..., 3:]), well_mask=f32(m[..., 3:]),
        flags=f32(flags), gap_log=f32(gap_log), gap_days=np.ascontiguousarray(gaps[:, sl], np.int16), not_yet_seen=np.ascontiguousarray(~valid[:, sl]),
        pb_dev=f32(dev), pb_mean=pmean, pb_sd=psd, pb_count=cnt, pb_fallback=fb,
        baseline_raw=base, baseline_std=(base - scaler.wellness_mean) / scaler.wellness_scale,
        y_raw=y, y_std=(y - scaler.wellness_mean) / scaler.wellness_scale,
        athlete_id=athletes, team=day["team"].to_numpy(str)[rows], target_date=target_date, row=rows)


@dataclass
class FoldData:
    fold: Fold
    scaler: FoldScaler
    train: WindowSet            # whole training side
    eval: WindowSet
    inner_fit: np.ndarray       # masks over `train`
    inner_slice: np.ndarray

    @property
    def target_sd(self):
        return self.scaler.wellness_scale


def load_fold(day, fold: Fold, history=28):
    rows = eligible_targets(day)
    seg = fold.segments(day["date"].to_numpy()[rows])
    scaler = FoldScaler.fit(day, fold.train_end)
    tr = build(day, rows[seg["train"]], scaler, history)
    ev = build(day, rows[seg["eval"]], scaler, history)
    s2 = fold.segments(tr.target_date)
    return FoldData(fold, scaler, tr, ev, s2["inner_fit"], s2["inner_slice"])
