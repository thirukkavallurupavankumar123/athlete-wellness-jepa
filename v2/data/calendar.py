"""Calendar rows for V2, loaded through devdata (date guard on every date).

The calendar is the frozen athlete-day table (one row per athlete per day from the athlete's first evidence to the
export end; development copy <= 2021-09-30). V2 uses only its raw values and observation masks and re-derives
everything else (seen flags, gaps) itself.
"""
import numpy as np
import pandas as pd

import devdata

TRAINING = ["session_count", "reported_duration_min", "duration_weighted_rpe"]
TRAINING_MASKS = ["session_count_valid", "duration_valid", "rpe_valid"]
WELLNESS = ["readiness", "fatigue", "sleep_duration", "sleep_quality", "stress", "soreness", "mood"]
WELLNESS_MASKS = [f"obs_{v}" for v in WELLNESS]
VALUES = TRAINING + WELLNESS          # 10 numerical features, order used everywhere in V2
MASKS = TRAINING_MASKS + WELLNESS_MASKS
GAP_CAP = 28
REQUIRED = ["athlete_id", "team", "date", *VALUES, *MASKS, "training_observed", "wellness_observed"]


def load():
    """Development calendar via devdata (guarded), with V2-derived columns."""
    day, _ = devdata.load_calendar()
    return prepare(day)


def prepare(day):
    """Validate the raw contract and derive seen flags and integer gaps (V2 re-implementation)."""
    missing = [c for c in REQUIRED if c not in day.columns]
    if missing:
        raise ValueError(f"calendar lacks {missing}")
    d = day[REQUIRED].copy()
    d["date"] = pd.to_datetime(d["date"]).astype("datetime64[s]")
    devdata.guard_dates(d["date"].to_numpy(), "calendar")
    d = d.sort_values(["athlete_id", "date"], kind="mergesort").reset_index(drop=True)
    x = d[VALUES].to_numpy(float)
    m = d[MASKS].to_numpy(bool)
    if not np.array_equal(np.isfinite(x), m):
        raise ValueError("values must be finite exactly where masks are 1")
    if not np.array_equal(d.wellness_observed.to_numpy(bool), m[:, 3:].any(1)):
        raise ValueError("wellness_observed differs from the wellness masks")
    if (m[:, :3].any(1) & ~d.training_observed.to_numpy(bool)).any():
        raise ValueError("training values on a day without a session record")
    for _, g in d.groupby("athlete_id", sort=False):
        if not (np.diff(g.date.to_numpy()).astype("timedelta64[D]") == np.timedelta64(1, "D")).all():
            raise ValueError("calendar must be contiguous per athlete")
    d["wellness_complete"] = m[:, 3:].all(1)
    d["pos"] = d.groupby("athlete_id", sort=False).cumcount().astype("int64")   # rows since first record
    for mod in ("training", "wellness"):
        seen, gap = _seen_gap(d, d[f"{mod}_observed"].to_numpy(bool))
        d[f"{mod}_seen"] = seen
        d[f"days_since_{mod}"] = gap     # integer, capped at GAP_CAP; GAP_CAP placeholder when unseen
    return d


def _seen_gap(d, observed):
    """Days since the last observed day (0 on an observed day), capped; per athlete; same-day counts as seen."""
    n = len(d)
    seen = np.zeros(n, bool)
    gap = np.full(n, GAP_CAP, np.int64)
    pos = d["pos"].to_numpy()
    last = -1
    for i in range(n):
        if pos[i] == 0:
            last = -1
        if observed[i]:
            last = pos[i]
        if last >= 0:
            seen[i] = True
            gap[i] = min(pos[i] - last, GAP_CAP)
    return seen, gap
