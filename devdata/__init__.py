"""Development data access for this repository: date guard, frozen-builder loader, path redirection.

data_dev/ holds ONLY records with event dates <= 2021-09-30 (the test period was physically removed; see
data_dev/MANIFEST.json). Every new piece of code must load data through this module. The guard refuses any
target or calendar date >= 2021-10-01 even though no such data exists here (belt and braces).

    import devdata
    devdata.activate()                 # redirect frozen-code data paths to data_dev/ (+ guard check)
    train, val, scaler, checks = devdata.load_windows()   # frozen builders; equal to the frozen packs
"""
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA_DEV = ROOT / "data_dev"
PIPELINE = DATA_DEV / "pipeline_h7"
PACKS = DATA_DEV / "packs"
RAW = DATA_DEV / "subjective" / "subjective"
CUTOFF = np.datetime64("2021-10-01")          # first forbidden date (test purge + test period)
TRAIN_END, VAL_START, VAL_END = np.datetime64("2021-06-30"), np.datetime64("2021-07-08"), np.datetime64("2021-09-30")
_ACTIVE = False


class TestPeriodRefused(RuntimeError):
    pass


def guard_dates(dates, what="dates"):
    """Refuse any date >= 2021-10-01. Returns the dates as datetime64[D]."""
    d = np.asarray(dates).astype("datetime64[D]")
    if d.size and d.max() >= CUTOFF:
        raise TestPeriodRefused(f"{what}: {int((d >= CUTOFF).sum())} value(s) on/after 2021-10-01 (max {d.max()}); refused")
    return d


def _calendar_max_date():
    path = PIPELINE / "athlete_days.csv"
    with open(path, encoding="utf-8") as f:
        header = f.readline().rstrip("\r\n").split(",")
        di = header.index("date")
        return max(line.split(",", di + 1)[di] for line in f)


def activate():
    """Point the frozen code's data paths at data_dev/ and check the guard. Idempotent."""
    global _ACTIVE
    if _ACTIVE:
        return
    guard_dates([_calendar_max_date()], "data_dev calendar")
    from confirmation import inference
    inference.PIPELINE = PIPELINE
    inference.DEV_TENSORS = PACKS / "validation_tensors.npz"
    _ACTIVE = True


def frozen_scaler():
    from confirmation import inference
    from synth_v0.calendar_features import DayStandardizer
    return DayStandardizer.from_dict(json.loads(inference.NORMALIZER.read_text()))


def load_calendar():
    """Frozen calendar rows from data_dev (already <= 2021-09-30), via the frozen dev reader."""
    activate()
    from confirmation import inference
    day, info = inference.dev_calendar()
    guard_dates(day.date.to_numpy(), "calendar")
    return day, info


def load_windows(verify=True):
    """Train (targets <= 2021-06-30) and validation (2021-07-08..09-30) windows built by the frozen builders."""
    from confirmation import inference
    from synth_v0.calendar_features import CalendarWindows, gather_windows
    from synth_v0.calendar_pipeline import build_window_manifest
    day, info = load_calendar()
    cfg = inference.frozen_cfg()
    manifest = build_window_manifest(day, cfg)
    scaler = frozen_scaler()
    tr = manifest[manifest.cohort_inclusive & manifest.split.eq("train")].reset_index(drop=True)
    va = manifest[manifest.cohort_inclusive & manifest.split.eq("val")].reset_index(drop=True)
    train, val = gather_windows(day, tr, scaler, cfg), gather_windows(day, va, scaler, cfg)
    td = guard_dates(train.target_date, "train targets")
    vd = guard_dates(val.target_date, "validation targets")
    assert td.max() <= TRAIN_END and vd.min() >= VAL_START and vd.max() <= VAL_END
    checks = {**info, "train_windows": int(len(td)), "val_windows": int(len(vd)),
              "val_athletes": int(len(np.unique(val.athlete_id)))}
    if verify:
        for name, w in (("train", train), ("validation", val)):
            with np.load(PACKS / f"{name}_tensors.npz", allow_pickle=False) as z:
                same = all(np.array_equal(getattr(w, k), z[k], equal_nan=np.issubdtype(z[k].dtype, np.floating))
                           for k in CalendarWindows.__dataclass_fields__)
            checks[f"{name}_equals_frozen_pack"] = bool(same)
            if not same:
                raise RuntimeError(f"{name} windows differ from the frozen pack")
    return train, val, scaler, checks
