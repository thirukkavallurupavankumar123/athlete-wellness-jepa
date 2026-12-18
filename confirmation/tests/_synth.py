"""Synthetic fixtures only (fixed seeds). No real data is read here."""
import numpy as np
import pandas as pd

from confirmation._frozen import WELLNESS, frozen_target_sd
from confirmation import io as cio
from confirmation.eligibility import native_from_frames

VALID = {"readiness": 7.0, "fatigue": 3.0, "sleep_duration": 8.0, "sleep_quality": 3.0, "stress": 3.0, "soreness": 3.0, "mood": 3.0}


def export(spec, export_start, export_end):
    """spec: {athlete_id: {date_str: (wellness, sessions)}} with wellness in
    {'full', 'partial', 'none', 'invalid'} ('invalid' = reported but no usable value)."""
    srows, wrows = [], []
    for aid, days in spec.items():
        rec = 0
        for d, (wel, n) in sorted(days.items()):
            for _ in range(n):
                srows.append(dict(athlete_id=aid, date=pd.Timestamp(d), source_record=rec, duration_min=60.0, rpe=5.0,
                                  supplied_srpe=300.0, duration_valid=True, rpe_valid=True))
                rec += 1
            if wel != "none":
                row = dict(athlete_id=aid, date=pd.Timestamp(d), wellness_reported=True)
                for i, v in enumerate(WELLNESS):
                    row[v] = VALID[v] if (wel == "full" or (wel == "partial" and i < 3)) else np.nan
                wrows.append(row)
    s = pd.DataFrame(srows, columns=["athlete_id", "date", "source_record", "duration_min", "rpe", "supplied_srpe", "duration_valid", "rpe_valid"])
    s = s.astype({"source_record": "int64", "duration_min": float, "rpe": float, "supplied_srpe": float,
                  "duration_valid": bool, "rpe_valid": bool})
    w = pd.DataFrame(wrows, columns=["athlete_id", "date", *WELLNESS, "wellness_reported"])
    return native_from_frames(s, w, pd.date_range(export_start, export_end))


def daily(start, n, wellness="full", sessions=1, step=1):
    return {str((pd.Timestamp(start) + pd.Timedelta(days=i)).date()): (wellness, sessions) for i in range(0, n, step)}


def roster(ids, start="2027-01-01", end="2028-12-31", withdrawn=()):
    return pd.DataFrame({"athlete_id": ids, "membership_start": pd.Timestamp(start), "membership_end": pd.Timestamp(end),
                         "consent_withdrawn": [a in withdrawn for a in ids]})


def prediction_table(n_athletes=6, n_days=30, seed=0, include_v0=False, start="2027-03-01", effect64=-0.02):
    """Long predictions table for every required fit (+ optional V0) on a common key set."""
    rng = np.random.default_rng(seed)
    sd = frozen_target_sd()
    keys = [(f"TeamZ-{a:02d}", pd.Timestamp(start) + pd.Timedelta(days=d)) for a in range(n_athletes) for d in range(n_days)]
    n = len(keys)
    truth = rng.normal(0, 1, (n, 7)) * sd + np.array(list(VALID.values()))
    fits = list(cio.REQUIRED_FITS) + ([f"v0_{k}_both_s{s}" for k in ("concat", "attention") for s in (0, 1, 2)] if include_v0 else [])
    frames = []
    for f in fits:
        scale = 0.6 + (effect64 if f.startswith("d64") else 0.0) + rng.normal(0, 0.01)
        pred = truth + rng.normal(0, 1, (n, 7)) * sd * scale
        df = pd.DataFrame({"fit_id": f, "athlete": [k[0] for k in keys] * 7,
                           "target_date": [k[1].strftime("%Y-%m-%d") for k in keys] * 7,
                           "variable": np.repeat(WELLNESS, n),
                           "y_true": truth.T.ravel(), "y_pred": pred.T.ravel(), "target_sd": np.repeat(sd, n)})
        frames.append(df)
    pred = pd.concat(frames, ignore_index=True)[cio.PREDICTION_COLUMNS]
    elig = pd.DataFrame({"athlete": [k[0] for k in keys], "target_date": [k[1].strftime("%Y-%m-%d") for k in keys], "code": ""})
    return pred, elig
