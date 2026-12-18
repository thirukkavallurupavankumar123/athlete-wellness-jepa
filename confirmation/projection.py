"""D6 blinded, count-only stopping projection (PREREGISTRATION_v1 section 13).

Inputs are presence/count tables only. Any column outside the allow-lists is refused, so outcome
values, predictions or errors can never enter. Window existence is decided by the frozen builder,
run on value-free placeholders: window creation and the history rule depend only on record
presence (calendar_pipeline.py:115-135, 211-212, 227-230), so placeholders cannot change them.
"""
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from ._frozen import ROOT, WELLNESS
from . import eligibility as elig

Z = 1.959964
STOP_THRESHOLD = 0.0081
FIRST_CHECKPOINT_MONTH = 4
MAX_MONTHS = 12

PRESENCE_COLUMNS = ["athlete_id", "date", "session_records", "wellness_reported", *[f"obs_{v}" for v in WELLNESS]]
KEY_COLUMNS = ["athlete", "target_date"]
PER_ATHLETE_COLUMNS = ["athlete", "eligible_targets"]
PER_DAY_COLUMNS = ["target_date", "eligible_targets"]
_PLACEHOLDER = 3.0  # in range for every variable; never an outcome


class OutcomeColumnError(ValueError):
    pass


def _only(df, allowed, what):
    extra = [c for c in df.columns if c not in allowed]
    if extra or list(df.columns) != list(allowed):
        raise OutcomeColumnError(f"{what} must have exactly the count/key columns {list(allowed)}; refused columns: {extra or list(df.columns)}")


def load_components(root=ROOT):
    """Frozen calibrated components; precision_calibrated.json is verified against FREEZE_v1.json."""
    root = Path(root)
    p = root / "confirmation_prep" / "precision_calibrated.json"
    frozen = json.loads((root / "confirmation_prep" / "FREEZE_v1.json").read_text())["sha256"]
    if hashlib.sha256(p.read_bytes()).hexdigest() != frozen["confirmation_prep/precision_calibrated.json"]:
        raise RuntimeError("precision_calibrated.json differs from the frozen hash")
    c = json.loads(p.read_text())
    comp, de = c["components"], c["design_effects"]
    return {"tau2": comp["tau2"], "s2w": comp["s2w"], "Dw": de["Dw"], "s2c": comp["s2c"], "Dc": de["Dc"]}


def halfwidth(N, n_harmonic, T, comp):
    if N == 0 or T == 0:
        return math.inf
    var = comp["tau2"] / N + comp["s2w"] * comp["Dw"] / (N * n_harmonic) + comp["s2c"] * comp["Dc"] / T
    return Z * math.sqrt(var)


def presence_to_source(presence, export_dates):
    """Value-free placeholder export with identical record presence."""
    _only(presence, PRESENCE_COLUMNS, "presence table")
    p = presence.copy()
    p["date"] = pd.to_datetime(p["date"])
    n = p["session_records"].astype(int)
    sess = p.loc[p.index.repeat(n), ["athlete_id", "date"]].reset_index(drop=True)
    sess["source_record"] = sess.groupby("athlete_id").cumcount()
    sess["duration_min"], sess["rpe"], sess["supplied_srpe"] = 60.0, 5.0, 300.0
    sess["duration_valid"], sess["rpe_valid"] = True, True
    w = p[["athlete_id", "date"]].copy()
    for v in WELLNESS:
        w[v] = np.where(p[f"obs_{v}"].astype(bool), _PLACEHOLDER, np.nan)
    w["wellness_reported"] = p["wellness_reported"].astype(bool) | p[[f"obs_{v}" for v in WELLNESS]].astype(bool).any(axis=1)
    w = w[w.wellness_reported | w[WELLNESS].notna().any(axis=1)]
    return elig.native_from_frames(sess, w, export_dates)


def eligible_keys_from_presence(presence, roster, first_target, as_of, export_dates):
    """Eligible (athlete, target_date) keys so far, via the frozen builder on placeholders (section 5)."""
    source = presence_to_source(presence, export_dates)
    e, _, _ = elig.build_eligibility(source, roster, first_target, as_of)
    return e.loc[e.code.eq(""), KEY_COLUMNS].reset_index(drop=True)


def count_tables(keys):
    """Per-athlete and per-day eligible-target counts; per-day counts cover athletes with >= 14 targets."""
    _only(keys, KEY_COLUMNS, "eligible-key table")
    per_athlete = keys.groupby("athlete").size().rename("eligible_targets").reset_index()
    included = set(per_athlete.loc[per_athlete.eligible_targets >= elig.MIN_TARGETS, "athlete"])
    per_day = keys[keys.athlete.isin(included)].groupby("target_date").size().rename("eligible_targets").reset_index()
    return per_athlete, per_day


def project(per_athlete, per_day, comp=None):
    """Projected athlete-bootstrap half-width from count tables only."""
    _only(per_athlete, PER_ATHLETE_COLUMNS, "per-athlete count table")
    _only(per_day, PER_DAY_COLUMNS, "per-day count table")
    comp = load_components() if comp is None else comp
    n = per_athlete.loc[per_athlete.eligible_targets >= elig.MIN_TARGETS, "eligible_targets"].to_numpy(float)
    N = int(n.size)
    n_h = float(N / (1.0 / n).sum()) if N else 0.0
    T = int((per_day.eligible_targets > 0).sum())
    h = halfwidth(N, n_h, T, comp)
    return {"N": N, "n_harmonic": n_h, "T": T, "h_proj": h, "stop_threshold": STOP_THRESHOLD}


def checkpoint_dates(collection_start):
    """Month-end checkpoints from month 4 (month 1 contains collection start) up to the 12-month limit."""
    start = pd.Timestamp(collection_start)
    limit = start + pd.DateOffset(months=MAX_MONTHS)
    ends = pd.date_range(start, limit, freq="ME")
    out = [(i + 1, d) for i, d in enumerate(ends) if i + 1 >= FIRST_CHECKPOINT_MONTH]
    return out, limit


def stopping_decision(history, collection_start):
    """history: [(checkpoint_date, h_proj)] in date order. Returns the stop date and reason."""
    _, limit = checkpoint_dates(collection_start)
    for d, h in history:
        if pd.Timestamp(d) >= limit:
            break
        if h <= STOP_THRESHOLD:
            return {"stop": True, "last_target_date": pd.Timestamp(d), "reason": f"h_proj {h:.5f} <= {STOP_THRESHOLD}"}
    if history and pd.Timestamp(history[-1][0]) >= limit:
        return {"stop": True, "last_target_date": limit, "reason": "12-month limit"}
    return {"stop": False, "last_target_date": None, "reason": "continue"}
