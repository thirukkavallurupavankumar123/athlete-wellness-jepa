"""Strict schemas for the predictions table, the eligibility table, and the key-only ingest
duplicate check (PREREGISTRATION_v1 sections 3, 5, 16; ruling 3)."""
import re

import numpy as np
import pandas as pd

from ._frozen import WELLNESS, frozen_target_sd

PREDICTION_COLUMNS = ["fit_id", "athlete", "target_date", "variable", "y_true", "y_pred", "target_sd"]
ELIGIBILITY_COLUMNS = ["athlete", "target_date", "code"]
CODES = ("", "X1", "X2", "X3", "X4", "X5", "X6")

RIDGE = [f"d{d}_ridge_e{e}" for d in (16, 64) for e in (0, 1, 2)]
MLP = [f"d{d}_mlp_e{e}_p{p}" for d in (16, 64) for e in (0, 1, 2) for p in (0, 1, 2)]
BASELINES = ["rolling_mean_7d", "persistence"]
REQUIRED_FITS = RIDGE + MLP + BASELINES
OPTIONAL_FIT = re.compile(r"^v0_(concat|attention)_both_s[0-2]$")


class SchemaError(ValueError):
    pass


class ContractViolation(ValueError):
    """Export refused at ingest. `.report` holds key-level counts only (no values)."""

    def __init__(self, message, report):
        super().__init__(message)
        self.report = report


def _dates(series, name):
    try:
        d = pd.to_datetime(series, format="%Y-%m-%d", errors="raise")
    except (ValueError, TypeError) as e:
        raise SchemaError(f"{name} must be YYYY-MM-DD dates") from e
    return d


def validate_predictions(df, frozen_sd=None):
    """Return a validated copy (target_date as datetime64[ns]) or raise SchemaError."""
    if list(df.columns) != PREDICTION_COLUMNS:
        raise SchemaError(f"Predictions columns must be exactly {PREDICTION_COLUMNS}, got {list(df.columns)}")
    if df.empty:
        raise SchemaError("Empty predictions table")
    d = df.copy()
    d["fit_id"] = d["fit_id"].astype(str)
    d["athlete"] = d["athlete"].astype(str)
    d["target_date"] = _dates(d["target_date"], "target_date")
    fits = set(d.fit_id.unique())
    unknown = sorted(f for f in fits if f not in REQUIRED_FITS and not OPTIONAL_FIT.match(f))
    if unknown:
        raise SchemaError(f"Unknown fit_id(s): {unknown}")
    missing = sorted(set(REQUIRED_FITS) - fits)
    if missing:
        raise SchemaError(f"Missing required fit(s): {missing}")
    if not d["variable"].isin(WELLNESS).all():
        raise SchemaError(f"variable must be one of {WELLNESS}")
    for c in ("y_true", "y_pred", "target_sd"):
        if not pd.api.types.is_numeric_dtype(d[c]) or not np.isfinite(d[c].to_numpy(float)).all():
            raise SchemaError(f"{c} must be finite numeric")
    if d.duplicated(["fit_id", "athlete", "target_date", "variable"]).any():
        raise SchemaError("Duplicate (fit_id, athlete, target_date, variable) rows")
    per_key = d.groupby(["fit_id", "athlete", "target_date"]).variable.nunique()
    if not per_key.eq(7).all():
        raise SchemaError("Every (fit_id, athlete, target_date) needs exactly the 7 variables")
    sd = frozen_target_sd() if frozen_sd is None else np.asarray(frozen_sd, float)
    expect = d["variable"].map(dict(zip(WELLNESS, sd)))
    if not np.array_equal(d["target_sd"].to_numpy(float), expect.to_numpy(float)):
        raise SchemaError("target_sd must equal the frozen training-period SD exactly")
    keys = {f: set(map(tuple, g[["athlete", "target_date"]].drop_duplicates().itertuples(index=False)))
            for f, g in d.groupby("fit_id")}
    ref = next(iter(keys.values()))
    if any(k != ref for k in keys.values()):
        raise SchemaError("All fits must cover the identical (athlete, target_date) key set (paired design)")
    truth = d.pivot_table(index=["athlete", "target_date", "variable"], columns="fit_id", values="y_true", aggfunc="first")
    if not truth.nunique(axis=1).eq(1).all():
        raise SchemaError("y_true differs between fits for the same key")
    return d.sort_values(["fit_id", "athlete", "target_date", "variable"]).reset_index(drop=True)


def validate_eligibility(df):
    if list(df.columns) != ELIGIBILITY_COLUMNS:
        raise SchemaError(f"Eligibility columns must be exactly {ELIGIBILITY_COLUMNS}")
    d = df.copy()
    d["athlete"] = d["athlete"].astype(str)
    d["target_date"] = _dates(d["target_date"], "target_date")
    d["code"] = d["code"].fillna("").astype(str)
    if not d["code"].isin(CODES).all():
        raise SchemaError(f"code must be one of {CODES}")
    if d.duplicated(["athlete", "target_date"]).any():
        raise SchemaError("Duplicate eligibility keys")
    return d.sort_values(["athlete", "target_date"]).reset_index(drop=True)


def population_keys(eligibility, population):
    """primary: no code; ge1: no code or X5 (D9 descriptive sensitivity)."""
    allowed = {"primary": ("",), "ge1": ("", "X5")}[population]
    e = eligibility[eligibility.code.isin(allowed)]
    return e[["athlete", "target_date"]].reset_index(drop=True)


def check_export_keys(wellness_keys, session_keys=None):
    """Key-only ingest check (ruling 3). Accepts KEY columns only; any value column is refused.

    wellness_keys: columns {athlete_id, date}; at most one report per athlete x event date.
    session_keys:  columns {athlete_id, date[, session_id]}; duplicate session IDs refused.
    Raises ContractViolation with per-athlete counts; returns a clean report otherwise.
    """
    if set(wellness_keys.columns) != {"athlete_id", "date"}:
        raise SchemaError("wellness_keys must hold exactly the key columns athlete_id, date (no values)")
    report = {"wellness_duplicate_keys": {}, "session_duplicate_ids": {}}
    dup = wellness_keys[wellness_keys.duplicated(["athlete_id", "date"], keep=False)]
    if len(dup):
        report["wellness_duplicate_keys"] = {str(a): int(len(g.drop_duplicates()))
                                             for a, g in dup.groupby("athlete_id")}
    if session_keys is not None:
        if not set(session_keys.columns) <= {"athlete_id", "date", "session_id"} or \
                not {"athlete_id", "date"} <= set(session_keys.columns):
            raise SchemaError("session_keys must hold only athlete_id, date and optionally session_id")
        if "session_id" in session_keys.columns:
            s = session_keys.dropna(subset=["session_id"])
            sd = s[s.duplicated(["athlete_id", "session_id"], keep=False)]
            if len(sd):
                report["session_duplicate_ids"] = {str(a): int(g.session_id.nunique()) for a, g in sd.groupby("athlete_id")}
    if report["wellness_duplicate_keys"] or report["session_duplicate_ids"]:
        raise ContractViolation("Export violates the duplicate rule of the data contract (PREREGISTRATION_v1 s.3); "
                                "refused before the frozen builder runs", report)
    return report


def wide(pred, fit_id, keys=None):
    """[n,7] truth and prediction arrays for one fit, rows sorted by (athlete, target_date)."""
    g = pred[pred.fit_id == fit_id]
    t = g.pivot(index=["athlete", "target_date"], columns="variable", values="y_true")[WELLNESS]
    p = g.pivot(index=["athlete", "target_date"], columns="variable", values="y_pred")[WELLNESS]
    if keys is not None:
        idx = pd.MultiIndex.from_frame(keys[["athlete", "target_date"]])
        missing = idx.difference(t.index)
        if len(missing):
            raise SchemaError(f"{fit_id}: {len(missing)} eligible keys have no prediction")
        t, p = t.loc[idx], p.loc[idx]
    t, p = t.sort_index(), p.sort_index()
    ids = t.index.get_level_values(0).to_numpy(str)
    dates = t.index.get_level_values(1).to_numpy("datetime64[D]")
    return t.to_numpy(float), p.to_numpy(float), ids, dates
