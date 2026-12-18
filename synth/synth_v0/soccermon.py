"""Versioned native subjective adapter. No imputation, scaling, or model code.

Source session multiplicity and numeric zeros are preserved. Supplied daily
load is used for QA only; session JSON is the primary exposure source.
"""
from __future__ import annotations

import csv
import hashlib
import json
import re
import uuid
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .config import WELLNESS_VARS

ADAPTER_VERSION = "soccermon-subjective-v1"
WELLNESS = list(WELLNESS_VARS)
SESSION_COLUMNS = ["athlete_id", "date", "source_record", "duration_min", "rpe",
                   "supplied_srpe", "duration_valid", "rpe_valid"]
POLICIES = {
    "training_source": "session.json; supplied daily_load is QA only",
    "duplicates": "retain identical session tuples; reject duplicate source keys",
    "missing_training": "unknown exposure, never inferred rest",
    "session_zeros": "retain explicit zero duration/RPE, count in QA",
    "wellness_zeros": "sleep hours zero valid; ordinal zero quarantined",
    "invalid_values": "preserve raw cell in quarantine; value unavailable to model",
    "first_evidence": "first session record or nonblank wellness report",
    "report_gaps": "most recent usable report at or before day; capped 28",
}


@dataclass
class NativeSubjective:
    sessions: pd.DataFrame
    wellness: pd.DataFrame
    athletes: pd.DataFrame
    export_dates: pd.DatetimeIndex
    daily_load: pd.DataFrame
    quarantine: pd.DataFrame
    provenance: dict
    quality: dict


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def _reject_constant(value):
    raise ValueError(f"Nonstandard JSON numeric constant: {value}")


def _team(aid: str) -> str:
    if not isinstance(aid, str) or not re.fullmatch(r"Team[AB]-[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}", aid):
        raise ValueError(f"Invalid explicit SoccerMon ID: {aid!r}")
    team, identifier = aid.split("-", 1)
    uuid.UUID(identifier)
    return team


def _source_date(value: str) -> pd.Timestamp:
    if not isinstance(value, str) or not re.fullmatch(r"\d{2}\.\d{2}\.\d{4}", value):
        raise ValueError(f"Expected DD.MM.YYYY source date, got {value!r}")
    return pd.to_datetime(value, format="%d.%m.%Y", errors="raise")


def _matrix(path: Path) -> pd.DataFrame:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.reader(stream))
    if not rows or len(rows[0]) < 2:
        raise ValueError(f"Empty or malformed wide matrix: {path}")
    header, body = rows[0], rows[1:]
    ids = header[1:]
    if len(set(ids)) != len(ids):
        raise ValueError(f"Duplicate athlete column in {path}")
    for aid in ids:
        _team(aid)
    if not body or any(len(row) != len(header) for row in body):
        raise ValueError(f"Empty/ragged matrix: {path}")
    dates = pd.DatetimeIndex([_source_date(row[0]) for row in body])
    if dates.has_duplicates:
        raise ValueError(f"Duplicate date rows in {path}")
    frame = pd.DataFrame([row[1:] for row in body], index=dates, columns=ids)
    frame = frame.sort_index().sort_index(axis=1)
    if not frame.index.equals(pd.date_range(frame.index.min(), frame.index.max())):
        raise ValueError(f"Missing calendar date rows in {path}; use blank cells instead")
    return frame


def _value(raw, field, lo, hi, quarantine, context, *, integer=False):
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return np.nan
    reason = None
    try:
        if isinstance(raw, bool):
            raise ValueError("boolean is not a physiological value")
        value = float(raw)
        if not np.isfinite(value):
            reason = "nonfinite"
        elif not lo <= value <= hi:
            reason = "out_of_range"
        elif integer and value != int(value):
            reason = "noninteger_ordinal"
    except (TypeError, ValueError):
        value, reason = np.nan, "nonnumeric"
    if reason:
        quarantine.append({**context, "field": field, "raw_value": str(raw), "reason": reason})
        return np.nan
    return value


def load_native_subjective(root: str | Path) -> NativeSubjective:
    """Load one native subjective/subjective root, validating exact keys/dates."""
    root = Path(root).resolve()
    paths = {v: root / "wellness" / f"{v}.csv" for v in WELLNESS}
    paths["sessions"] = root / "training-load/session.json"
    paths["daily_load"] = root / "training-load/daily_load.csv"
    before = {key: hashlib.sha256(path.read_bytes()).hexdigest() for key, path in paths.items()}
    matrices = {v: _matrix(paths[v]) for v in WELLNESS}
    base = matrices[WELLNESS[0]]
    ids, dates = list(base.columns), base.index
    daily = _matrix(paths["daily_load"])
    for name, frame in {**matrices, "daily_load": daily}.items():
        if not frame.index.equals(dates) or list(frame.columns) != ids:
            raise ValueError(f"Date/ID mismatch in {name}; no inferred athlete mapping")
    parsed = json.loads(paths["sessions"].read_text(encoding="utf-8-sig"),
                        object_pairs_hook=_unique_object, parse_constant=_reject_constant)
    if not isinstance(parsed, dict) or set(parsed) != set(ids):
        raise ValueError("Session JSON roster differs from wellness roster")
    quarantine, records = [], []
    date_set = set(dates)
    for aid in ids:
        _team(aid)
        if not isinstance(parsed[aid], list):
            raise ValueError(f"Sessions for {aid} must be a list")
        for record_number, item in enumerate(parsed[aid]):
            if not isinstance(item, dict) or set(item) != {"date", "duration", "rpe", "srpe"}:
                raise ValueError(f"Unsupported session schema for {aid}, record {record_number}")
            day = _source_date(item["date"])
            if day not in date_set:
                raise ValueError(f"Session date outside export calendar: {aid}, {day}")
            context = {"source": "training-load/session.json", "athlete_id": aid,
                       "date": day.strftime("%Y-%m-%d"), "source_record": record_number}
            duration = _value(item["duration"], "duration_min", 0, 600, quarantine, context)
            rpe = _value(item["rpe"], "rpe", 0, 10, quarantine, context)
            srpe = _value(item["srpe"], "supplied_srpe", 0, float("inf"), quarantine, context)
            records.append({"athlete_id": aid, "date": day, "source_record": record_number,
                            "duration_min": duration, "rpe": rpe, "supplied_srpe": srpe,
                            "duration_valid": bool(np.isfinite(duration)),
                            "rpe_valid": bool(np.isfinite(rpe))})
    sessions = pd.DataFrame(records, columns=SESSION_COLUMNS)
    sessions["date"] = pd.to_datetime(sessions["date"])
    for col in ["duration_min", "rpe", "supplied_srpe"]:
        sessions[col] = sessions[col].astype(float)
    for col in ["duration_valid", "rpe_valid"]:
        sessions[col] = sessions[col].astype(bool)
    sessions["source_record"] = sessions.source_record.astype("int64")
    grid = pd.MultiIndex.from_product([ids, dates], names=["athlete_id", "date"])
    wellness = pd.DataFrame(index=grid)
    reported = np.zeros(len(grid), dtype=bool)
    for v in WELLNESS:
        values = []
        for (aid, day), raw in zip(grid, matrices[v].T.to_numpy().ravel()):
            present = bool(raw.strip())
            reported[len(values)] |= present
            context = {"source": f"wellness/{v}.csv", "athlete_id": aid,
                       "date": day.strftime("%Y-%m-%d"), "source_record": ""}
            lo, hi = (0, 24) if v == "sleep_duration" else (1, 10) if v == "readiness" else (1, 5)
            values.append(_value(raw, v, lo, hi, quarantine, context, integer=v != "sleep_duration"))
        wellness[v] = values
    wellness["wellness_reported"] = reported
    supplied_load = []
    for (aid, day), raw in zip(grid, daily.T.to_numpy().ravel()):
        context = {"source": "training-load/daily_load.csv", "athlete_id": aid,
                   "date": day.strftime("%Y-%m-%d"), "source_record": ""}
        supplied_load.append(_value(raw, "daily_load", 0, float("inf"), quarantine, context))
    daily_load = pd.DataFrame({"supplied_daily_load": supplied_load}, index=grid).reset_index()
    athletes = pd.DataFrame({"athlete_id": ids, "team": [_team(a) for a in ids]})
    keys = ["athlete_id", "date", "duration_min", "rpe", "supplied_srpe"]
    quality = {"session_records": len(sessions), "session_duplicate_excess": int(sessions.duplicated(keys).sum()),
               "session_zero_duration": int(sessions.duration_min.eq(0).sum()),
               "session_zero_rpe": int(sessions.rpe.eq(0).sum()),
               "session_srpe_mismatches": int((sessions.supplied_srpe - sessions.duration_min * sessions.rpe).abs().gt(1e-6).sum()),
               "quarantined_cells": len(quarantine)}
    sources = []
    for key, path in paths.items():
        after = hashlib.sha256(path.read_bytes()).hexdigest()
        if before[key] != after:
            raise ValueError(f"Source changed during load: {path}")
        sources.append({"path": path.relative_to(root).as_posix(), "bytes": path.stat().st_size, "sha256": after})
    provenance = {"adapter_version": ADAPTER_VERSION, "root": str(root), "sources": sources, "policies": POLICIES}
    quarantine_frame = pd.DataFrame(quarantine, columns=["source", "athlete_id", "date", "source_record", "field", "raw_value", "reason"])
    return NativeSubjective(sessions, wellness.reset_index(), athletes, dates,
                            daily_load, quarantine_frame, provenance, quality)
