"""Eligibility and exclusion codes (PREREGISTRATION_v1 sections 4-5; rulings 1-2, D7, D9).

Metadata state and window existence come ONLY from the frozen builders, called by import:
  synth_v0.calendar_pipeline.build_calendar_days   (calendar start, seen flags, bounded gaps, G_cap)
  synth_v0.calendar_pipeline.build_window_manifest (7 calendar rows, no padding, cohort_inclusive)
Nothing here copies or re-implements them. Exclusion precedence: X6 > X4 > X2 > X1 > X3 > X5.
"""
import numpy as np
import pandas as pd

from ._frozen import WELLNESS, calendar_pipeline, soccermon

MIN_TARGETS = 14
ROSTER_COLUMNS = ["athlete_id", "membership_start", "membership_end", "consent_withdrawn"]


def frozen_config():
    """The frozen CalendarConfig: H = 7, G_cap = days_since_cap = 28 (calendar_pipeline.py:31-41)."""
    cfg = calendar_pipeline.CalendarConfig()
    assert cfg.history_days == 7 and cfg.days_since_cap == 28
    return cfg


def native_from_frames(sessions, wellness, export_dates, athletes=None):
    """Assemble the frozen NativeSubjective container from a fresh export (no transformation).

    sessions: athlete_id, date, source_record, duration_min, rpe, supplied_srpe, duration_valid, rpe_valid
    wellness: athlete_id, date, <7 WELLNESS>, wellness_reported  (one row per athlete x date)
    export_dates: DatetimeIndex covering the export calendar
    """
    sessions = sessions.copy()
    wellness = wellness.copy()
    sessions["date"] = pd.to_datetime(sessions["date"])
    wellness["date"] = pd.to_datetime(wellness["date"])
    if athletes is None:
        ids = sorted(set(sessions.athlete_id) | set(wellness.athlete_id))
        athletes = pd.DataFrame({"athlete_id": ids, "team": [a.split("-", 1)[0] for a in ids]})
    daily = pd.DataFrame({"athlete_id": pd.Series(dtype=str), "date": pd.Series(dtype="datetime64[ns]"),
                          "supplied_daily_load": pd.Series(dtype=float)})
    return soccermon.NativeSubjective(
        sessions=sessions[soccermon.SESSION_COLUMNS], wellness=wellness[["athlete_id", "date", *WELLNESS, "wellness_reported"]],
        athletes=athletes, export_dates=pd.DatetimeIndex(export_dates), daily_load=daily,
        quarantine=pd.DataFrame(), provenance={}, quality={})


def build_calendar(source):
    """Frozen calendar + metadata state, exactly as the frozen builder computes it from the export alone."""
    cfg = frozen_config()
    day, _, _ = calendar_pipeline.build_calendar_days(source, cfg)
    return day, cfg


def build_eligibility(source, roster, first_target, last_target):
    """Return (eligibility table [athlete, target_date, code], frozen day table, frozen window manifest).

    roster: athlete_id, membership_start, membership_end, consent_withdrawn (bool)
    """
    if list(roster.columns) != ROSTER_COLUMNS:
        raise ValueError(f"roster columns must be exactly {ROSTER_COLUMNS}")
    day, cfg = build_calendar(source)
    windows = calendar_pipeline.build_window_manifest(day, cfg)
    exported = set(day.athlete_id)
    unrostered = sorted(exported - set(roster.athlete_id))
    if unrostered:
        raise ValueError(f"Export contains athletes absent from the annex roster: {unrostered}")
    complete = set(zip(day.loc[day.wellness_complete, "athlete_id"], day.loc[day.wellness_complete, "date"]))
    win = {(a, d): bool(c) for a, d, c in zip(windows.athlete_id, windows.target_date, windows.cohort_inclusive)}
    dates = pd.date_range(pd.Timestamp(first_target), pd.Timestamp(last_target))
    rows = []
    for r in roster.itertuples(index=False):
        ms, me = pd.Timestamp(r.membership_start), pd.Timestamp(r.membership_end)
        for d in dates:
            key = (r.athlete_id, d)
            if bool(r.consent_withdrawn):
                code = "X6"
            elif d < ms or d > me:
                code = "X4"
            elif key not in complete:
                code = "X2"
            elif key not in win:
                code = "X1"
            elif not win[key]:
                code = "X3"
            else:
                code = ""
            rows.append((r.athlete_id, d, code))
    e = pd.DataFrame(rows, columns=["athlete", "target_date", "code"])
    counts = e[e.code.eq("")].groupby("athlete").size()
    short = set(counts[counts < MIN_TARGETS].index)
    e.loc[e.code.eq("") & e.athlete.isin(short), "code"] = "X5"
    return e.sort_values(["athlete", "target_date"]).reset_index(drop=True), day, windows


def exclusion_counts(eligibility):
    """Counts per code, per athlete and per Monday-Sunday target week (reported before any metric)."""
    e = eligibility.copy()
    e["code_label"] = e.code.replace("", "eligible")
    week = e.target_date - pd.to_timedelta(e.target_date.dt.dayofweek, unit="D")
    e["week"] = week.dt.strftime("%Y-%m-%d")
    athletes_x6 = int(e.loc[e.code.eq("X6"), "athlete"].nunique())
    return {"per_code": e.code_label.value_counts().sort_index().to_dict(),
            "athletes_removed_X6": athletes_x6,
            "athletes_excluded_X5": int(e.loc[e.code.eq("X5"), "athlete"].nunique()),
            "per_athlete": e.pivot_table(index="athlete", columns="code_label", values="target_date",
                                         aggfunc="count", fill_value=0).astype(int),
            "per_week": e.pivot_table(index="week", columns="code_label", values="target_date",
                                      aggfunc="count", fill_value=0).astype(int)}
