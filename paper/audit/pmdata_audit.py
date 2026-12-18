"""PAPER-PREP stage 0: PMData feasibility audit (aggregates only; no training, no scoring).

Usage:  .venv-v2/bin/python -I paper/audit/pmdata_audit.py /path/to/unpacked_pmdata  > audit.json

Reads the per-participant pmsys/ and fitbit/ folders of PMData (Thambawita et al., MMSys 2020) from a directory OUTSIDE
the repository and prints aggregate counts as JSON. No participant ID is printed: participants are ranked by eligible
targets (descending; ties by calendar days) and labelled #1..#16. Nothing from SoccerMon is read.

Conventions mirrored from SYNTH (v2/data):
- Calendar per participant: contiguous local dates (Europe/Oslo) from the first PMSys record (wellness or sRPE) to the
  study end (last PMSys date in the cohort).
- Wellness date: local date of `effective_time_frame` (UTC -> Europe/Oslo); several reports on one date -> the last one.
- Valid answers use SoccerMon's adapter ranges (synth/synth_v0/soccermon.py): readiness 1..10, the 1..5 scales,
  sleep_duration 0..24 h. A day is "complete" when all seven are valid.
- Training (sRPE) date: local date of `end_date_time`; a session is valid when duration and RPE are present.
- Eligible target u (v2.data.windows.eligible_targets): u complete; >= 7 calendar rows before u; >= 1 wellness-observed day
  in u-7..u-1. The 14-day history keeps this target set (positions before the first record are "not yet seen");
  "strict H14" also requires >= 14 calendar rows before u and >= 1 wellness day in u-14..u-1 (sensitivity only).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

TZ = "Europe/Oslo"
TARGETS = ["readiness", "fatigue", "sleep_duration", "sleep_quality", "stress", "soreness", "mood"]
PM_COL = {"sleep_duration": "sleep_duration_h"}
RANGE = {t: (1, 5) for t in TARGETS} | {"readiness": (1, 10), "sleep_duration": (0, 24)}
DAY = pd.Timedelta(days=1)


def local_date(s):
    return pd.to_datetime(s, utc=True).dt.tz_convert(TZ).dt.tz_localize(None).dt.normalize()


def read_json(p):
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def daily_series(p, how):
    """Fitbit time series [{dateTime, value}] -> Series indexed by date. how: 'value' (daily) or 'sum' (minute data)."""
    d = read_json(p)
    if d is None:
        return None
    df = pd.DataFrame({"t": pd.to_datetime([e["dateTime"] for e in d]), "v": [e["value"] for e in d]})
    if how == "rhr":
        df["v"] = [v["value"] if isinstance(v, dict) else np.nan for v in df.v]
    elif how == "zones":
        df["v"] = [sum(v["valuesInZones"].values()) if isinstance(v, dict) else np.nan for v in df.v]
    df["v"] = pd.to_numeric(df.v, errors="coerce")
    df["d"] = df.t.dt.normalize()
    return df.groupby("d").v.sum(min_count=1) if how == "sum" else df.groupby("d").v.last()


def participant(p, end, readiness_lo=1):
    w = pd.read_csv(p / "pmsys" / "wellness.csv")
    w["date"] = local_date(w.effective_time_frame)
    utc_differs = int((pd.to_datetime(w.effective_time_frame, utc=True).dt.tz_localize(None).dt.normalize() != w.date).sum())
    w = w.sort_values("effective_time_frame")
    reports_per_day = w.groupby("date").size()
    w = w.groupby("date").last()
    vals = pd.DataFrame({t: pd.to_numeric(w[PM_COL.get(t, t)], errors="coerce") for t in TARGETS})
    rng = RANGE | {"readiness": (readiness_lo, 10)}
    valid = pd.DataFrame({t: vals[t].between(*rng[t]) for t in TARGETS})
    s = pd.read_csv(p / "pmsys" / "srpe.csv")
    s["date"] = local_date(s.end_date_time)
    s["ok"] = s.duration_min.notna() & s.perceived_exertion.notna()
    start = min(w.index.min(), s.date.min() if len(s) else w.index.min())
    cal = pd.date_range(start, end, freq="D")
    c = pd.DataFrame(index=cal)
    c["well_obs"] = valid.any(axis=1).reindex(cal, fill_value=False)
    c["well_complete"] = valid.all(axis=1).reindex(cal, fill_value=False)
    c["well_report"] = pd.Series(True, index=w.index).reindex(cal, fill_value=False)
    c["train_obs"] = c.index.isin(s.date[s.ok])
    c["train_any"] = c.index.isin(s.date)
    f = p / "fitbit"
    feats = {
        "resting_hr": (daily_series(f / "resting_heart_rate.json", "rhr"), lambda v: v > 0),
        "steps": (daily_series(f / "steps.json", "sum"), lambda v: v > 0),
        "distance": (daily_series(f / "distance.json", "sum"), lambda v: v > 0),
        "calories": (daily_series(f / "calories.json", "sum"), lambda v: v > 0),
        "very_active_min": (daily_series(f / "very_active_minutes.json", "value"), lambda v: v >= 0),
        "moderately_active_min": (daily_series(f / "moderately_active_minutes.json", "value"), lambda v: v >= 0),
        "lightly_active_min": (daily_series(f / "lightly_active_minutes.json", "value"), lambda v: v >= 0),
        "sedentary_min": (daily_series(f / "sedentary_minutes.json", "value"), lambda v: (v >= 0) & (v < 1440)),
        "hr_zone_minutes": (daily_series(f / "time_in_heart_rate_zones.json", "zones"), lambda v: v > 0),
    }
    sl = read_json(f / "sleep.json") or []
    if sl:
        sd = pd.DataFrame([{"d": pd.Timestamp(e["dateOfSleep"]), "asleep": e.get("minutesAsleep"), "eff": e.get("efficiency"),
                            "bed": e.get("timeInBed")} for e in sl]).sort_values("asleep")
        main = sd.groupby("d").last()                     # longest sleep log per wake date = main sleep
        feats["sleep_minutes_asleep"] = (main.asleep, lambda v: v > 0)
        feats["sleep_efficiency"] = (main.eff, lambda v: v > 0)
        feats["sleep_time_in_bed"] = (main.bed, lambda v: v > 0)
    ss = f / "sleep_score.csv"
    if ss.exists():
        sc = pd.read_csv(ss)
        sc["d"] = pd.to_datetime(sc.timestamp, utc=True).dt.tz_convert(TZ).dt.tz_localize(None).dt.normalize()
        feats["sleep_score"] = (sc.groupby("d").overall_score.last(), lambda v: v > 0)
    ex = read_json(f / "exercise.json")
    present = {}
    for k, (ser, ok) in feats.items():
        if ser is None:
            present[k] = pd.Series(False, index=cal)
            continue
        ser = ser.reindex(cal)
        present[k] = ser.notna() & ok(ser.fillna(-1))
    ex_days = pd.Series(False, index=cal)
    if ex:
        ed = pd.to_datetime([e["startTime"] for e in ex], format="mixed").normalize()
        ex_days = pd.Series(cal.isin(ed), index=cal)
    fitbit_any = pd.concat(present.values(), axis=1).any(axis=1) if present else pd.Series(False, index=cal)
    return c, present, ex_days, fitbit_any, reports_per_day, vals, valid, utc_differs


def eligible(c, h_strict=None):
    pos = np.arange(len(c))
    comp, wo = c.well_complete.to_numpy(), c.well_obs.to_numpy()
    out = np.zeros(len(c), bool)
    need, look = (7, 7) if h_strict is None else (h_strict, h_strict)
    for i in range(len(c)):
        if comp[i] and pos[i] >= need and wo[max(0, i - look):i].any():
            out[i] = True
    return pd.Series(out, index=c.index)


def main():
    root = Path(sys.argv[1])
    ps = sorted(d for d in root.iterdir() if d.is_dir() and (d / "pmsys" / "wellness.csv").exists())
    end = max(local_date(pd.read_csv(p / "pmsys" / "wellness.csv").effective_time_frame).max() for p in ps)
    rows, cal_all, pres_all, elig_all, vals_all, valid_all = [], [], [], [], [], []
    for p in ps:
        c, present, ex_days, fb_any, rpd, vals, valid, utc_diff = participant(p, end)
        e7 = eligible(c)
        c0 = participant(p, end, readiness_lo=0)[0]
        sl_ = present.get("sleep_minutes_asleep", pd.Series(False, index=c.index))
        e14s = eligible(c, 14)
        rows.append({
            "calendar_days": len(c), "first_local_date": str(c.index.min().date()), "last_local_date": str(c.index.max().date()),
            "wellness_report_days": int(c.well_report.sum()), "wellness_complete_days": int(c.well_complete.sum()),
            "days_with_multiple_reports": int((rpd > 1).sum()),
            "srpe_days": int(c.train_any.sum()), "srpe_valid_days": int(c.train_obs.sum()),
            "fitbit_sleep_days": int(present.get("sleep_minutes_asleep", pd.Series(False, index=c.index)).sum()),
            "resting_hr_days": int(present["resting_hr"].sum()), "steps_days": int(present["steps"].sum()),
            "active_minutes_days": int((present["very_active_min"] & present["sedentary_min"]).sum()),
            "wellness_and_worn_days": int((c.well_report & present["steps"]).sum()),
            "wellness_and_fitbit_sleep_days": int((c.well_report & sl_).sum()),
            "wellness_and_resting_hr_days": int((c.well_report & present["resting_hr"]).sum()),
            "reports_utc_date_differs": utc_diff,
            "wellness_complete_days_readiness0_valid": int(c0.well_complete.sum()),
            "eligible_targets_readiness0_valid": int(eligible(c0).sum()),
            "wellness_complete_and_sleep_rhr_steps_days": int((c.well_complete & present.get("sleep_minutes_asleep", False)
                                                               & present["resting_hr"] & present["steps"]).sum()),
            "eligible_targets_h7_h14": int(e7.sum()), "eligible_targets_strict_h14": int(e14s.sum()),
            "missing_fitbit_files": sorted(k for k in ("resting_heart_rate.json", "lightly_active_minutes.json", "sleep.json",
                                                       "sleep_score.csv", "steps.json") if not (p / "fitbit" / k).exists()),
        })
        cal_all.append(c.assign(pid=len(rows) - 1))
        pres_all.append(pd.DataFrame(present).assign(exercise_logged=ex_days, pid=len(rows) - 1))
        elig_all.append(e7.rename("e7").to_frame().assign(e14s=e14s, pid=len(rows) - 1))
        vals_all.append(vals); valid_all.append(valid)
    order = sorted(range(len(rows)), key=lambda i: (-rows[i]["eligible_targets_h7_h14"], -rows[i]["calendar_days"]))
    per = [{"label": f"#{k + 1}", **rows[i]} for k, i in enumerate(order)]
    C, P, E = pd.concat(cal_all), pd.concat(pres_all), pd.concat(elig_all)
    V, VV = pd.concat(vals_all), pd.concat(valid_all)
    tot = {k: int(sum(r[k] for r in rows)) for k in rows[0] if isinstance(rows[0][k], int)}
    # scales
    scales = {}
    for t in TARGETS:
        v = V[t].dropna()
        scales[t] = {"min": float(v.min()), "max": float(v.max()), "n": int(len(v)),
                     "non_integer": int((v != v.round()).sum()), "zeros": int((v == 0).sum()),
                     "out_of_soccermon_range": int((~VV[t]).sum()), "value_counts": {str(k): int(n) for k, n in v.value_counts().sort_index().items()}}
    zero_rows = int((V[TARGETS[1:]] == 0).any(axis=1).sum())
    # fitbit missingness over calendar days and over eligible target days
    feat_cols = [c for c in P.columns if c != "pid"]
    on_elig = P[E.e7.to_numpy()]
    miss = {f: {"missing_pct_calendar_days": round(100 * (1 - P[f].mean()), 1),
                "missing_pct_eligible_target_days": round(100 * (1 - on_elig[f].mean()), 1),
                "participants_with_feature": int(P.groupby("pid")[f].any().sum())} for f in feat_cols}
    # folds (proposal; counts only)
    E["date"] = E.index
    def fold_counts(s, e, inner_days):
        s, e = pd.Timestamp(s), pd.Timestamp(e)
        tr_end = s - 8 * DAY
        inner_start = tr_end - (inner_days - 1) * DAY
        fit_end = inner_start - 8 * DAY
        x = E[E.e7]
        ev, tr = x[(x.date >= s) & (x.date <= e)], x[x.date <= tr_end]
        return {"eval": f"{s.date()}..{e.date()}", "training_side_end": str(tr_end.date()), "purge": f"{(s - 7 * DAY).date()}..{(s - DAY).date()}",
                "train_targets": len(tr), "train_participants": int(tr.pid.nunique()),
                "inner_slice": f"{inner_start.date()}..{tr_end.date()}", "inner_slice_targets": int((tr.date >= inner_start).sum()),
                "inner_fit_end": str(fit_end.date()), "inner_fit_targets": int((tr.date <= fit_end).sum()),
                "eval_targets": len(ev), "eval_participants": int(ev.pid.nunique()),
                "eval_targets_strict_h14": int(E[E.e14s & (E.date >= s) & (E.date <= e)].shape[0])}
    months = [("2019-12-01", "2019-12-31"), ("2020-01-01", "2020-01-31"), ("2020-02-01", "2020-02-29"), ("2020-03-01", "2020-03-31")]
    rolling = {str(d): [fold_counts(s, e, d) for s, e in months] for d in (14, 21)}
    monthly_all = {str(m): int(((E.e7) & (E.date.dt.to_period("M").astype(str) == m)).sum()) for m in ("2019-11", "2019-12", "2020-01", "2020-02", "2020-03")}
    # leave-participants-out: 4 groups of 4 by rank (balanced by eligible targets: snake order)
    snake = [order[i] for i in range(len(order))]
    groups = [[], [], [], []]
    for k, i in enumerate(snake):
        g = k % 8
        groups[g if g < 4 else 7 - g].append(i)
    lpo = [{"group": j + 1, "participants": len(g), "test_targets": int(sum(rows[i]["eligible_targets_h7_h14"] for i in g)),
            "train_targets": int(sum(rows[i]["eligible_targets_h7_h14"] for i in range(len(rows)) if i not in g))} for j, g in enumerate(groups)]
    out = {"participants": len(rows), "study_end_local": str(end.date()), "totals": tot, "per_participant_ranked": per,
           "scales": scales, "rows_with_zero_on_a_1to5_scale": zero_rows, "fitbit_missingness": miss,
           "eligible_by_month": monthly_all, "rolling_monthly_folds": rolling, "leave_participants_out_4x4": lpo,
           "wellness_reports_total": int(sum(r["wellness_report_days"] for r in rows)),
           }
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
