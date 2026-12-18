"""PMData -> the V2 raw calendar contract (protocol §3.1) and the Fitbit day features F1-F6 (protocol §4.2).

Reads per-participant pmsys/ and fitbit/ folders from a directory OUTSIDE the repository (untrusted data: only parsed,
never executed). Returns in-memory frames; nothing is written. Participant folder names never leave this module:
participants get opaque labels "pm00".."pm15" in sorted folder order, used only in memory.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

import devdata
from v2.data.calendar import MASKS, REQUIRED, TRAINING, TRAINING_MASKS, WELLNESS

TZ = "Europe/Oslo"
PM_COL = {"sleep_duration": "sleep_duration_h"}
RULES = {"R1": {t: (1, 5) for t in WELLNESS} | {"readiness": (1, 10), "sleep_duration": (0, 24)}}
RULES["R0"] = RULES["R1"] | {"readiness": (0, 10)}
DUR_RANGE, RPE_RANGE = (0, 600), (0, 10)          # SoccerMon adapter ranges (synth_v0/soccermon.py)
FITBIT = ["fb_steps", "fb_mvpa", "fb_hrzone", "fb_sleep_min", "fb_sleep_eff", "fb_rhr"]


def local_date(s):
    return pd.to_datetime(s, utc=True).dt.tz_convert(TZ).dt.tz_localize(None).dt.normalize()


def participants(root):
    return sorted(d for d in Path(root).iterdir() if d.is_dir() and (d / "pmsys" / "wellness.csv").exists())


def study_end(ps):
    return max(local_date(pd.read_csv(p / "pmsys" / "wellness.csv").effective_time_frame).max() for p in ps)


def _wellness(p, rule):
    w = pd.read_csv(p / "pmsys" / "wellness.csv")
    w["date"] = local_date(w.effective_time_frame)
    w = w.sort_values("effective_time_frame", kind="mergesort").groupby("date").last()
    out = pd.DataFrame(index=w.index)
    for t in WELLNESS:
        v = pd.to_numeric(w[PM_COL.get(t, t)], errors="coerce")
        lo, hi = RULES[rule][t]
        out[t] = v.where(v.between(lo, hi)).astype(float)
    return out


def _training(p):
    """SoccerMon calendar aggregation (synth_v0/calendar_pipeline.py lines 83-111) on PMData sRPE records."""
    s = pd.read_csv(p / "pmsys" / "srpe.csv")
    s["date"] = local_date(s.end_date_time)
    dur = pd.to_numeric(s.duration_min, errors="coerce")
    rpe = pd.to_numeric(s.perceived_exertion, errors="coerce")
    s["duration_min"] = dur.where(dur.between(*DUR_RANGE))
    s["rpe"] = rpe.where(rpe.between(*RPE_RANGE))
    dv, rv = s.duration_min.notna(), s.rpe.notna()
    s["_pair"] = dv & rv
    s["_mpr"] = dv & s.duration_min.gt(0) & ~rv
    s["_dr"] = (s.duration_min * s.rpe).where(s._pair)
    s["_dv"] = s.duration_min.where(s._pair)
    g = s.groupby("date", sort=True)
    a = g.agg(n=("rpe", "size"), dcount=("duration_min", "count"), rcount=("rpe", "count"), rmean=("rpe", "mean"),
              mpr=("_mpr", "sum"))
    a["dsum"] = g.duration_min.sum(min_count=1)
    a["dr"] = g._dr.sum(min_count=1)
    a["dvs"] = g._dv.sum(min_count=1)
    a["session_count"] = a.n.astype(float)
    a["session_count_valid"] = True
    a["duration_valid"] = a.dcount.eq(a.n)
    a["rpe_valid"] = a.duration_valid & a.mpr.eq(0) & (a.dsum.gt(0) | a.rcount.gt(0))
    ratio = (a.dr / a.dvs.replace(0, np.nan)).where(a.dvs.gt(0), a.rmean)
    a["reported_duration_min"] = a.dsum.where(a.duration_valid)
    a["duration_weighted_rpe"] = ratio.where(a.rpe_valid)
    return a[TRAINING + TRAINING_MASKS]


def _read_json(p):
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def _daily(p, how):
    d = _read_json(p)
    if not d:
        return None
    t = pd.to_datetime([e["dateTime"] for e in d]).normalize()
    if how == "rhr":
        v = [e["value"].get("value") if isinstance(e["value"], dict) else np.nan for e in d]
    elif how == "zones":
        v = [sum(e["value"]["valuesInZones"].get(f"IN_DEFAULT_ZONE_{k}", 0.0) for k in (1, 2, 3))
             if isinstance(e["value"], dict) and "valuesInZones" in e["value"] else np.nan for e in d]
    else:
        v = [e["value"] for e in d]
    s = pd.Series(pd.to_numeric(pd.Series(v), errors="coerce").to_numpy(float), index=t)
    return s.groupby(level=0).sum(min_count=1) if how == "sum" else s.groupby(level=0).last()


def _fitbit(p, cal):
    """F1-F6 of each calendar day (raw units after the F1 log1p; NaN where the feature is not valid)."""
    f = p / "fitbit"
    r = lambda s: (s.reindex(cal) if s is not None else pd.Series(np.nan, index=cal))  # noqa: E731
    steps = r(_daily(f / "steps.json", "sum"))
    worn = steps.gt(0)
    very, mod = r(_daily(f / "very_active_minutes.json", "value")), r(_daily(f / "moderately_active_minutes.json", "value"))
    zones = r(_daily(f / "time_in_heart_rate_zones.json", "zones"))
    rhr = r(_daily(f / "resting_heart_rate.json", "rhr"))
    sl = _read_json(f / "sleep.json") or []
    if sl:
        sd = pd.DataFrame([{"d": pd.Timestamp(e["dateOfSleep"]), "asleep": e.get("minutesAsleep"), "eff": e.get("efficiency")}
                           for e in sl])
        sd["asleep"] = pd.to_numeric(sd.asleep, errors="coerce")
        sd["eff"] = pd.to_numeric(sd.eff, errors="coerce")
        main = sd.sort_values("asleep", kind="mergesort").groupby("d").last()     # longest log per dateOfSleep
        asleep, eff = r(main.asleep), r(main.eff)
    else:
        asleep = eff = pd.Series(np.nan, index=cal)
    mvpa = very + mod
    out = pd.DataFrame(index=cal)
    out["fb_steps"] = np.log1p(steps.where(worn))
    out["fb_mvpa"] = mvpa.where(worn & very.ge(0) & mod.ge(0))
    out["fb_hrzone"] = zones.where(worn & zones.ge(0))
    out["fb_sleep_min"] = asleep.where(asleep.gt(0))
    out["fb_sleep_eff"] = eff.where(eff.gt(0))
    out["fb_rhr"] = rhr.where(rhr.gt(0))
    return out.astype(float)


def build(root, rule="R1"):
    """-> (raw calendar with the V2 REQUIRED columns, Fitbit frame [athlete_id, date, F1..F6]) for all participants."""
    if rule not in RULES:
        raise ValueError(rule)
    ps = participants(root)
    end = study_end(ps)
    cals, fbs = [], []
    for i, p in enumerate(ps):
        aid = f"pm{i:02d}"
        w, s = _wellness(p, rule), _training(p)
        start = min(w.index.min(), s.index.min()) if len(s) else w.index.min()
        cal = pd.date_range(start, end, freq="D")
        c = pd.DataFrame({"athlete_id": aid, "team": "PMData", "date": cal})
        c = c.join(w.reindex(cal).reset_index(drop=True)).join(s.reindex(cal).reset_index(drop=True))
        for v, m in zip(TRAINING + WELLNESS, MASKS):
            c[v] = c[v].astype(float)
            c[m] = c[v].notna()
        c["training_observed"] = pd.Series(cal.isin(s.index))
        c["wellness_observed"] = c[[f"obs_{v}" for v in WELLNESS]].any(axis=1)
        cals.append(c[REQUIRED])
        fb = _fitbit(p, cal).reset_index(drop=True)
        fb.insert(0, "date", cal)
        fb.insert(0, "athlete_id", aid)
        fbs.append(fb)
    cal = pd.concat(cals, ignore_index=True)
    devdata.guard_dates(cal["date"].to_numpy(), "PMData calendar")
    return cal, pd.concat(fbs, ignore_index=True)
