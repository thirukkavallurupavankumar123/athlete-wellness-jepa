"""Descriptive missing-data audit (paper/DECISIONS.md row 9). No model is trained, refitted or evaluated; no forecast.

Usage (supplementary environment, from the repository root):
    /home/user/venvs/supp/bin/python -B paper/audit/missing_data.py --pmzip ZIP --pmdata DIR

DIR is the PMData reduced release unpacked OUTSIDE the repository (untrusted data: parsed only, never executed). The zip's
size and SHA-256 must equal paper/audit/PMDATA_AUDIT.md section 1 and every unpacked file must equal its zip member, or
the script stops. Writes paper/audit/missing_data.csv and paper/audit/MISSING_DATA.md (aggregates only: no participant
or athlete identifiers leave memory).

Per answer, every calendar row (athlete-day / participant-day built by the pinned loaders) is exactly one of
  valid        observed and valid (the value the pinned loader keeps);
  invalid      a non-blank value the pinned validity rule rejects;
  item_missing a wellness report exists that day but this answer is blank;
  no_report    no wellness report that day.
SoccerMon: frozen adapter synth_v0.soccermon (development copy data_dev/, via devdata, date guard on); a report day is a
day with at least one non-blank wellness cell (the adapter's wellness_reported); invalid = the adapter's quarantine
(out of range, non-integer ordinal, non-numeric). PMData: paper/pmdata/calendar.py; a report day is a local date with a
row in pmsys/wellness.csv (several rows: the pinned per-column last()); invalid = non-blank but outside rule R1 (or R0).
"""
import argparse
import csv
import hashlib
import io
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
for _p in (str(ROOT), str(ROOT / "synth")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from paper.supp_baselines import common as C  # noqa: E402  (frozen V2 / pinned PMData imports, zip check)

import devdata  # noqa: E402
from v2 import data as D  # noqa: E402
from v2.data.calendar import WELLNESS, prepare  # noqa: E402
from v2.data.windows import eligible_targets  # noqa: E402
from paper.pmdata import calendar as PC  # noqa: E402

OUT_CSV = ROOT / "paper/audit/missing_data.csv"
OUT_MD = ROOT / "paper/audit/MISSING_DATA.md"
CLASSES = ("valid", "invalid", "item_missing", "no_report")
NAMES = {"readiness": "Readiness", "fatigue": "Fatigue", "sleep_duration": "Sleep duration",
         "sleep_quality": "Sleep quality", "stress": "Stress", "soreness": "Soreness", "mood": "Mood"}


class Stop(RuntimeError):
    pass


# ------------------------------------------------------------------------------------------------ SoccerMon
def soccermon():
    devdata.activate()
    from synth_v0.soccermon import load_native_subjective
    nat = load_native_subjective(devdata.RAW)
    devdata.guard_dates(nat.export_dates.to_numpy(), "native export dates")
    day = D.load()                                    # v2 calendar via devdata (guarded)
    devdata.guard_dates(day.date.to_numpy(), "calendar")
    w = nat.wellness.copy()
    w["date"] = pd.to_datetime(w.date).astype("datetime64[s]")
    key = ["athlete_id", "date"]
    m = day[key].merge(w, on=key, how="left", validate="one_to_one", indicator=True)
    if not (m._merge == "both").all():
        raise Stop("SoccerMon calendar rows missing from the native grid")
    q = nat.quarantine
    q = q[q.source.str.startswith("wellness/")]
    reasons = q.groupby(["field", "reason"]).size()
    qk = set(zip(q.athlete_id, pd.to_datetime(q.date).astype("datetime64[s]"), q.field))
    raw = pd.read_csv(devdata.PIPELINE / "athlete_days.csv", usecols=["athlete_id", "date", "wellness_reported"])
    raw["date"] = pd.to_datetime(raw.date).astype("datetime64[s]")
    rep_cal = day[key].merge(raw, on=key, how="left").wellness_reported.astype(bool).to_numpy()
    rep = m.wellness_reported.astype(bool).to_numpy()
    if not np.array_equal(rep, rep_cal):
        raise Stop("SoccerMon wellness_reported differs between the adapter and the frozen calendar")
    cls = {}
    for v in WELLNESS:
        valid = m[v].notna().to_numpy()
        if not np.array_equal(valid, day[f"obs_{v}"].to_numpy(bool)):
            raise Stop(f"SoccerMon {v}: adapter-valid differs from the calendar mask")
        inv = np.fromiter(((a, d, v) in qk for a, d in zip(m.athlete_id, m.date)), bool, len(m))
        if (inv & valid).any() or (inv & ~rep).any():
            raise Stop(f"SoccerMon {v}: invalid cell inconsistent with valid / report flags")
        cls[v] = np.select([valid, inv, rep], ["valid", "invalid", "item_missing"], "no_report")
    return day, rep, cls, reasons


# ------------------------------------------------------------------------------------------------ PMData
def pm_raw(root, cal):
    """Report flag and raw (pre-validation) answers per calendar row, mirroring paper/pmdata/calendar.py::_wellness."""
    ps = PC.participants(root)
    rep = np.zeros(len(cal), bool)
    raw = {v: np.full(len(cal), np.nan) for v in WELLNESS}
    nonnum = {v: np.zeros(len(cal), bool) for v in WELLNESS}
    dup = 0
    for i, p in enumerate(ps):
        rows = np.flatnonzero(cal.athlete_id.to_numpy() == f"pm{i:02d}")
        dates = pd.DatetimeIndex(cal.date.to_numpy()[rows])
        w = pd.read_csv(p / "pmsys" / "wellness.csv")
        w["date"] = PC.local_date(w.effective_time_frame)
        dup += int((w.groupby("date").size() - 1).sum())
        w = w.sort_values("effective_time_frame", kind="mergesort").groupby("date").last()
        if not w.index.isin(dates).all():
            raise Stop("PMData report date outside the calendar")
        rep[rows] = dates.isin(w.index)
        for v in WELLNESS:
            s = w[PC.PM_COL.get(v, v)].reindex(dates)
            num = pd.to_numeric(s, errors="coerce")
            raw[v][rows] = num.to_numpy(float)
            nonnum[v][rows] = (s.notna() & num.isna()).to_numpy()
    return rep, raw, nonnum, dup


def pm_zero_readiness(rep, raw):
    return int((rep & (raw["readiness"] == 0)).sum())


def pmdata(root):
    cal_r1, _ = PC.build(root, "R1")
    cal_r0, _ = PC.build(root, "R0")
    day = prepare(cal_r1)
    devdata.guard_dates(day.date.to_numpy(), "PMData calendar")
    for c in (cal_r1, cal_r0):
        if not (c.athlete_id.to_numpy() == day.athlete_id.to_numpy()).all() or not \
                (pd.to_datetime(c.date).to_numpy() == pd.to_datetime(day.date).to_numpy()).all():
            raise Stop("PMData calendar order differs from prepare()")
    rep, raw, nonnum, dup = pm_raw(root, day)
    out = {}
    for rule, cal in (("R1", cal_r1), ("R0", cal_r0)):
        cls = {}
        for v in WELLNESS:
            lo, hi = PC.RULES[rule][v]
            x = raw[v]
            valid = np.isfinite(x) & (x >= lo) & (x <= hi)
            if not np.array_equal(valid, cal[f"obs_{v}"].to_numpy(bool)):
                raise Stop(f"PMData {rule} {v}: reconstructed valid differs from the pinned calendar")
            present = np.isfinite(x) | nonnum[v]
            if (present & ~rep).any():
                raise Stop(f"PMData {v}: value on a day without a report")
            cls[v] = np.select([valid, present, rep], ["valid", "invalid", "item_missing"], "no_report")
        out[rule] = (cal, cls)
    return day, rep, out, dup, pm_zero_readiness(rep, raw)


# ------------------------------------------------------------------------------------------------ table
def pct(n, d):
    return f"{100.0 * n / d:.1f}" if d else "n/a"


def rows_for(dataset, scope, rule, mask, rep, cls, extra):
    n, nr = int(mask.sum()), int((rep & mask).sum())
    complete = np.all([cls[v] == "valid" for v in WELLNESS], axis=0)
    out = []
    for v in WELLNESS:
        c = {k: int(((cls[v] == k) & mask).sum()) for k in CLASSES}
        if sum(c.values()) != n or c["no_report"] != n - nr:
            raise Stop(f"{dataset} {scope} {v}: classes do not partition the calendar rows")
        out.append({"dataset": dataset, "scope": scope, "validity_rule": rule, "answer": v,
                    "participants": int(len(np.unique(extra["ids"][mask]))), "calendar_rows": n, "report_days": nr,
                    "complete_days": int((complete & mask).sum()),
                    **{f"n_{k}": c[k] for k in CLASSES},
                    **{f"pct_{k}_of_calendar_rows": pct(c[k], n) for k in CLASSES},
                    **{f"pct_{k}_of_report_days": (pct(c[k], nr) if k != "no_report" else "n/a") for k in CLASSES},
                    "eligible_targets": extra["elig"](mask), "evaluation_windows": extra["ev"](mask)})
    return out


def committed():
    exp = {"sm_eval": {q: v[3] for q, v in C.SM_EXPECTED.items()},
           "pm_eval": {n: v[3] for n, v in C.PM_EXPECTED_A.items()}}
    return exp


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--pmzip", required=True)
    ap.add_argument("--pmdata", required=True)
    a = ap.parse_args(argv)
    pmdir = Path(a.pmdata).resolve()
    C.check_pm_zip(a.pmzip, pmdir)                    # size + SHA-256 = audit §1; files = zip members
    exp, checks = committed(), []

    def check(name, got, want):
        ok = got == want
        checks.append((name, got, want, ok))
        if not ok:
            raise Stop(f"cross-check {name}: got {got}, committed {want}")

    # SoccerMon
    day, rep, cls, reasons = soccermon()
    ids = day.athlete_id.astype(str).to_numpy()
    dates = day.date.to_numpy().astype("datetime64[D]")
    el = np.zeros(len(day), bool)
    el[eligible_targets(day)] = True
    allm = np.ones(len(day), bool)
    qmask = {q: (dates >= np.datetime64(s)) & (dates <= np.datetime64(e)) for q, (s, e) in D.folds.BLOCKS.items()}
    sm_ev = {q: int((el & qmask[q]).sum()) for q in D.QUARTERS}
    for q in D.QUARTERS:
        check(f"SoccerMon eligible targets {q} = committed evaluation windows (STEP1, protocol check 8)",
              sm_ev[q], exp["sm_eval"][q])
    check("SoccerMon participants (calendar)", int(len(np.unique(ids))), 50)
    check("SoccerMon evaluation athletes per quarter (STEP1)",
          [int(len(np.unique(ids[el & qmask[q]]))) for q in D.QUARTERS], [35, 41, 42, 47])
    sx = {"ids": ids, "elig": lambda m: int((el & m).sum()),
          "ev": lambda m: (sum(sm_ev.values()) if m is allm else int((el & m).sum()))}
    rows = rows_for("SoccerMon", "development calendar (first evidence .. 2021-09-30)", "SoccerMon adapter", allm, rep, cls, sx)
    for q in D.QUARTERS:
        rows += rows_for("SoccerMon", f"evaluation quarter {q}", "SoccerMon adapter", qmask[q], rep, cls, sx)

    # PMData
    pday, prep, pout, dup, zeros = pmdata(pmdir)
    pids = pday.athlete_id.astype(str).to_numpy()
    pel = np.zeros(len(pday), bool)
    pel[eligible_targets(pday)] = True
    pdates = pday.date.to_numpy().astype("datetime64[D]")
    pev = 0
    for n in C.PM_FOLDS:
        seg = C.pm_fold_def(n).segments(pdates[pel], pids[pel])
        check(f"PMData fold A {n} evaluation windows (run_pmdata EXPECTED)", int(seg["eval"].sum()), exp["pm_eval"][n])
        pev += int(seg["eval"].sum())
    check("PMData readiness reports of 0 (PMDATA_AUDIT §3)", zeros, 71)
    check("PMData participants", int(len(np.unique(pids))), 16)
    check("PMData calendar rows (PMDATA_AUDIT §2)", int(len(pday)), 2299)
    check("PMData report days (PMDATA_AUDIT §2)", int(prep.sum()), 1724)
    check("PMData eligible targets R1 (PMDATA_AUDIT §4)", int(pel.sum()), 1546)
    check("PMData fold A evaluation windows (results A-R1 eval_targets)", pev,
          json.loads((ROOT / C.PM_RESULTS_REL).read_text(encoding="utf-8"))["results"]["A-R1"]["eval_targets"])
    px = {"ids": pids, "elig": lambda m: int((pel & m).sum()), "ev": lambda m: pev}
    pm_all = np.ones(len(pday), bool)
    for rule in ("R1", "R0"):
        _, c = pout[rule]
        r = rows_for("PMData", "study calendar 2019-11-01..2020-03-31", rule, pm_all, prep, c, px)
        if rule == "R0":
            for x in r:
                x["eligible_targets"] = x["evaluation_windows"] = "n/a"
        rows += r
    check("PMData complete days R1 (PMDATA_AUDIT §2)", rows[-14]["complete_days"], 1651)
    check("PMData complete days R0 (PMDATA_AUDIT §2)", rows[-1]["complete_days"], 1720)
    check("PMData R1 readiness invalid = reports of 0 (R0 readiness invalid = 0)",
          (rows[-14]["n_invalid"], rows[-7]["n_invalid"]), (zeros, 0))
    check("SoccerMon complete days = calendar wellness_complete",
          rows[0]["complete_days"], int(day.wellness_complete.sum()))
    return rows, checks, reasons, dup


def write(rows, checks, reasons, dup):
    cols = list(rows[0])
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(cols)
    for r in rows:
        w.writerow([r[c] for c in cols])
    OUT_CSV.write_text(buf.getvalue(), encoding="utf-8")
    sha = hashlib.sha256(OUT_CSV.read_bytes()).hexdigest()
    L = ["# Missing-data audit (descriptive; paper/DECISIONS.md row 9)", "",
         "Script `paper/audit/missing_data.py`; aggregate CSV `paper/audit/missing_data.csv` "
         f"(SHA-256 `{sha}`). No model was trained, refitted or evaluated and no forecast was computed. "
         "Aggregates only; no participant or athlete identifiers.", "",
         "## Definitions", "",
         "- **Calendar row.** One athlete-day (SoccerMon) or participant-day (PMData) built by the pinned loaders: "
         "SoccerMon `v2.data.load()` via `devdata` (date guard on; first evidence .. 2021-09-30); PMData "
         "`paper/pmdata/calendar.py::build` (first PMSys record .. study end 2020-03-31, local dates Europe/Oslo).",
         "- **Report day.** SoccerMon: a day with at least one non-blank wellness cell (frozen adapter "
         "`synth_v0.soccermon`, `wellness_reported`). PMData: a local date with a row in `pmsys/wellness.csv`; where a "
         f"date has several rows the pinned per-column last() is used ({dup} superseded same-day rows).",
         "- **Per answer, each calendar row is exactly one of:**",
         "  - *valid*: observed and valid (the value the pinned loader keeps);",
         "  - *invalid*: non-blank but rejected by the validity rule. SoccerMon: the adapter's quarantine (outside "
         "readiness 1-10, the 1-5 scales or sleep 0-24 h; non-integer ordinal; non-numeric). PMData rule R1: outside "
         "readiness 1-10, 1-5 or sleep 0-24 h (so readiness 0 and 0 on a 1-5 scale are invalid); rule R0: readiness 0-10;",
         "  - *item missing*: a report exists that day but this answer is blank;",
         "  - *no report*: no wellness report that day.",
         "- **Denominators.** `% of calendar rows` divides by all calendar rows of the scope; `% of report days` divides "
         "by the report days of the scope, so *no report* is not applicable (n/a) there.",
         "- **Complete day:** all seven answers valid. **Eligible targets** (`v2.data.windows.eligible_targets`) and "
         "**evaluation windows** are the committed definitions, recounted only to cross-check (below). SoccerMon "
         "evaluation windows are the eligible targets dated inside each evaluation quarter; PMData evaluation windows "
         "are fold A (Jan, Feb, Mar 2020), rule R1; neither is defined under R0 (n/a).", ""]
    hdr = ["Answer", "Valid", "Invalid", "Item missing", "No report",
           "Valid % of calendar rows", "Invalid % of calendar rows", "Item missing % of calendar rows",
           "No report % of calendar rows", "Valid % of report days", "Invalid % of report days",
           "Item missing % of report days", "No report % of report days"]
    seen = []
    for r in rows:
        k = (r["dataset"], r["scope"], r["validity_rule"])
        if k in seen:
            continue
        seen.append(k)
        g = [x for x in rows if (x["dataset"], x["scope"], x["validity_rule"]) == k]
        L += [f"## {k[0]}, {k[1]}, validity rule {k[2]}", "",
              f"Participants {g[0]['participants']:,}; calendar rows {g[0]['calendar_rows']:,}; report days "
              f"{g[0]['report_days']:,} ({pct(g[0]['report_days'], g[0]['calendar_rows'])}% of calendar rows); complete "
              f"days {g[0]['complete_days']:,}; eligible targets {fmt(g[0]['eligible_targets'])}; evaluation windows "
              f"{fmt(g[0]['evaluation_windows'])}.", "",
              "| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)]
        for x in g:
            L.append("| " + " | ".join([NAMES[x["answer"]]] + [f"{x['n_' + c]:,}" for c in CLASSES]
                                       + [x[f"pct_{c}_of_calendar_rows"] for c in CLASSES]
                                       + [x[f"pct_{c}_of_report_days"] for c in CLASSES]) + " |")
        L.append("")
    L += ["## SoccerMon invalid values by reason (development calendar, adapter quarantine)", "",
          "| Answer | Reason | Cells |", "|---|---|---:|"]
    L += [f"| {NAMES.get(f, f)} | {rs} | {n:,} |" for (f, rs), n in reasons.items()] or \
        ["| all seven | none | 0 |"]
    L += ["", "The quarantine covers the whole development export grid; the per-answer tables count only calendar rows.", "",
          "## Cross-checks against committed counts (same date range, eligibility rule and counting unit)", "",
          "| Check | Recounted | Committed | Result |", "|---|---|---|---|"]
    L += [f"| {n} | {g} | {w_} | {'PASS' if ok else 'FAIL'} |" for n, g, w_, ok in checks]
    L += ["", "Not compared: `synth/docs/DATA_AUDIT.md` counts (36,550 grid cells, 17,008 days with any wellness answer, "
          "16,931 complete days). They cover the whole public subjective release, 2020-01-01..2021-12-31, on the full "
          "50-athlete x 731-date grid (a matrix row is not evidence of a report), not the development calendar (first evidence .. 2021-09-30), so their date range and "
          "counting unit differ.", ""]
    OUT_MD.write_text("\n".join(L), encoding="utf-8")


def fmt(x):
    return f"{x:,}" if isinstance(x, int) else x


if __name__ == "__main__":
    try:
        write(*main())
    except Stop as e:
        print("STOP:", e)
        sys.exit(2)
    print("written", OUT_CSV, OUT_MD)
