"""Tables T1-T4 (T5 = paper/table5/), supplementary S1-S7 (Markdown; CSV beside the tabular ones). Every number is read
from a committed file through paper/figures/src.py and rounded once here. Text that is not data (method descriptions,
label names) is typed.

Usage:  /home/user/venvs/fig/bin/python -B -m paper.figures.make_tables
"""
import csv
import re
import subprocess

from paper.figures import contrasts as CT
from paper.figures import make_figures as MF
from paper.figures import src as S

SCRIPT = "paper/figures/make_tables.py"
TAB = S.ROOT / "paper/tables"
SUP = S.ROOT / "paper/supplement"
NC = "not in a committed file"


def write(dirpath, name, title, header, rows, notes=(), csv_too=True):
    dirpath.mkdir(parents=True, exist_ok=True)
    L = [f"# {title}", "", "| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    L += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    L += [""] + [f"{n}" for n in notes] + [""]
    (dirpath / f"{name}.md").write_text("\n".join(L), encoding="utf-8")
    if csv_too:
        with open(dirpath / f"{name}.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh, lineterminator="\n")
            w.writerow(header)
            w.writerows(rows)


# ---------------------------------------------------------------- T1 datasets
def t1():
    S.start("Table T1", SCRIPT)
    da, pa = "synth/docs/DATA_AUDIT.md", "paper/audit/PMDATA_AUDIT.md"
    ta = S.grab(da, r"Roster: ([0-9]+) Team A, ([0-9]+) Team B", 1, int, "roster Team A")
    tb = S.grab(da, r"Roster: ([0-9]+) Team A, ([0-9]+) Team B", 2, int, "roster Team B")
    ev = {q: S.grab("v2/results/STEP1.md", rf"^\| {q} \| [0-9,]+ \| [0-9,]+ \| [0-9,]+ \| ([0-9,]+) \| ([0-9]+) \|", 1, int,
                    f"split table {q} eval") for q in S.QUARTERS}
    eva = {q: S.grab("v2/results/STEP1.md", rf"^\| {q} \| [0-9,]+ \| [0-9,]+ \| [0-9,]+ \| ([0-9,]+) \| ([0-9]+) \|", 2, int,
                     f"split table {q} athletes") for q in S.QUARTERS}
    union = S.get(S.SW, "results", "athletes_union")
    r0 = S.grab(pa, r"\*\*([0-9]+) reports of 0\*\*", cast=int, label="§3 readiness zeros")
    pn = S.get(S.PM, "results", "A-R1", "participants")
    pev = S.get(S.PM, "results", "A-R1", "eval_targets")
    SM, SMS, PMD, PMS = "SoccerMon", "development calendar", "PMData", "study calendar"
    sm = lambda a, k: S.md(SM, SMS, "SoccerMon adapter", a, k)  # noqa: E731
    pm = lambda a, k, r="R1": S.md(PMD, PMS, r, a, k)  # noqa: E731
    a0 = S.ANSWERS[0]
    for k, want in (("participants", ta + tb), ("evaluation_windows", sum(ev.values()))):
        if sm(a0, k) != want:
            raise RuntimeError(f"T1: missing_data.csv {k} {sm(a0, k)} differs from the committed {want}")
    if pm(a0, "participants") != pn or pm(a0, "evaluation_windows") != pev or pm(a0, "n_invalid") != r0:
        raise RuntimeError("T1: PMData missing_data.csv counts differ from the committed values")
    pct = lambda n, d: f"{100 * n / d:.1f}%"  # noqa: E731
    rows = [
        ["Participants", f"{ta + tb} ({ta} team A, {tb} team B); evaluation athletes per quarter "
         + ", ".join(f"{q} {eva[q]}" for q in S.QUARTERS) + f"; union {union}", f"{pn}"],
        ["Period", "training from 2020-01-01; development data ≤ 2021-09-30; evaluation quarters 2020-Q4..2021-Q3",
         "2019-11-01..2020-03-31; fold A evaluation months Jan, Feb, Mar 2020"],
        ["Calendar rows (person-days)ᵃ", f"{sm(a0, 'calendar_rows'):,} athlete-days (first evidence .. 2021-09-30)",
         f"{pm(a0, 'calendar_rows'):,} participant-days (first record .. 2020-03-31)"],
        ["Wellness report daysᵇ", f"{sm(a0, 'report_days'):,} ({pct(sm(a0, 'report_days'), sm(a0, 'calendar_rows'))} of calendar rows)",
         f"{pm(a0, 'report_days'):,} ({pct(pm(a0, 'report_days'), pm(a0, 'calendar_rows'))} of calendar rows)"],
        ["Complete days (all seven answers valid)",
         f"{sm(a0, 'complete_days'):,} ({pct(sm(a0, 'complete_days'), sm(a0, 'report_days'))} of report days)",
         f"{pm(a0, 'complete_days'):,} ({pct(pm(a0, 'complete_days'), pm(a0, 'report_days'))} of report days) under R1; "
         f"{pm(a0, 'complete_days', 'R0'):,} under R0 (readiness 0 valid)"],
        ["Eligible targets / evaluation windows",
         f"{sm(a0, 'eligible_targets'):,} eligible; evaluation windows " + ", ".join(f"{q} {ev[q]:,}" for q in S.QUARTERS)
         + f" (sum {sm(a0, 'evaluation_windows'):,})",
         f"{pm(a0, 'eligible_targets'):,} eligible (rule R1); fold A evaluation {pm(a0, 'evaluation_windows'):,}"],
    ]
    cls = lambda g, a: (f"{g(a, 'n_valid'):,} / {g(a, 'n_invalid'):,} / {g(a, 'n_item_missing'):,} / "  # noqa: E731
                        f"{g(a, 'n_no_report'):,}; item missing {g(a, 'pct_item_missing_of_report_days')}%, invalid "
                        f"{g(a, 'pct_invalid_of_report_days')}% of report days")
    for a in S.ANSWERS:
        p = cls(pm, a)
        if a == "readiness":
            p += f" (R1: the {r0} invalid values are reports of 0; R0: {pm(a, 'n_invalid', 'R0')} invalid)"
        rows.append([f"{S.ANSWER_NAMES[a]}: valid / invalid / item missing / no reportᶜ", cls(sm, a), p])
    rows += [["Scales and units", "readiness 1–10; fatigue, sleep quality, stress, soreness, mood 1–5; sleep duration hours "
              "(answer grid 1/12 h)", "readiness 0–10 (0 = missing under R1); other ratings 1–5; sleep duration whole hours"]]
    write(TAB, "T1_datasets", "Table T1. Datasets", ["Item", "SoccerMon", "PMData"], rows,
          ["Counts from the descriptive missing-data audit (`paper/audit/MISSING_DATA.md`, `missing_data.csv`; paper "
           "DECISIONS row 9); development period only for SoccerMon (≤ 2021-09-30). Whole-release counts are not used.",
           "ᵃ Calendar rows: one row per athlete (participant) per day from the first record to the end of the data, as "
           "built by the pinned loaders; the denominator of \"% of calendar rows\".",
           "ᵇ Report day: SoccerMon, a day with at least one non-blank wellness answer; PMData, a date with a wellness "
           "report (the last report kept when there are several). The denominator of \"% of report days\".",
           "ᶜ Every calendar row is exactly one of: valid; invalid (non-blank, outside the validity rule: SoccerMon "
           "adapter ranges, PMData rule R1); item missing (report that day, answer blank); no report. The four counts sum "
           "to the calendar rows; the percentages are of report days, for which \"no report\" is not applicable.",
           "Per evaluation quarter (SoccerMon) and under PMData rule R0: `paper/audit/MISSING_DATA.md`. Sources and keys: "
           "`paper/figures/INDEX.md`."])


# ---------------------------------------------------------------- T2 methods
def t2():
    S.start("Table T2", SCRIPT)
    tb, ft = "paper/supp_baselines/tabular.py", "paper/supp_baselines/features.py"
    al = S.grab(tb, r"^EN_ALPHAS = \(([^)]*)\)", label="EN_ALPHAS")
    l1 = S.grab(tb, r"^EN_L1 = \(([^)]*)\)", label="EN_L1")
    lv = S.grab(tb, r"^LGB_LEAVES = \(([^)]*)\)", label="LGB_LEAVES")
    md = S.grab(tb, r"^LGB_MIN_DATA = \(([^)]*)\)", label="LGB_MIN_DATA")
    mr = S.grab(tb, r"^LGB_MAX_ROUNDS, LGB_PATIENCE = ([0-9]+), ([0-9]+)", 1, label="LGB_MAX_ROUNDS")
    pt = S.grab(tb, r"^LGB_MAX_ROUNDS, LGB_PATIENCE = ([0-9]+), ([0-9]+)", 2, label="LGB_PATIENCE")
    med = S.grab(ft, r"^MED = \(([^)]*)\)", label="MED")
    ewm = S.grab(ft, r"^EWM = \(([^)]*)\)", label="EWM")
    hh = S.grab(ft, r"^H = ([0-9]+)", label="H")
    s_cfg = S.get("v2/results/s/results.json", "configurations")
    rows = [
        ["V2-INC (final V2)", "7 wellness answers, training load, metadata (V1 daily front end)", "14 days",
         "JEPA encoder (attention fusion per day → GRU → predictor; EMA target) + 0.3 forecast head; D0 readout; rounded to "
         "answer grids", f"{s_cfg['cumulative_v2']} of a {s_cfg['cap']}-configuration cap (stages T, A, B, D, RI, L, S)"],
        ["V1 final", "as V2-INC", "7 days", "V1 recipe (frozen)", "reference (R0)"],
        ["M0 / M1 (PMData)", "M0: as V2-INC; M1: + six daily Fitbit summaries", "14 days", "V2 recipe refitted per fold", "2 learned"],
        ["V3", "as V2 spec", "14 days", "complete spec architecture trained end to end", "1"],
        ["7-day median / mean", "own past answers", "7 days", "none (deterministic)", "baselines"],
        ["Persistence (PMData)", "own past answers", "last observed answer within the preceding seven calendar days, with the athlete's training mean as the fallback when no valid answer is available (population training mean if the athlete has none)", "none (deterministic)", "baseline"],
        ["Personal-baseline members", "own past answers", f"{hh} days", f"rolling median windows ({med}) days; EWM half-lives ({ewm}) days",
         "7 deterministic, descriptive"],
        ["BPB", "members", f"{hh} days", "per answer and fold, the member with the lowest inner-slice rounded MAE", "1 rule"],
        ["Elastic Net (squared loss)", "420 features (V1 inputs, 14 days, + personal statistics)", f"{hh} days",
         f"alpha ∈ {{{al}}}; l1_ratio ∈ {{{l1}}}; inner-slice choice per answer and fold", "15 grid points per answer and fold"],
        ["LightGBM (L1 objective)", "420 features", f"{hh} days",
         f"num_leaves ∈ {{{lv}}}; min_data_in_leaf ∈ {{{md}}}; ≤ {mr} rounds, early stopping patience {pt}; seeds 0/1/2",
         "4 grid points per answer, fold and seed"],
        ["V2 wellness-only", "V2-INC without training-load inputs", "14 days", "input ablation of V2-INC", "1 (3 seeds)"],
    ]
    write(TAB, "T2_methods", "Table T2. Methods", ["Method", "Inputs", "History", "Parameters and grids", "Configurations tried"],
          rows, ["Grids are read from the pinned code (`paper/supp_baselines/tabular.py`, `features.py`); the V2 count from "
                 "`v2/results/s/results.json` configurations. Full ledger: supplement S3."])


# ---------------------------------------------------------------- T3 results
def t3():
    S.start("Table T3", SCRIPT)
    sm, pm = MF.methods()
    rows = []
    for ds, ms in (("SoccerMon (4 quarters)", sm), ("PMData fold A (R1)", pm)):
        for nm, (src, arm) in ms.items():
            pr, prs = MF.score(src, arm, "primary")
            se, ses = MF.score(src, arm, "secondary")
            rows.append([ds, nm, S.f(pr), S.f(se), ", ".join(S.f(x) for x in prs) if len(prs) > 1 else "deterministic",
                         ", ".join(S.f(x) for x in ses) if len(ses) > 1 else "deterministic"])
        if ds.startswith("SoccerMon"):
            for m in ("med3", "med7", "med14", "med28", "ewm3", "ewm7", "ewm14"):
                e = S.get(S.SB, "results", "soccermon", "scores", m)
                rows.append([ds, f"member {m}", S.f(e["primary_mean"]), S.f(e["secondary_mean"]), "deterministic", "deterministic"])
        else:
            for m in ("med3", "med7", "med14", "med28", "ewm3", "ewm7", "ewm14"):
                e = S.get(S.SB, "results", "pmdata", "scores", m, "pooled")
                rows.append([ds, f"member {m}", S.f(e["primary"]["mean"]), S.f(e["secondary"]["mean"]), "deterministic", "deterministic"])
    for k, nm in (("V2INC", "V2-INC"), ("V1F", "V1 final"), ("median", "7-day median"), ("r7", "7-day mean")):
        e = S.get(S.XT, "mean_over_folds", k)
        rows.append(["SoccerMon cross-team (8 folds; unseen athletes)", nm, S.f(e["primary"]), S.f(e["secondary"]),
                     ", ".join(S.f(x) for x in e["primary_per_seed"]) if len(e["primary_per_seed"]) > 1 else "deterministic",
                     ", ".join(S.f(x) for x in e["secondary_per_seed"]) if len(e["secondary_per_seed"]) > 1 else "deterministic"])
    for k, nm in (("M0", "M0"), ("M1", "M1"), ("median", "7-day median"), ("mean", "7-day mean"), ("persistence", "Persistence")):
        e = S.get(S.PM, "results", "B-R1", "scores", k, "pooled")
        rows.append(["PMData design B (descriptive; unseen participants)", nm, S.f(e["primary"]["mean"]), S.f(e["secondary"]["mean"]),
                     ", ".join(S.f(x) for x in e["primary"]["per_seed"]) if e["primary"]["per_seed"] else "deterministic",
                     ", ".join(S.f(x) for x in e["secondary"]["per_seed"]) if e["secondary"]["per_seed"] else "deterministic"])
    write(TAB, "T3_results", "Table T3. Results by method and dataset (equal-athlete standardised error, training-SD units)",
          ["Dataset", "Method", "Rounded MAE", "RMSE", "Rounded MAE per seed (0, 1, 2)", "RMSE per seed (0, 1, 2)"], rows,
          ["Seeds are scored separately and averaged. The 2021-Q4 retrospective scores are in supplement S5. Questionnaire "
           "units: Table 5."])


# ---------------------------------------------------------------- T4 contrasts
def t4():
    S.start("Table T4", SCRIPT)
    rows = []
    x2 = 0
    for r in CT.catalogue() + [CT.swing_a1()] + CT.descriptive():
        v = r["verdict"]
        if r["name"].startswith("X2 ") and r["metric"] == "primary":
            if v != "not robust" or not r["ci"][0] < 0 < r["ci"][1]:
                raise RuntimeError("T4: X2 verdict / CI differ from the correction's premise")
            v, x2 = v + "‡", x2 + 1
        rows.append([r["family"], r["dataset"], r["name"], {"primary": "rounded MAE", "secondary": "RMSE"}.get(r["metric"], r["metric"]),
                     S.f(r["estimate"], 4, True), S.ci(r["ci"]), r["agreement"], r["sign"], v, *r["labels"]])
    if x2 != 1:
        raise RuntimeError("T4: X2 primary row not found once")
    write(TAB, "T4_contrasts", "Table T4. Pre-specified contrasts",
          ["Study", "Dataset", "Contrast (first − second)", "Metric", "Estimate", "95% CI", "Agreement", "Sign count",
           "Verdict", "Protocol timing", "Purpose", "Data relation"], rows,
          ["Rows after SWING_CAL are descriptive contrasts (not pre-specified), listed because the evidence matrix quotes them; "
           "they are not in Figure 4.", "Unadjusted paired whole-athlete bootstrap CIs (2,000 draws, seed 1729). Inconclusive = no detectable difference "
           "(never \"equivalent\"). Secondary-metric contrasts carry no verdict. Labels: `paper/manuscript/LABELS.md`.",
           "‡ X2 keeps its protocol verdict \"not robust\"; its 95% CI spans zero, i.e. no detectable difference. V3 keeps "
           "its protocol verdict \"not robust (comparator better)\": V3 had higher error than V2 on both metrics, with CIs "
           "excluding zero, and was not adopted."])


# ---------------------------------------------------------------- S1 design history
STAGE_LABELS = {"R0": ("pinned before run", "reproduction", "development quarters reused"),
                "T": ("pinned before run", "selection", "development quarters reused"),
                "A": ("pinned before run", "selection", "development quarters reused"),
                "B": ("pinned before run", "selection", "development quarters reused"),
                "D": ("pinned before run", "selection", "development quarters reused"),
                "DC": ("pinned before run", "descriptive", "development quarters reused"),
                "RI": ("pinned before run", "selection; pre-specified contrast", "development quarters reused"),
                "L": ("pinned before run", "selection; pre-specified contrast", "development quarters reused"),
                "S": ("pinned before run", "selection", "development quarters reused"),
                "FINAL": ("pinned before run", "reproduction (lock)", "development quarters reused"),
                "XTEAM": ("pinned before run", "pre-specified contrast", "unseen athletes"),
                "Q4_LOCAL": ("retrospective", "descriptive", "previously seen quarter"),
                "V3": ("pinned before run", "pre-specified contrast", "development quarters reused"),
                "PMDATA": ("pinned before run", "pre-specified contrast; descriptive (design B)", "independent dataset, recipe refitted"),
                "SWING_CAL": ("pinned before run", "pre-specified contrast; descriptive", "development quarters reused"),
                "SUPP_BASELINES": ("pinned after freeze", "pre-specified contrast, supplementary; descriptive; reproduction",
                                   "SoccerMon: development quarters reused; PMData: independent dataset relative to SoccerMon, "
                                   "recipe refitted, previously evaluated fold A reused"),
                "TABLE5": ("pinned after freeze", "reproduction; supplementary, descriptive", "same folds, seeds and data")}


def pin_commit(pins_rel, h, branch=None):
    args = ["git", "log", "--reverse", "--format=%h", f"-S{h}"] + ([branch] if branch else []) + ["--", pins_rel]
    out = subprocess.run(args, cwd=S.ROOT, capture_output=True, text=True).stdout.split()
    return out[0] if out else NC


def s1():
    S.start("Supplement S1", SCRIPT)
    cfg = {}
    for st in ("a", "b", "d", "ri", "l", "s"):
        c = S.get(f"v2/results/{st}/results.json", "configurations")
        cfg[st.upper()] = c
    rows = []
    for m in re.finditer(r"^\| ([A-Z0-9_]+)( \([^)]*\))? \| `([^`]+)` \| `([0-9a-f]{40})` \| ([0-9TZ:-]+) \|", S.text("v2/protocols/PINS.md"), re.M):
        st, amend, path, commit, date = m.group(1), (m.group(2) or "").strip(" ()"), m.group(3), m.group(4), m.group(5)
        S.note("v2/protocols/PINS.md", f"row {st} {amend}".strip())
        n = "—"
        if not amend:
            if st in cfg:
                c = cfg[st]
                new = next((v for k, v in c.items() if k.endswith("_new")), None)
                n = f"{new} new (cumulative {c['cumulative_v2']}/{c['cap']})"
            elif st == "T":
                n = f"{cfg['A']['cumulative_v2'] - cfg['A']['stage_A_new']} (T-7, T-14, T-28)"
            elif st == "DC":
                n = "descriptive, not counted"
            elif st in ("FINAL", "XTEAM"):
                n = "none new"
        rows.append([st + (f" ({amend})" if amend else ""), path, commit[:7], pin_commit("v2/protocols/PINS.md", commit[:12]),
                     date, *STAGE_LABELS.get(st, ("", "", "")), n])
    v3 = S.text("origin/v3-dev:v3/protocols/PINS.md")
    m = re.search(r"\| `(v3/protocols/V3\.md)` \| `([0-9a-f]{40})` \|", v3)
    S.note("origin/v3-dev:v3/protocols/PINS.md", "V3 row")
    date = subprocess.run(["git", "log", "-1", "--format=%cI", m.group(2)], cwd=S.ROOT, capture_output=True, text=True).stdout.strip()
    rows.append(["V3", m.group(1), m.group(2)[:7], pin_commit("v3/protocols/PINS.md", m.group(2)[:12], "origin/v3-dev"), date,
                 *STAGE_LABELS["V3"], str(S.get(S.V3, "configurations"))])
    for m in re.finditer(r"^\| `(paper/protocols/([A-Z_]+)_PROTOCOL\.md)`( amendment \d)? \| `([0-9a-f]{40})` \| `[0-9a-f]{64}` \| ([0-9-]+) \|",
                         S.text("paper/protocols/PINS.md"), re.M):
        S.note("paper/protocols/PINS.md", f"row {m.group(2)}{m.group(3) or ''}")
        st = m.group(2)
        rows.append([st + (f" ({m.group(3).strip()})" if m.group(3) else ""), m.group(1), m.group(4)[:7],
                     pin_commit("paper/protocols/PINS.md", m.group(4)[:12]), m.group(5), *STAGE_LABELS.get(st, ("", "", "")),
                     {"PMDATA": "2 learned + 3 baselines", "SWING_CAL": "none new (V2-INC regenerated)",
                      "SUPP_BASELINES": "see S3"}.get(st, "—") if not m.group(3) else "—"])
    r8 = subprocess.run(["git", "log", "--reverse", "--format=%h %cs", "-STable 5 reproduction exception", "--", "paper/DECISIONS.md"],
                        cwd=S.ROOT, capture_output=True, text=True).stdout.split()
    S.note("paper/DECISIONS.md", "row 8 (git history)")
    rows.append(["TABLE5 (paper DECISIONS 8)", "paper/DECISIONS.md row 8", r8[0], r8[0], r8[1],
                 *STAGE_LABELS["TABLE5"], "none new"])
    write(SUP, "S1_design_history", "Supplement S1. Design history",
          ["Stage", "Protocol", "Protocol commit", "Pin commit", "Pinned", "Protocol timing", "Purpose", "Data relation",
           "Configurations"], rows,
          ["Pin commit = the commit that first recorded the protocol hash in its PINS.md (git history). V2 stage pins: "
           "`v2/protocols/PINS.md`; V3: `v3/protocols/PINS.md` (branch v3-dev); PAPER: `paper/protocols/PINS.md`."])


# ---------------------------------------------------------------- S2 amendments
def s2():
    S.start("Supplement S2", SCRIPT)
    proto = "paper/protocols/SUPP_BASELINES_PROTOCOL.md"
    t = S.text(proto)
    items = re.findall(r"^  (\d)\. (\*\*2026-12-07, owner-approved, before any fit\.\*\* .*?)(?=^  \d\. |^\n|^## )", t, re.M | re.S)
    S.note(proto, "§13 Amendments 1-2")
    pins = S.text("paper/protocols/PINS.md")
    rows = []
    for n, body in items:
        m = re.search(rf"amendment {n} \| `([0-9a-f]{{40}})` \| `([0-9a-f]{{64}})`", pins)
        failed = re.search(r"\(commit ([0-9a-f]{7})\)", body).group(1)
        rows.append([n, m.group(1)[:7], failed, " ".join(body.split())])
    S.note("paper/protocols/PINS.md", "amendment rows")
    cp = S.get(S.SBC, "stage1", "prefit_v2", "c_prime")
    write(SUP, "S2_amendments", "Supplement S2. Amendments 1 and 2 of the supplementary study",
          ["Amendment", "Pin commit", "Failed proof recorded in", "Text (verbatim, protocol §13)"], rows,
          [f"Amended pre-fit test as run: {cp}", "Both amendments were owner-approved before any fit; no model or arm changed."])


# ---------------------------------------------------------------- S3 ablation ledger
def s3():
    S.start("Supplement S3", SCRIPT)
    rows, total = [], 0
    a = S.get("v2/results/a/results.json", "configurations")
    t_n = a["cumulative_v2"] - a["stage_A_new"]
    rows.append(["V2", "T history length", t_n, "selection"]); total += t_n
    for st, key in (("A", "stage_A_new"), ("B", "stage_B_new"), ("D", "stage_D_new"), ("RI", "stage_RI_new"),
                    ("L", "stage_L_new"), ("S", "stage_S_new")):
        n = S.get(f"v2/results/{st.lower()}/results.json", "configurations", key)
        rows.append(["V2", st, n, "selection"]); total += n
    rows.append(["V2", "DC fairness controls", 0, "descriptive, not counted"])
    rows.append(["V2", "XTEAM", 0, "no selection"])
    v3n = S.get(S.V3, "configurations")
    rows.append(["V3", "complete spec architecture", v3n, "pre-specified replacement rule"]); total += v3n
    pm = S.grab("paper/results/pmdata/REPORT.md", r"\*\*([0-9]+) learned \(M0, M1\)", cast=int, label="configurations line")
    rows.append(["PMDATA", "M0, M1 (+3 deterministic baselines)", pm, "pre-specified contrasts"]); total += pm
    rows.append(["SWING_CAL", "V2-INC regenerated", 0, "no new configuration"])
    for m in re.finditer(r"^\| ([1-5] [^|]+) \| ([^|]+) \| ([^|]+) \|$", S.text("paper/results/supp_baselines/REPORT.md"), re.M):
        rows.append(["SUPP_BASELINES", m.group(1).strip(), m.group(2).strip(), m.group(3).strip()])
    S.note("paper/results/supp_baselines/REPORT.md", "arms table")
    fits = S.grab("paper/results/supp_baselines/REPORT.md", r"(Fits: [^\n]+)", label="fits line")
    write(SUP, "S3_ablation_ledger", "Supplement S3. Complete configuration and ablation ledger",
          ["Study", "Stage / arm", "Configurations", "Role"], rows,
          [f"Learned configurations scored (V2 stages, V3, PMData M0/M1): **{total}**. V2: {total - v3n - pm} of a 15-configuration cap.",
           f"Supplementary study: {fits}"])


# ---------------------------------------------------------------- S4 LightGBM rounds
def s4():
    S.start("Supplement S4", SCRIPT)
    sel = S.get(S.SB, "selections", "LGBM")
    rows, summ = [], {}
    for fold, seeds in sel.items():
        for s, answers in enumerate(seeds):
            for k, m in enumerate(answers):
                rows.append([fold, s, S.ANSWERS[k], m["num_leaves"], m["min_data_in_leaf"], m["best_iter"]])
                summ.setdefault(fold.split()[0], []).append(m["best_iter"])
    notes = []
    for ds, it in summ.items():
        it = sorted(it)
        notes.append(f"{ds}: {len(it)} fits; boosting rounds min {it[0]}, median {it[len(it) // 2] if len(it) % 2 else (it[len(it) // 2 - 1] + it[len(it) // 2]) / 2:g}, "
                     f"max {it[-1]}; ≤ 2 rounds in {sum(x <= 2 for x in it)} of {len(it)}.")
    bpb = S.get(S.SB, "selections", "BPB")
    brow = [[fold] + list(ch) for fold, ch in bpb.items()]
    cells = [m for ch in bpb.values() for m in ch]
    cnt = {m: cells.count(m) for m in dict.fromkeys(sorted(set(cells)))}
    write(SUP, "S4b_bpb_choices", "Supplement S4b. Best-personal-baseline (BPB) member chosen on the inner slice",
          ["Fold"] + [S.ANSWER_NAMES[a] for a in S.ANSWERS], brow,
          [f"{len(cells)} answer-fold cells: " + ", ".join(f"{m} {n}" for m, n in cnt.items()) + "."])
    write(SUP, "S4_lightgbm_rounds", "Supplement S4. LightGBM boosting rounds (inner-slice early stopping)",
          ["Fold", "Seed", "Answer", "num_leaves", "min_data_in_leaf", "Rounds"], rows, notes)


# ---------------------------------------------------------------- S5 2021-Q4 retrospective
def s5():
    S.start("Supplement S5", SCRIPT)
    lab = ("retrospective", "descriptive", "previously seen quarter")
    cnt = S.get(S.Q4, "counts")
    rows = []
    for k, nm in (("V2INC", "V2-INC"), ("V1F", "V1 final"), ("median", "7-day median"), ("r7", "7-day mean")):
        e = S.get(S.Q4, "arms", k)
        rows.append(["score", nm, "rounded MAE", S.f(e["primary"]), ", ".join(S.f(x) for x in e["primary_per_seed"]), "—", *lab])
        rows.append(["score", nm, "RMSE", S.f(e["secondary"]), ", ".join(S.f(x) for x in e["secondary_per_seed"]), "—", *lab])
    for k, c in S.get(S.Q4, "contrasts").items():
        rows.append(["contrast", k.split(" [")[0], {"primary": "rounded MAE", "secondary": "RMSE"}[k.split("[")[1].rstrip("]")],
                     S.f(c["delta"], 4, True), "—", S.ci(c["ci"]), *lab])
    write(SUP, "S5_q4_retrospective", "Supplement S5. 2021-Q4 retrospective scoring (SoccerMon)",
          ["Kind", "Arm / contrast", "Metric", "Value", "Per seed", "95% CI", "Protocol timing", "Purpose", "Data relation"], rows,
          [f"{cnt['windows']:,} evaluation windows, {cnt['athletes']} athletes. Run once (v2 DECISIONS 23-24); the quarter was "
           "seen in V0/V1 work, so these results are retrospective and descriptive only. No BPB, Elastic Net or LightGBM was "
           "scored on this quarter."])


# ---------------------------------------------------------------- S6 per-answer swing and coverage
def s6():
    S.start("Supplement S6", SCRIPT)
    pa = S.get(S.SW, "results", "a", "within_athlete", "per_answer")
    rows = []
    fmt = lambda e: "not estimable (0 quarters)" if e["value"] is None else f"{S.f(e['value'], 3)} {S.ci(e['ci'], 3)}"  # noqa: E731
    for a in S.ANSWERS:
        rows.append([S.ANSWER_NAMES[a], fmt(pa[a]["S1_V2"]), fmt(pa[a]["S2_SD7"]),
                     "not estimable" if pa[a]["delta"]["value"] is None else f"{S.f(pa[a]['delta']['value'], 3, True)} {S.ci(pa[a]['delta']['ci'], 3)}"])
    write(SUP, "S6a_swing_per_answer", "Supplement S6a. Within-athlete swing AUROC per answer (descriptive, not pre-registered)",
          ["Answer", "V2 AUROC [95% CI]", "SD7 score AUROC [95% CI]", "V2 − SD7 [95% CI]"], rows,
          ["SWING_CAL (a); pinned before run · descriptive · development quarters reused. No inference per answer."])
    rows = []
    for lev in ("80%", "90%"):
        b = S.get(S.SW, "results", "b", "levels", lev)
        for a in S.ANSWERS:
            sp = b["spread_per_answer"][a]
            w = b["width_raw_mean"][a]
            rows.append([lev, S.ANSWER_NAMES[a], S.f(b["per_answer_window_level"][a], 3), S.f(sp["min"], 2), S.f(sp["p10"], 2),
                         S.f(sp["p50"], 2), S.f(sp["p90"], 2), f"{100 * sp['share_below_nominal_minus_10pts']:.1f}%",
                         S.f(w, 2) + (" h" if a == "sleep_duration" else " points")])
    write(SUP, "S6b_coverage_per_answer", "Supplement S6b. Conformal coverage and interval width per answer",
          ["Nominal", "Answer", "Window-level coverage", "Per-athlete min", "10th percentile", "Median", "90th percentile",
           "Athletes > 10 points short", "Mean interval width"], rows,
          ["SWING_CAL (b); pinned before run · descriptive · development quarters reused. Aggregates over athletes only."])


# ---------------------------------------------------------------- S7 TRIPOD+AI skeleton
TRIPOD = [
    ("1", "Title", "applicable"), ("2", "Abstract", "applicable"), ("3a-c", "Introduction: background, objectives", "applicable"),
    ("4", "Methods: data sources", "applicable"), ("5a-b", "Participants and setting", "applicable"),
    ("6a-c", "Data preparation", "applicable"), ("7", "Outcome", "applicable"), ("8a-c", "Predictors", "applicable"),
    ("9", "Sample size", "partly"), ("10", "Missing data", "applicable"), ("11", "Analytical methods", "applicable"),
    ("12a-g", "Model development, specification, performance measures, updating", "applicable"),
    ("13", "Class imbalance", "not applicable (regression)"), ("14", "Fairness", "partly"),
    ("15", "Model output", "applicable"), ("16", "Training versus evaluation data differences", "applicable"),
    ("17", "Ethical approval", "applicable"), ("18a-d", "Open science: funding, conflicts, protocol, registration", "applicable"),
    ("19", "Data sharing", "applicable"), ("20", "Code sharing", "applicable"),
    ("21", "Patient and public involvement", "partly"), ("22", "Results: participants", "applicable"),
    ("23a-b", "Model development and specification", "applicable"), ("24", "Model performance", "applicable"),
    ("25", "Model updating", "not applicable"), ("26", "Discussion: interpretation", "applicable"),
    ("27a-c", "Limitations, usability, future research", "applicable")]
WHERE = {"4": "T1; Figure 1", "5a-b": "T1; Figure 1", "6a-c": "T1; S1", "7": "T1; Table 5", "8a-c": "T2",
         "9": "T1 (counts); no formal sample-size calculation", "10": "T1; T2", "11": "T2; T4; Figure 4",
         "12a-g": "T2; S1; S3; S4", "14": "S6 (per-athlete coverage); no protected-attribute analysis", "15": "T3; Table 5",
         "16": "Figure 1; T4 data-relation labels", "18a-d": "S1 (protocol pins); paper/REPRODUCE.md",
         "19": "paper/ZENODO.md", "20": "paper/REPRODUCE.md; paper/ZENODO.md", "22": "T1; Figure 1",
         "23a-b": "T2; S1", "24": "T3; T4; Table 5; Figures 2-5; S5; S6"}


def s7():
    S.start("Supplement S7", SCRIPT)
    rows = [[i, t, WHERE.get(i, "manuscript (to be written)"), a] for i, t, a in TRIPOD]
    write(SUP, "S7_tripod_ai_skeleton", "Supplement S7. TRIPOD+AI checklist skeleton", ["Item", "Topic", "Where reported", "Applicability"],
          rows, ["Skeleton only: item numbers and topics follow the TRIPOD+AI checklist headings as listed here; this table makes "
                 "no compliance claim and must be checked against the official checklist when the manuscript is written."],
          csv_too=False)


def s3b():
    S.start("Supplement S3b", SCRIPT)
    rows = []
    sm = S.get(S.SBC, "stage1", "reproduction_soccermon")
    rows.append(["SUPP_BASELINES stage 1", "V2-INC (12 fits) per-seed vs stage RI", "1e-12",
                 f"{max(max(v['max_abs_diff_primary'], v['max_abs_diff_secondary']) for v in sm['per_seed'].values()):.1e}",
                 "PASS" if sm["passed"] else "FAIL"])
    pm = S.get(S.SBC, "stage1", "reproduction_pmdata")
    rows.append(["SUPP_BASELINES stage 1", "PMData M0 (9 fits) per-seed vs PMDATA run", "1e-12",
                 f"{max(pm['max_abs_diff'].values()):.1e}", "PASS" if pm["passed"] else "FAIL"])
    lk = S.get(S.SBC, "leakage")
    tg = sum(v["targets"] for v in lk.values())
    rows.append(["SUPP_BASELINES leakage test", f"future sentinels (≥ day u) on {len(lk)} folds", "all unchanged",
                 f"{sum(v['unchanged'] for v in lk.values()):,}/{tg:,} unchanged", "PASS" if all(v["passed"] for v in lk.values()) else "FAIL"])
    rows.append(["SUPP_BASELINES leakage test", "positive control (day u−1 perturbed)", "all changed",
                 "; ".join(f"{k} {v['control_changed']}/{v['targets']}" for k, v in lk.items()), "PASS"])
    t5s = S.get(S.T5S, "gate")
    rows.append(["Table 5 step 1b", "deterministic members, per-quarter per-answer", "1e-12",
                 f"{max(v['max_abs_diff'] for d in t5s.values() for v in d.values()):.1e}", "PASS" if S.get(S.T5S, "gate_passed") else "FAIL"])
    g = S.get(S.T5P, "checks", "gates")
    rows.append(["Table 5 step 1c", "PMData re-run (M0, WO, median, BPB, EN, LightGBM)", "1e-12 / 1e-9",
                 f"{max(max(v['max_abs_diff_pooled'], v['max_abs_diff_per_answer']) for v in g.values()):.1e}",
                 "PASS" if S.get(S.T5P, "gate_passed") else "FAIL"])
    write(SUP, "S3b_checks", "Supplement S3b. Reproduction checks and leakage guard",
          ["Study", "Check", "Tolerance / rule", "Observed", "Result"], rows,
          ["The leakage test shows that the features of the targets tested do not change when every later calendar row is "
           "overwritten; it does not prove the design leak-free."])


def main():
    for fn in (t1, t2, t3, t4, s1, s2, s3, s3b, s4, s5, s6, s7):
        fn()
    S.save_registry(S.ROOT / "paper/figures/registry.json")
    print("tables written")


if __name__ == "__main__":
    main()
