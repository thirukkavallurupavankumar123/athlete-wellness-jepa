"""STEP 0 number audit (paper/manuscript/CODE_SESSION_PROMPT.md): every number in EVIDENCE_MATRIX.md is re-read by
script from the committed file the matrix cites and compared at the matrix's precision. No computation beyond reading
files, except the few derived quantities the matrix itself states (percent changes, counts, minima), marked "derived".

Usage:  python3 -B paper/figures/number_audit.py            (writes paper/manuscript/NUMBER_AUDIT.md; exit 1 on any FAIL)

Expected tokens below are copied from the matrix and are themselves checked to occur in the matrix row, so a token that
is not in the matrix also fails. Unicode minus signs are normalised to "-" on both sides.
"""
import csv
import io
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MATRIX = ROOT / "paper/manuscript/EVIDENCE_MATRIX.md"
OUT = ROOT / "paper/manuscript/NUMBER_AUDIT.md"
RI = "v2/results/ri/results.json"
LJ = "v2/results/l/results.json"
Q4 = "v2/results/q4_local/run_20261207T043123Z/results.json"
PM = "paper/results/pmdata/results.json"
SW = "paper/results/swing_cal/results.json"
SB = "paper/results/supp_baselines/results.json"
SBC = "paper/results/supp_baselines/checks.json"
V2D = "v2/DECISIONS.md"
V3D = "origin/v3-dev:v3/DECISIONS.md"          # the matrix cites v3-dev; read from git, never checked out
PMR = "paper/results/pmdata/REPORT.md"


def norm(s):
    return s.replace("−", "-").replace("–", "-")


_cache = {}


def text(src):
    if src not in _cache:
        if ":" in src and src.startswith("origin/"):
            _cache[src] = subprocess.run(["git", "show", src], cwd=ROOT, capture_output=True, text=True, check=True).stdout
        else:
            _cache[src] = (ROOT / src).read_text(encoding="utf-8")
    return _cache[src]


def J(src, *keys):
    if src not in _cache:
        _cache[src] = json.loads((ROOT / src).read_text(encoding="utf-8"))
    x = _cache[src]
    for k in keys:
        x = x[k]
    return x


def row_text(src, n):
    """The DECISIONS table row numbered n (one line)."""
    m = re.search(r"^\| " + str(n) + r" \|.*$", text(src), re.M)
    return norm(m.group(0))


def rx(src_text, pattern):
    m = re.search(pattern, src_text)
    if not m:
        raise LookupError(pattern)
    return m.group(1)


def matrix_rows():
    rows = {}
    for ln in MATRIX.read_text(encoding="utf-8").splitlines():
        m = re.match(r"^\| ([A-F]\d) \|", ln)
        if m:
            rows[m.group(1)] = norm(ln)
    return rows


# ---------------------------------------------------------------- formatting at the token's precision
def fmt_like(value, token):
    t = norm(token).strip()
    if isinstance(value, str):
        return value
    pct = t.endswith("%")
    core = t.rstrip("%")
    if re.fullmatch(r"\d+/\d+", core):
        return f"{value[0]}/{value[1]}"
    dec = len(core.split(".")[1]) if "." in core else 0
    s = f"{value:+.{dec}f}" if core.startswith("+") else f"{value:.{dec}f}"
    if not core.startswith(("+", "-")) and s.startswith("-") and float(s) == 0:
        s = s[1:]
    return s + ("%" if pct else "")


CHECKS = []


def chk(claim, item, token, value, source, derived=False):
    CHECKS.append((claim, item, token, value, source, derived))


def ci(claim, item, token, pair, source):
    lo, hi = norm(token).strip("[]").split(", ")
    chk(claim, item + " CI lower", lo, pair[0], source)
    chk(claim, item + " CI upper", hi, pair[1], source)


def frac(a, b):
    return (int(a), int(b))


# ---------------------------------------------------------------- A
ri = lambda *k: J(RI, *k)  # noqa: E731
c = ri("combined", "RI* (RI-D0) - 7-day median [primary]")
chk("A1", "SoccerMon V2 primary", "0.4722", ri("mean_over_quarters", "D0", "primary"), f"{RI} mean_over_quarters.D0.primary")
chk("A1", "SoccerMon 7-day median primary", "0.4930", ri("mean_over_quarters", "median", "primary"), f"{RI} mean_over_quarters.median.primary")
chk("A1", "SoccerMon relative change", "-4.2%",
    100 * (ri("mean_over_quarters", "D0", "primary") / ri("mean_over_quarters", "median", "primary") - 1),
    f"{RI} 100*(D0/median-1)", derived=True)
chk("A1", "SoccerMon Δ", "-0.0208", c["mean_delta"], f"{RI} combined.'RI* (RI-D0) - 7-day median [primary]'.mean_delta")
ci("A1", "SoccerMon Δ", "[-0.0290, -0.0135]", c["combined_ci"], f"{RI} combined[...].combined_ci")
chk("A1", "SoccerMon quarters", "4/4", frac(c["quarters_favouring_first"], 4), f"{RI} combined[...].quarters_favouring_first")
pms = lambda arm, m="primary": J(PM, "results", "A-R1", "scores", arm, "pooled", m, "mean")  # noqa: E731
chk("A1", "PMData M0 primary", "0.5341", pms("M0"), f"{PM} results.A-R1.scores.M0.pooled.primary.mean")
chk("A1", "PMData 7-day median primary", "0.5578", pms("median"), f"{PM} results.A-R1.scores.median.pooled.primary.mean")
chk("A1", "PMData relative change", "-4.3%", 100 * (pms("M0") / pms("median") - 1), f"{PM} 100*(M0/median-1)", derived=True)
c = J(PM, "results", "A-R1", "contrasts", "C2 M0 - median [primary]")
chk("A1", "PMData Δ (C2)", "-0.0237", c["pooled"]["delta"], f"{PM} results.A-R1.contrasts.'C2 M0 - median [primary]'.pooled.delta")
ci("A1", "PMData Δ (C2)", "[-0.0356, -0.0123]", c["pooled"]["ci"], f"{PM} ...C2[primary].pooled.ci")
chk("A1", "PMData sign count", "15/16", frac(c["pooled"]["favour_first"], c["pooled"]["n_untied"]), f"{PM} ...C2.pooled.favour_first/n_untied")
chk("A1", "PMData months", "3/3", frac(sum(v["delta"] < 0 for v in c["per_fold"].values()), len(c["per_fold"])),
    f"{PM} ...C2.per_fold.*.delta < 0", derived=True)

SBR = lambda *k: J(SB, "results", *k)  # noqa: E731


def sb_con(ds, cid, arm, m="primary"):
    return SBR(ds, "contrasts", f"{cid} V2 - {arm} [{m}]")


for ds, tok, citok in (("soccermon", "+0.0042", "[-0.0012, +0.0094]"), ("pmdata", "+0.0158", "[-0.0023, +0.0354]")):
    c = sb_con(ds, "S1", "BPB")
    d, cc = (c["delta"], c["ci"]) if ds == "soccermon" else (c["pooled"]["delta"], c["pooled"]["ci"])
    chk("A2", f"{ds} S1 Δ", tok, d, f"{SB} results.{ds}.contrasts.'S1 V2 - BPB [primary]'")
    ci("A2", f"{ds} S1 Δ", citok, cc, f"{SB} results.{ds}.contrasts.'S1 V2 - BPB [primary]'")
    chk("A2", f"{ds} S1 label", "inconclusive", c["label"], f"{SB} results.{ds}.contrasts.'S1 ...'.label")

sm_sc = lambda arm, k="primary_mean": SBR("soccermon", "scores", arm, k)  # noqa: E731
pm_sc = lambda arm, m="primary": SBR("pmdata", "scores", arm, "pooled", m, "mean")  # noqa: E731
for arm, tok in (("med28", "0.4716"), ("ewm14", "0.4701"), ("ewm7", "0.4703"), ("V2", "0.4722")):
    chk("A3", f"SoccerMon {arm} primary", tok, sm_sc(arm), f"{SB} results.soccermon.scores.{arm}.primary_mean")
chk("A3", "PMData ewm14 primary", "0.5095", pm_sc("ewm14"), f"{SB} results.pmdata.scores.ewm14.pooled.primary.mean")
chk("A3", "PMData M0 primary (supp run)", "0.5341", pm_sc("V2"), f"{SB} results.pmdata.scores.V2.pooled.primary.mean")
sel = J(SB, "selections", "BPB")
chk("A3", "BPB chose med7 (cells)", "2 of 49",
    f"{sum(v.count('med7') for v in sel.values())} of {sum(len(v) for v in sel.values())}",
    f"{SB} selections.BPB (count)", derived=True)

for arm, tok in (("ewm14", "0.7142"), ("V2", "0.7204"), ("EN", "0.7174")):
    chk("A4", f"SoccerMon {arm} RMSE", tok, sm_sc(arm, "secondary_mean"), f"{SB} results.soccermon.scores.{arm}.secondary_mean")
for arm, tok in (("ewm14", "0.7519"), ("V2", "0.7723"), ("EN", "0.7668")):
    chk("A4", f"PMData {arm} RMSE", tok, pm_sc(arm, "secondary"), f"{SB} results.pmdata.scores.{arm}.pooled.secondary.mean")
arms_all = list(SBR("soccermon", "scores"))
chk("A4", "SoccerMon ewm14 is the lowest RMSE of all arms", "EWM-14",
    "EWM-14" if min(arms_all, key=lambda a: sm_sc(a, "secondary_mean")) == "ewm14" else "not ewm14",
    f"{SB} results.soccermon.scores.*.secondary_mean (argmin)", derived=True)
chk("A4", "PMData ewm14 is the lowest RMSE of all arms", "EWM-14",
    "EWM-14" if min(arms_all, key=lambda a: pm_sc(a, "secondary")) == "ewm14" else "not ewm14",
    f"{SB} results.pmdata.scores.*.pooled.secondary.mean (argmin)", derived=True)

# ---------------------------------------------------------------- B
c = sb_con("soccermon", "S2", "EN")
chk("B1", "SoccerMon S2 Δ", "+0.0125", c["delta"], f"{SB} results.soccermon.contrasts.'S2 V2 - EN [primary]'.delta")
ci("B1", "SoccerMon S2 Δ", "[+0.0058, +0.0185]", c["ci"], f"{SB} ...S2[primary].ci")
chk("B1", "quarters favouring V2", "0/4", frac(c["quarters_favouring_V2"], 4), f"{SB} ...S2[primary].quarters_favouring_V2")
chk("B1", "label", "robust", "robust" if c["label"].startswith("robust") else c["label"], f"{SB} ...S2[primary].label")
c = sb_con("soccermon", "S2", "EN", "secondary")
chk("B2", "SoccerMon S2 RMSE Δ", "+0.0030", c["delta"], f"{SB} ...soccermon S2[secondary].delta")
ci("B2", "SoccerMon S2 RMSE Δ", "[-0.0054, +0.0115]", c["ci"], f"{SB} ...soccermon S2[secondary].ci")
for m, tok, citok in (("primary", "+0.0151", "[-0.0002, +0.0318]"), ("secondary", "+0.0056", "[-0.0087, +0.0198]")):
    c = sb_con("pmdata", "S2", "EN", m)["pooled"]
    chk("B2", f"PMData S2 {m} Δ", tok, c["delta"], f"{SB} results.pmdata.contrasts.'S2 V2 - EN [{m}]'.pooled.delta")
    ci("B2", f"PMData S2 {m} Δ", citok, c["ci"], f"{SB} ...pmdata S2[{m}].pooled.ci")
for ds, tok, citok in (("soccermon", "+0.0067", "[-0.0035, +0.0151]"), ("pmdata", "+0.0020", "[-0.0230, +0.0270]")):
    c = sb_con(ds, "S3", "LGBM")
    d, cc = (c["delta"], c["ci"]) if ds == "soccermon" else (c["pooled"]["delta"], c["pooled"]["ci"])
    chk("B3", f"{ds} S3 Δ", tok, d, f"{SB} results.{ds}.contrasts.'S3 V2 - LGBM [primary]'")
    ci("B3", f"{ds} S3 Δ", citok, cc, f"{SB} results.{ds}.contrasts.'S3 ...'")
lg = J(SB, "selections", "LGBM")
fits = [x["best_iter"] for k, v in lg.items() if k.startswith("PMData") for s in v for x in s]
chk("B3", "PMData LightGBM fits with <= 2 rounds", "33 of 63", f"{sum(i <= 2 for i in fits)} of {len(fits)}",
    f"{SB} selections.LGBM.'PMData *'.best_iter (count)", derived=True)
c = J(LJ, "combined", "JEPA value: L2 - L0 [primary]")
chk("B4", "L2 - L0 primary Δ", "-0.0012", c["mean_delta"], f"{LJ} combined.'JEPA value: L2 - L0 [primary]'.mean_delta")
ci("B4", "L2 - L0 primary Δ", "[-0.0036, +0.0011]", c["combined_ci"], f"{LJ} combined[...].combined_ci")
chk("B4", "quarters favouring supervised", "3/4", frac(c["quarters_favouring_first"], 4), f"{LJ} combined[...].quarters_favouring_first")
c = J(LJ, "combined", "JEPA value: L2 - L0 [secondary]")
chk("B4", "L2 - L0 RMSE Δ", "-0.0002", c["mean_delta"], f"{LJ} combined.'JEPA value: L2 - L0 [secondary]'.mean_delta")
ci("B4", "L2 - L0 RMSE Δ", "[-0.0017, +0.0014]", c["combined_ci"], f"{LJ} combined[...secondary].combined_ci")
r9 = row_text(V3D, 9)
chk("B5", "V3 - V2 primary Δ", "+0.0107", rx(r9, r"primary (\+0\.\d{4}), combined CI"), f"{V3D} row 9 (text)")
chk("B5", "V3 - V2 primary CI", "[+0.0046, +0.0171]", rx(r9, r"combined CI (\[\+0\.0046, \+0\.0171\])"), f"{V3D} row 9 (text)")
chk("B5", "V3 better in quarters", "1/4", rx(r9, r"V3 better in (\d/4) quarters"), f"{V3D} row 9 (text)")
chk("B5", "V3 - V2 RMSE Δ and CI", "+0.0216 [+0.0154, +0.0283], 0/4",
    rx(r9, r"secondary (\+0\.0216 \[\+0\.0154, \+0\.0283\], 0/4)"), f"{V3D} row 9 (text)")
c = ri("combined", "RI* (RI-D0) - V1 final [primary]")
chk("B6", "V2 - V1 final Δ", "-0.0048", c["mean_delta"], f"{RI} combined.'RI* (RI-D0) - V1 final [primary]'.mean_delta")
ci("B6", "V2 - V1 final Δ", "[-0.0067, -0.0028]", c["combined_ci"], f"{RI} combined[...].combined_ci")
chk("B6", "quarters", "4/4", frac(c["quarters_favouring_first"], 4), f"{RI} combined[...].quarters_favouring_first")

# ---------------------------------------------------------------- C
for m, tok, citok in (("primary", "-0.0075", "[-0.0104, -0.0047]"), ("secondary", "-0.0087", "[-0.0117, -0.0061]")):
    c = sb_con("soccermon", "S4", "WO", m)
    chk("C1", f"SoccerMon S4 {m} Δ", tok, c["delta"], f"{SB} results.soccermon.contrasts.'S4 V2 - WO [{m}]'.delta")
    ci("C1", f"SoccerMon S4 {m} Δ", citok, c["ci"], f"{SB} ...S4[{m}].ci")
chk("C1", "quarters favouring V2", "4/4", frac(sb_con("soccermon", "S4", "WO")["quarters_favouring_V2"], 4),
    f"{SB} ...soccermon S4[primary].quarters_favouring_V2")
c = sb_con("pmdata", "S4", "WO")["pooled"]
chk("C2", "PMData S4 Δ", "+0.0026", c["delta"], f"{SB} results.pmdata.contrasts.'S4 V2 - WO [primary]'.pooled.delta")
ci("C2", "PMData S4 Δ", "[-0.0040, +0.0088]", c["ci"], f"{SB} ...pmdata S4.pooled.ci")
chk("C2", "sign count V2/comparator", "5/11", frac(c["favour_first"], c["favour_second"]), f"{SB} ...pmdata S4.pooled.favour_first/second")
c = J(PM, "results", "A-R1", "contrasts", "C1 M1 - M0 [primary]")
chk("C3", "M1 - M0 Δ", "-0.0016", c["pooled"]["delta"], f"{PM} results.A-R1.contrasts.'C1 M1 - M0 [primary]'.pooled.delta")
ci("C3", "M1 - M0 Δ", "[-0.0053, +0.0017]", c["pooled"]["ci"], f"{PM} ...C1.pooled.ci")
chk("C3", "sign count", "9/7", frac(c["pooled"]["favour_first"], c["pooled"]["favour_second"]), f"{PM} ...C1.pooled.favour_first/second")
chk("C3", "months favouring M1", "1/3", frac(sum(v["delta"] < 0 for v in c["per_fold"].values()), 3), f"{PM} ...C1.per_fold", derived=True)
chk("C3", "largest gain not excluded, as % of M0 error", "1%", -100 * c["pooled"]["ci"][0] / pms("M0"),
    f"{PM} -100*C1.ci_lower/M0", derived=True)
c = J(PM, "results", "A-R0", "contrasts", "C1 M1 - M0 [primary]")
chk("C4", "A-R0 M1 - M0 Δ", "+0.0043", c["pooled"]["delta"], f"{PM} results.A-R0.contrasts.'C1 M1 - M0 [primary]'.pooled.delta")
ci("C4", "A-R0 M1 - M0 Δ", "[+0.0014, +0.0072]", c["pooled"]["ci"], f"{PM} ...A-R0 C1.pooled.ci")
chk("C4", "sign count", "5/11", frac(c["pooled"]["favour_first"], c["pooled"]["favour_second"]), f"{PM} ...A-R0 C1.pooled")
chk("C4", "not robust", "not robust", "not robust" if "not robust" in c["label"] else c["label"], f"{PM} ...A-R0 C1.label")

# ---------------------------------------------------------------- D
for cid in ("C2 M0 - median [primary]", "C3 M1 - median [primary]"):
    lab = J(PM, "results", "A-R1", "contrasts", cid, "label")
    chk("D1", f"{cid.split()[0]} robust", "robustly", "robustly" if lab == "robust: first better" else lab,
        f"{PM} results.A-R1.contrasts.'{cid}'.label")
r22 = row_text(V2D, 22)
chk("D2", "cross-team V2 - median", "-0.0006 [-0.0101, +0.0085], 3/8",
    rx(r22, r"X2 V2-INC − 7-day median:\*\* pooled Δ (-0\.0006 \[-0\.0101, \+0\.0085\], 3/8)".replace("−", "-")), f"{V2D} row 22 (text)")
c = J(PM, "results", "B-R1", "contrasts", "C2 M0 - median [primary]")
chk("D2", "PMData design B M0 - median", "-0.0048", c["pooled"]["delta"], f"{PM} results.B-R1.contrasts.'C2 M0 - median [primary]'.pooled.delta")
ci("D2", "PMData design B M0 - median", "[-0.0245, +0.0159]", c["pooled"]["ci"], f"{PM} ...B-R1 C2.pooled.ci")
c = J(Q4, "contrasts", "V2-INC - 7-day median [primary]")
chk("D3", "2021-Q4 V2 - median", "-0.0544", c["delta"], f"{Q4} contrasts.'V2-INC - 7-day median [primary]'.delta")
ci("D3", "2021-Q4 V2 - median", "[-0.0800, -0.0318]", c["ci"], f"{Q4} contrasts[...].ci")
c = J(PM, "results", "A-R1", "contrasts", "D2 M0 - persistence [primary]")
chk("D4", "M0 - persistence", "-0.0964", c["pooled"]["delta"], f"{PM} results.A-R1.contrasts.'D2 M0 - persistence [primary]'.pooled.delta")
ci("D4", "M0 - persistence", "[-0.1314, -0.0620]", c["pooled"]["ci"], f"{PM} ...D2.pooled.ci")

# ---------------------------------------------------------------- E
w = J(SW, "results", "a", "within_athlete")
chk("E1", "S1 V2 AUROC", "0.568", w["S1_V2"]["pooled"], f"{SW} results.a.within_athlete.S1_V2.pooled")
ci("E1", "S1 V2 AUROC", "[0.554, 0.580]", w["S1_V2"]["ci"], f"{SW} ...S1_V2.ci")
chk("E1", "S2 SD7 AUROC", "0.569", w["S2_SD7"]["pooled"], f"{SW} results.a.within_athlete.S2_SD7.pooled")
ci("E1", "S2 SD7 AUROC", "[0.557, 0.581]", w["S2_SD7"]["ci"], f"{SW} ...S2_SD7.ci")
chk("E1", "A1 Δ", "-0.0011", w["A1_delta"]["pooled"], f"{SW} ...A1_delta.pooled")
ci("E1", "A1 Δ", "[-0.0147, +0.0126]", w["A1_delta"]["ci"], f"{SW} ...A1_delta.ci")
chk("E1", "quarters with Δ > 0", "2/4", frac(sum(v > 0 for v in w["A1_delta"]["quarters"].values()), 4), f"{SW} ...A1_delta.quarters", derived=True)
pa = w["per_answer"]
chk("E2", "readiness Δ", "+0.084", pa["readiness"]["delta"]["value"], f"{SW} ...per_answer.readiness.delta.value")
ci("E2", "readiness Δ", "[0.049, 0.116]", pa["readiness"]["delta"]["ci"], f"{SW} ...per_answer.readiness.delta.ci")
chk("E2", "stress Δ", "-0.071", pa["stress"]["delta"]["value"], f"{SW} ...per_answer.stress.delta.value")
chk("E2", "mood Δ", "-0.078", pa["mood"]["delta"]["value"], f"{SW} ...per_answer.mood.delta.value")
lv = J(SW, "results", "b", "levels")
for k, tok, citok in (("80%", "0.808", "[0.778, 0.836]"), ("90%", "0.908", "[0.889, 0.924]")):
    chk("E3", f"{k} coverage", tok, lv[k]["window_level"], f"{SW} results.b.levels.'{k}'.window_level")
    ci("E3", f"{k} coverage", citok, lv[k]["window_level_ci"], f"{SW} results.b.levels.'{k}'.window_level_ci")
sp = lv["80%"]["spread_all_answers"]
for key, tok in (("min", "0.53"), ("p10", "0.66"), ("p50", "0.80"), ("p90", "0.92")):
    chk("E4", f"80% across-athlete {key}", tok, sp[key], f"{SW} results.b.levels.'80%'.spread_all_answers.{key}")
chk("E4", "share > 10 points short", "20.0%", 100 * sp["share_below_nominal_minus_10pts"], f"{SW} ...share_below_nominal_minus_10pts")
for k, lo, hi in (("80%", "0.97", "2.10"), ("90%", "1.66", "2.98")):
    wd = lv[k]["width_raw_mean"]
    chk("E5", f"{k} narrowest width (mood)", lo, wd["mood"], f"{SW} results.b.levels.'{k}'.width_raw_mean.mood")
    chk("E5", f"{k} widest width (readiness)", hi, wd["readiness"], f"{SW} results.b.levels.'{k}'.width_raw_mean.readiness")
    chk("E5", f"{k} mood is min and readiness is max", lo,
        lo if (min(wd, key=wd.get), max(wd, key=wd.get)) == ("mood", "readiness") else "order differs",
        f"{SW} width_raw_mean argmin/argmax", derived=True)

# ---------------------------------------------------------------- F
s1 = J(SBC, "stage1")
mx = max(max(v["max_abs_diff_primary"], v["max_abs_diff_secondary"]) for v in s1["reproduction_soccermon"]["per_seed"].values())
chk("F1", "V2-INC reproduction max |diff|", "0.0", mx, f"{SBC} stage1.reproduction_soccermon.per_seed.*.max_abs_diff_*")
chk("F1", "PMData M0 reproduction max |diff|", "1.1e-16", f"{max(s1['reproduction_pmdata']['max_abs_diff'].values()):.1e}",
    f"{SBC} stage1.reproduction_pmdata.max_abs_diff")
lk = J(SBC, "leakage")
chk("F2", "targets unchanged", "1,400/1,400", f"{sum(v['unchanged'] for v in lk.values()):,}/{sum(v['targets'] for v in lk.values()):,}",
    f"{SBC} leakage.*.unchanged/targets", derived=True)
chk("F2", "positive control per fold", "200/200",
    "200/200" if all(v["control_changed"] == v["targets"] == 200 for v in lk.values()) else "differs",
    f"{SBC} leakage.*.control_changed", derived=True)
chk("F3", "V2 configurations", "14 of a 15", rx(row_text(V2D, 21), r"running count \*\*(14/15)\*\*").replace("/", " of a "),
    f"{V2D} row 21 (text)")
chk("F3", "PMData fits", "60 fits", rx(text(PMR), r"(\d+) encoder fits") + " fits", f"{PMR} (text)")
chk("F3", "PMData learned + baselines", "2 learned + 3 baselines",
    rx(text(PMR), r"\*\*(\d) learned \(M0, M1\)") + " learned + " + rx(text(PMR), r"\+ (\d) deterministic baselines") + " baselines",
    f"{PMR} (text)")
fc = J(SBC, "fit_counts")
chk("F3", "supplementary V2 fits", "78 V2 fits", f"{s1['forecasts_verified']} V2 fits",
    f"{SBC} stage1.forecasts_verified")
chk("F3", "LightGBM trainings", "1,995", fc["lgb_trainings"], f"{SBC} fit_counts.lgb_trainings")
chk("F3", "Elastic Net fits", "784", fc["en_fits"], f"{SBC} fit_counts.en_fits")
ncon = sum(1 for ds in ("soccermon", "pmdata") for k in SBR(ds, "contrasts") if k.endswith("[primary]"))
chk("F3", "supplementary contrasts", "8 contrasts", f"{ncon} contrasts", f"{SB} results.*.contrasts (primary keys)", derived=True)


# ---------------------------------------------------------------- G, H: correction prompt step 4 (asset checks)
# Sections G and H of the matrix have no lettered rows; these checks compare the asset value with its source, a
# committed value with the same definition, and (where the matrix states it) the matrix text.
EXTRA = []
MTXT = norm(MATRIX.read_text(encoding="utf-8"))


def xchk(sec, item, shown, source_value, source, committed=None, csource=""):
    ok = shown == source_value and (committed is None or committed == source_value)
    EXTRA.append((sec, item, shown, source_value, committed, source, csource, ok))


T5C = "paper/table5/table5.csv"
T5M = "paper/table5/table5.md"
t5 = list(csv.DictReader(io.StringIO(text(T5C))))
comp = {(r["block"], r["dataset"]): float(r["rel"]) for r in t5 if r["answer"].startswith("all answers")}
pmj = lambda arm, m: J(PM, "results", "A-R1", "scores", arm, "pooled", m, "mean")  # noqa: E731
for ds, tok, ref, rsrc in (
        ("SoccerMon", "-4.2%", 100 * (ri("mean_over_quarters", "D0", "primary") / ri("mean_over_quarters", "median", "primary") - 1),
         f"{RI} 100*(D0/median-1) primary"),
        ("PMData", "-4.3%", 100 * (pmj("M0", "primary") / pmj("median", "primary") - 1), f"{PM} 100*(M0/median-1) primary")):
    v = comp[("Rounded MAE", ds)]
    md_cell = re.search(r"^\| all answers \(standardised composite\) \| " + ds + r" \| SD units \|.*\| ([^|]+) \|$",
                        text(T5M).split("## RMSE")[0], re.M).group(1).strip()
    xchk("G", f"Table 5 composite relative change, {ds} (csv -> md)", md_cell + "%", f"{v:.1f}%", f"{T5C} rel")
    xchk("G", f"Table 5 composite relative change, {ds} (csv vs committed scores)", f"{v:.1f}%", f"{ref:.1f}%", rsrc)
    xchk("G", f"Table 5 composite relative change, {ds} (matrix G text)",
         tok if f"{ds} {tok}" in MTXT.replace("(", "").replace(",", "") else "not in matrix G", f"{v:.1f}%", "EVIDENCE_MATRIX §G")
for ds in ("SoccerMon", "PMData"):
    v = comp[("Rounded MAE", ds)]
    xchk("G", f"Table 5 sign: V2 composite below median, {ds}", "negative" if v < 0 else "non-negative", "negative",
         f"{T5C} rel = 100*(V2/median-1)")
note = ("The 7-day median is not the optimal point forecast under squared-error loss, so RMSE improvements against it "
        "are not improvements against an RMSE-optimal baseline.")
rm = text(T5M).split("## RMSE")[1]
xchk("G", "Table 5 RMSE-block note present under the RMSE block", "present" if note in rm.split("Not available:")[0] else "absent",
     "present", T5M)

MDC = "paper/audit/missing_data.csv"
T1M = "paper/tables/T1_datasets.md"
mdr = list(csv.DictReader(io.StringIO(text(MDC))))


def mrow(ds, scope, rule, ans):
    r = [x for x in mdr if x["dataset"] == ds and x["scope"].startswith(scope) and x["validity_rule"] == rule
         and x["answer"] == ans]
    assert len(r) == 1
    return {k: (int(v) if v.isdigit() else v) for k, v in r[0].items()}


t1 = {ln.split(" | ")[0].lstrip("| "): ln for ln in text(T1M).splitlines() if ln.startswith("| ")}
cell = lambda item, col: t1[item].strip("|").split(" | ")[col].strip()  # noqa: E731
sm0, pm0, pr0 = (mrow("SoccerMon", "development calendar", "SoccerMon adapter", "readiness"),
                 mrow("PMData", "study calendar", "R1", "readiness"), mrow("PMData", "study calendar", "R0", "readiness"))
PA = "paper/audit/PMDATA_AUDIT.md"
pa_txt = text(PA)
paint = lambda pat: int(rx(pa_txt, pat).replace(",", ""))  # noqa: E731
st1 = text("v2/results/STEP1.md")
ev = {q: int(rx(st1, r"\| " + q + r" \| [0-9,]+ \| [0-9,]+ \| [0-9,]+ \| ([0-9,]+) \|").replace(",", ""))
      for q in ("2020-Q4", "2021-Q1", "2021-Q2", "2021-Q3")}
lead = lambda c: int(re.match(r"([0-9,]+)", c).group(1).replace(",", ""))  # noqa: E731
xchk("H", "T1 SoccerMon calendar rows", lead(cell("Calendar rows (person-days)ᵃ", 1)), sm0["calendar_rows"], MDC)
xchk("H", "T1 SoccerMon report days", lead(cell("Wellness report daysᵇ", 1)), sm0["report_days"], MDC)
xchk("H", "T1 SoccerMon complete days", lead(cell("Complete days (all seven answers valid)", 1)), sm0["complete_days"], MDC)
xchk("H", "T1 SoccerMon eligible targets", lead(cell("Eligible targets / evaluation windows", 1)), sm0["eligible_targets"], MDC)
xchk("H", "T1 SoccerMon evaluation windows (sum)",
     int(rx(cell("Eligible targets / evaluation windows", 1), r"sum ([0-9,]+)").replace(",", "")),
     sm0["evaluation_windows"], MDC, sum(ev.values()), "v2/results/STEP1.md split table (sum of Eval)")
xchk("H", "T1 PMData calendar rows", lead(cell("Calendar rows (person-days)ᵃ", 2)), pm0["calendar_rows"], MDC,
     paint(r"([0-9,]+) participant-days in all"), f"{PA} §2")
xchk("H", "T1 PMData report days", lead(cell("Wellness report daysᵇ", 2)), pm0["report_days"], MDC,
     paint(r"\*\*Wellness:\*\* ([0-9,]+) report days"), f"{PA} §2")
xchk("H", "T1 PMData complete days (R1)", lead(cell("Complete days (all seven answers valid)", 2)), pm0["complete_days"], MDC,
     paint(r"of which ([0-9,]+) are complete under SoccerMon ranges"), f"{PA} §2")
xchk("H", "T1 PMData complete days (R0)",
     int(rx(cell("Complete days (all seven answers valid)", 2), r"([0-9,]+) under R0").replace(",", "")),
     pr0["complete_days"], MDC, paint(r"complete under SoccerMon ranges and ([0-9,]+) if"), f"{PA} §2")
xchk("H", "T1 PMData eligible targets", lead(cell("Eligible targets / evaluation windows", 2)), pm0["eligible_targets"], MDC,
     paint(r"\*\*([0-9,]+) eligible targets\*\* from 16 participants"), f"{PA} §4")
xchk("H", "T1 PMData fold A evaluation windows",
     int(rx(cell("Eligible targets / evaluation windows", 2), r"fold A evaluation ([0-9,]+)").replace(",", "")),
     pm0["evaluation_windows"], MDC, J(PM, "results", "A-R1", "eval_targets"), f"{PM} results.A-R1.eval_targets")
xchk("H", "T1 PMData readiness invalid (R1) = reports of 0", mrow("PMData", "study calendar", "R1", "readiness")["n_invalid"],
     pm0["n_invalid"], MDC, paint(r"\*\*([0-9]+) reports of 0\*\*"), f"{PA} §3")
NAMES = {"readiness": "Readiness", "fatigue": "Fatigue", "sleep_duration": "Sleep duration", "sleep_quality": "Sleep quality",
         "stress": "Stress", "soreness": "Soreness", "mood": "Mood"}
for a, nm in NAMES.items():
    for col, (ds, sc, rule) in ((1, ("SoccerMon", "development calendar", "SoccerMon adapter")),
                                (2, ("PMData", "study calendar", "R1"))):
        r = mrow(ds, sc, rule, a)
        shown = [int(x.replace(",", "")) for x in
                 re.match(r"([0-9,]+) / ([0-9,]+) / ([0-9,]+) / ([0-9,]+)", cell(f"{nm}: valid / invalid / item missing / no reportᶜ", col)).groups()]
        want = [r["n_valid"], r["n_invalid"], r["n_item_missing"], r["n_no_report"]]
        xchk("H", f"T1 {ds} {a}: valid/invalid/item missing/no report", "/".join(map(str, shown)), "/".join(map(str, want)), MDC)
        xchk("H", f"T1 {ds} {a}: classes partition the calendar rows", sum(want), r["calendar_rows"], MDC,
             r["calendar_rows"] if r["n_no_report"] == r["calendar_rows"] - r["report_days"] else -1, "no report = rows - report days")


# ---------------------------------------------------------------- run
def main():
    rows = matrix_rows()
    claims = sorted(rows, key=lambda k: (k[0], int(k[1:])))
    out, fails = [], 0
    covered = set()
    for claim, item, token, value, source, derived in CHECKS:
        tok = norm(token)
        in_matrix = claim in rows and tok in rows[claim]
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            got = f"{int(value):,}" if isinstance(value, int) else fmt_like(float(value), tok)
        elif isinstance(value, tuple):
            got = f"{value[0]}/{value[1]}"
        else:
            got = norm(str(value))
        ok = in_matrix and got == tok
        fails += not ok
        covered.add(claim)
        full = value if not isinstance(value, float) else repr(value)
        out.append((claim, item, tok, got, full, source, derived, in_matrix, ok))
    missing = [c for c in claims if c not in covered]
    fails += len(missing)
    L = ["# NUMBER AUDIT (STEP 0)", "",
         f"Script `paper/figures/number_audit.py`. Matrix `paper/manuscript/EVIDENCE_MATRIX.md`: {len(claims)} lettered claim rows "
         f"({', '.join(claims)}). Sections G (Table 5) and H (missing data) have no lettered rows; their numbers are checked "
         "in the additional section at the end.", "",
         "Each matrix number is read from the cited committed file (JSON key, or the cited text where the source is a "
         "DECISIONS row or report text) and formatted at the matrix's precision. \"derived\" = a percentage, count or "
         "argmin/argmax that the matrix states, computed from file values. A check passes only if the token occurs in "
         "the matrix row **and** equals the source value at that precision.", "",
         f"**Summary: {len(out)} checks, {len(out) - sum(not r[-1] for r in out)} PASS, {sum(not r[-1] for r in out)} FAIL; "
         f"claims without a check: {len(missing)}{' (' + ', '.join(missing) + ')' if missing else ''}.**", "",
         "| Claim | Item | Matrix | Source at matrix precision | Source (full) | File and key | Derived | Result |",
         "|---|---|---|---|---|---|---|---|"]
    for claim, item, tok, got, full, source, derived, inm, ok in out:
        res = "PASS" if ok else ("FAIL (token not in matrix row)" if not inm else "FAIL")
        L.append(f"| {claim} | {item} | `{tok}` | `{got}` | `{full}` | {source} | {'yes' if derived else ''} | **{res}** |")
    xf = sum(not e[-1] for e in EXTRA)
    fails += xf
    L += ["", "## Additional checks (correction prompt step 4: Table 5 composites and the missing-data counts in T1)", "",
          f"**{len(EXTRA)} checks, {len(EXTRA) - xf} PASS, {xf} FAIL.** The shown value must equal the source value, and "
          "the committed value where one with the same definition exists.", "",
          "| Section | Item | Shown in asset | Source | Committed (same definition) | Source file | Committed source | Result |",
          "|---|---|---|---|---|---|---|---|"]
    for sec, item, shown, sv, cv, src, csrc, ok in EXTRA:
        L.append(f"| {sec} | {item} | `{shown}` | `{sv}` | `{'' if cv is None else cv}` | {src} | {csrc} | **{'PASS' if ok else 'FAIL'}** |")
    OUT.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"{len(out)} checks, {fails - xf - len(missing)} FAIL; claims {len(claims)}; missing {missing}; "
          f"additional {len(EXTRA)} checks, {xf} FAIL")
    for e in EXTRA:
        if not e[-1]:
            print("FAIL", e)
    for r in out:
        if not r[-1]:
            print("FAIL", r[:6])
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
