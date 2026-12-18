"""Table 5 (paper DECISIONS 8): table5.csv, table5.md, DERIVATION.md and REPRODUCTION.md from
paper/table5/soccermon_points.json (step 1b) and paper/table5/pmdata_points.json (step 1c).

Usage:  .venv-v2/bin/python -B -m paper.table5.build_table5
Full-precision inputs; every value is rounded once, here, at presentation. Points differences are descriptive:
no CIs, labels, verdicts or ranking.
"""
import csv
import inspect
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "paper/table5"
SM_REL, PM_REL = "paper/table5/soccermon_points.json", "paper/table5/pmdata_points.json"
ANS = ["readiness", "fatigue", "sleep_duration", "sleep_quality", "stress", "soreness", "mood"]
NAME = {"readiness": "Readiness", "fatigue": "Fatigue", "sleep_duration": "Sleep duration",
        "sleep_quality": "Sleep quality", "stress": "Stress", "soreness": "Soreness", "mood": "Mood"}
UNIT = {"sm": {"readiness": "points (1-10)", "sleep_duration": "hours (grid 1/12 h)"},
        "pm": {"readiness": "points (0-10; 0 = missing under R1)", "sleep_duration": "hours (whole hours)"}}
COLS = [("median", "7-day median"), ("v2", "V2"), ("d_med", "V2 - 7-day median"), ("d_bpb", "V2 - BPB"),
        ("d_en", "V2 - EN"), ("d_wo", "V2 - wellness-only"), ("rel", "Relative change vs 7-day median (%)")]
NA = "not available"


def unit(ds, k):
    return UNIT[ds].get(k, "points (1-5)")


def fmt(x, k, diff=False):
    if x is None:
        return NA
    s = f"{x:+.3f}" if diff else f"{x:.3f}"
    if k == "sleep_duration":
        m = x * 60
        s += f" h ({m:+.1f} min)" if diff else f" h ({m:.1f} min)"
    return s


def line_of(module_file, needle):
    src = (ROOT / module_file).read_text(encoding="utf-8").splitlines()
    hits = [i + 1 for i, ln in enumerate(src) if needle in ln and not any(t in ln for t in ("bl(", "sml(", "pml("))]
    if len(hits) != 1:
        raise RuntimeError(f"{needle!r} found {len(hits)} times in {module_file}")
    return f"{module_file}:{hits[0]}"


def build():
    sm = json.loads((ROOT / SM_REL).read_text(encoding="utf-8"))
    pm = json.loads((ROOT / PM_REL).read_text(encoding="utf-8"))
    if not (sm["gate_passed"] and pm["gate_passed"]):
        raise SystemExit("a step-1 gate did not pass; no table is built")
    S, P = sm["mae_points"], pm["points"]
    sm_mae = {"median": S["med7"]["mean"], "v2": S["V2"]["mean"], "bpb": S["BPB"]["mean"], "en": S["EN"]["mean"],
              "wo": S["WO"]["mean"]}
    sm_std = {"median": S["med7"]["std_mean"], "v2": S["V2"]["std_mean"]}
    sm_rmse = {"median": sm["rmse_points"]["median"]["mean"], "v2": sm["rmse_points"]["D0"]["mean"]}
    pm_mae = {"median": P["median"]["mae_points"], "v2": P["V2"]["mae_points"], "bpb": P["BPB"]["mae_points"],
              "en": P["EN"]["mae_points"], "wo": P["WO"]["mae_points"]}
    pm_rmse = {"median": P["median"]["rmse_points"], "v2": P["V2"]["rmse_points"], "bpb": P["BPB"]["rmse_points"],
               "en": P["EN"]["rmse_points"], "wo": P["WO"]["rmse_points"]}
    pm_std = {"median": P["median"]["std_per_answer"], "v2": P["V2"]["std_per_answer"]}

    def cells(v, std, j):
        g = lambda a: v[a][j] if a in v else None  # noqa: E731
        d = lambda a: (v["v2"][j] - v[a][j]) if a in v else None  # noqa: E731
        rel = 100 * (std["v2"][j] / std["median"][j] - 1) if std else None
        return {"median": g("median"), "v2": g("v2"), "d_med": d("median"), "d_bpb": d("bpb"), "d_en": d("en"),
                "d_wo": d("wo"), "rel": rel}

    rows = []
    for block, data in (("Rounded MAE", {"sm": (sm_mae, sm_std), "pm": (pm_mae, pm_std)}),
                        ("RMSE (unrounded)", {"sm": (sm_rmse, None), "pm": (pm_rmse, None)})):
        for j, k in enumerate(ANS):
            for ds in ("sm", "pm"):
                v, std = data[ds]
                rows.append({"block": block, "answer": k, "dataset": ds, "unit": unit(ds, k), **cells(v, std, j)})
    # composite rows: relative change from the committed standardised composite scores
    comp = {("Rounded MAE", "sm"): (S["V2"]["std_primary_mean"], S["med7"]["std_primary_mean"]),
            ("Rounded MAE", "pm"): (P["V2"]["std_primary"], P["median"]["std_primary"]),
            ("RMSE (unrounded)", "pm"): (P["V2"]["std_secondary"], P["median"]["std_secondary"])}
    ri = json.loads((ROOT / "v2/results/ri/results.json").read_text(encoding="utf-8"))["mean_over_quarters"]
    comp[("RMSE (unrounded)", "sm")] = (ri["D0"]["secondary"], ri["median"]["secondary"])
    for (block, ds), (a, b) in sorted(comp.items(), key=lambda kv: (kv[0][0] != "Rounded MAE", kv[0][1] != "sm")):
        rows.append({"block": block, "answer": "all answers (standardised composite)", "dataset": ds,
                     "unit": "SD units", "median": None, "v2": None, "d_med": None, "d_bpb": None, "d_en": None,
                     "d_wo": None, "rel": 100 * (a / b - 1)})
    return rows, sm, pm


RMSE_NOTE = ("The 7-day median is not the optimal point forecast under squared-error loss, so RMSE improvements "
             "against it are not improvements against an RMSE-optimal baseline.")

def write(rows, sm, pm):
    with open(OUT / "table5.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["block", "answer", "dataset", "unit"] + [c for c, _ in COLS])
        for r in rows:
            w.writerow([r["block"], r["answer"], "SoccerMon" if r["dataset"] == "sm" else "PMData", r["unit"]]
                       + ["" if r[c] is None else repr(float(r[c])) for c, _ in COLS])
    L = ["# Table 5. Forecast errors in questionnaire units", "",
         "Label: pinned after freeze · reproduction; supplementary, descriptive · same folds, seeds and data as the "
         "committed runs (paper DECISIONS 8). SoccerMon: mean over the four development quarters 2020-Q4..2021-Q3 "
         "(V2 = V2-INC). PMData: fold A (Jan-Mar), rule R1, pooled over months (V2 = M0, the V2 recipe refitted). "
         "Seeds 0/1/2 scored separately, then averaged.", "",
         "Points differences are descriptive: no confidence intervals, labels, verdicts or ranking. Negative = V2 "
         "lower error. The relative change is 100 × (V2 / 7-day median − 1) from the standardised scores (model error / reference error − 1; negative = V2 lower error).", ""]
    for block in ("Rounded MAE", "RMSE (unrounded)"):
        L += [f"## {block}" + (" (main block)" if block == "Rounded MAE" else ""), "",
              "| Answer | Dataset | Unit | " + " | ".join(n for _, n in COLS) + " |",
              "|---|---|---|" + "---|" * len(COLS)]
        for r in rows:
            if r["block"] != block:
                continue
            k = r["answer"]
            vals = [fmt(r[c], k, diff=c.startswith("d_")) if c != "rel" else
                    (NA if r[c] is None else f"{r[c]:+.1f}") for c, _ in COLS]
            if k not in ANS:
                vals = ["—"] * 6 + [vals[-1]]
            L.append(f"| {NAME.get(k, k)} | {'SoccerMon' if r['dataset'] == 'sm' else 'PMData'} | {r['unit']} | "
                     + " | ".join(vals) + " |")
        if block == "RMSE (unrounded)":
            L += ["", RMSE_NOTE]
        L.append("")
    L += ["Not available: SoccerMon RMSE in points for BPB, Elastic Net and wellness-only, because per-quarter "
          "per-answer RMSE is committed only for stage-RI arms (V2-INC = D0, 7-day median, V1 final; "
          "`v2/results/ri/results.json quarters.<q>.arms.<arm>.secondary_per_variable`). Per-answer relative change "
          "for RMSE is not given: standardised per-answer RMSE is not committed for the PMData arms.", "",
          "Sleep duration: hours, minutes in brackets. Readiness 0 counts as missing under PMData rule R1.", "",
          "Derivation of every cell: `paper/table5/DERIVATION.md`. Gates: `paper/table5/REPRODUCTION.md`.", ""]
    (OUT / "table5.md").write_text("\n".join(L), encoding="utf-8")

    sml = lambda s: line_of("paper/table5/soccermon.py", s)  # noqa: E731
    pml = lambda s: line_of("paper/table5/pm_tab.py", s)  # noqa: E731
    bl = lambda s: line_of("paper/table5/build_table5.py", s)  # noqa: E731
    sd = sm["sd"]
    D = ["# Table 5 derivation", "",
         "Every cell is computed at full precision and rounded once in `paper/table5/build_table5.py`. Answers are "
         "indexed k = 0..6 in the order " + ", ".join(ANS) + ".", "",
         "## SoccerMon", "",
         f"SD_(k,q) = `FoldScaler.wellness_scale` of quarter q (`common.sm_fold(q)`, history 28, devdata date guard "
         f"on; identical to the stage-RI history-14 folds): {sml('sd = np.asarray(fd.scaler.wellness_scale, float)')}.",
         "", "| q | " + " | ".join(ANS) + " |", "|---|" + "---|" * 7]
    D += [f"| {q} | " + " | ".join(repr(x) for x in sd[q]) + " |" for q in sd]
    D += ["", "| Cell (block, column) | Source file and key | SD | Formula | Script line |", "|---|---|---|---|---|"]
    conv = sml("per_q = {q: (np.asarray(supp[a][\"quarters\"][q][\"per_answer\"]")
    rconv = sml("per_q = {q: (np.asarray(ri[q][\"arms\"][a][\"secondary_per_variable\"]")
    for col, arm in (("7-day median", "med7"), ("V2", "V2"), ("BPB (in V2 - BPB)", "BPB"), ("EN (in V2 - EN)", "EN"),
                     ("wellness-only (in V2 - wellness-only)", "WO")):
        D.append(f"| MAE, {col}, answer k | `paper/results/supp_baselines/results.json` "
                 f"results.soccermon.scores.{arm}.quarters.<q>.per_answer[k] | SD_(k,q) | mean_q(per_answer × SD_(k,q)) "
                 f"| {conv}; {bl('sm_mae = {')} |")
    for col, arm in (("7-day median", "median"), ("V2", "D0")):
        D.append(f"| RMSE, {col}, answer k | `v2/results/ri/results.json` quarters.<q>.arms.{arm}."
                 f"secondary_per_variable[k] | SD_(k,q) | mean_q(secondary_per_variable × SD_(k,q)) | {rconv}; "
                 f"{bl('sm_rmse = {')} |")
    D += [f"| differences, answer k | the two cells above | — | V2 − comparator | {bl('d = lambda a:')} |",
          f"| MAE relative change, answer k | results.soccermon.scores.{{V2,med7}}.per_answer[k] | none | "
          f"100 × (V2/med7 − 1) | {bl('rel = 100 * (std')} |",
          f"| MAE relative change, composite | results.soccermon.scores.{{V2,med7}}.primary_mean | none | "
          f"100 × (V2/med7 − 1) | {bl('comp = {(')} |",
          f"| RMSE relative change, composite | `v2/results/ri/results.json` mean_over_quarters.{{D0,median}}.secondary "
          f"| none | 100 × (D0/median − 1) | {bl('comp[(\"RMSE (unrounded)\", \"sm\")]')} |", "",
          "## PMData (fold A, rule R1; re-run under DECISIONS 8)", "",
          "No SD is used: errors are computed in raw units from re-run forecasts (`paper/table5/pmdata_points.json` "
          "points.<arm>). Forecasts were reproduced within the gates of `REPRODUCTION.md`.", "",
          "| Cell | Source | SD | Formula | Script line |", "|---|---|---|---|---|",
          f"| MAE, any arm, answer k | pmdata_points.json points.<arm>.mae_points[k] | none | mean over participants of "
          f"the per-participant mean of abs(round(p) − y) over all fold-A windows; seeds averaged | "
          f"{pml('ab.append(np.abs(r - y))')}; {pml('mae = np.mean([ab[ids == p].mean(0)')} |",
          f"| RMSE, any arm, answer k | pmdata_points.json points.<arm>.rmse_points[k] | none | mean over participants "
          f"of sqrt(mean (p − y)²); seeds averaged | {pml('rmse = np.mean([np.sqrt(sq[ids == p].mean(0))')} |",
          f"| differences | the cells above | — | V2 − comparator | {bl('d = lambda a:')} |",
          f"| MAE relative change, answer k | points.{{V2,median}}.std_per_answer[k] (pinned standardised scoring) | "
          f"fold SDs (pinned `score.std_errors`) | 100 × (V2/median − 1) | {pml('pa = np.mean([ea[ia == p].mean(0)')}; "
          f"{bl('rel = 100 * (std')} |",
          f"| relative change, composites | points.{{V2,median}}.std_primary / std_secondary | fold SDs | "
          f"100 × (V2/median − 1) | {bl('comp = {(')} |", "",
          "Arms: V2 = M0 (pinned `recipe.fit_v1_final`, history 14); 7-day median = pinned `score.baselines`; BPB = "
          "pinned `tabular.bpb`; EN = pinned `tabular.en_answer`; wellness-only = pinned `ablation.wellness_only`.", ""]
    (OUT / "DERIVATION.md").write_text("\n".join(D), encoding="utf-8")

    R = ["# Table 5 reproduction gates (paper DECISIONS 8)", "",
         "Every gate value, the observed maximum absolute difference and PASS/FAIL. Full-precision values.", "",
         "## SoccerMon (step 1b): deterministic members vs committed per-quarter per-answer scores", "",
         f"Tolerance {sm['tolerance']}. Data: devdata, cutoff {sm['cutoff']}, latest date {sm['max_date']}.", "",
         "| Quarter | Member | max abs diff | PASS/FAIL |", "|---|---|---|---|"]
    for q, d in sm["gate"].items():
        for m, v in d.items():
            R.append(f"| {q} | {m} | {v['max_abs_diff']:.3e} | {'PASS' if v['max_abs_diff'] <= sm['tolerance'] else 'FAIL'} |")
    R += ["", "Additional checks (reported): SD history 14 vs 28 max abs diff "
          + ", ".join(f"{q} {v:.1e}" for q, v in sm["sd_history14_vs_28_max_abs_diff"].items())
          + "; conversion check (per_answer × SD vs raw-unit recomputation) max "
          + f"{max(v['conversion_max_abs_diff'] for d in sm['gate'].values() for v in d.values()):.2e}; "
          + "supplementary V2 vs stage-RI D0 per-answer max "
          + f"{max(sm['v2_supp_vs_ri_d0_per_answer_max_abs_diff'].values()):.1e}; med7 vs stage-RI median per-answer max "
          + f"{max(sm['med7_vs_ri_median_per_answer_max_abs_diff'].values()):.1e}.", "",
          "## PMData (step 1c): re-run of the pinned code", "",
          f"Gate: pinned protocol (PMData commit {pm['checks']['gate']['pmdata_protocol_commit'][:7]}; supplementary "
          f"amendment {pm['checks']['gate']['supp']['amendment']}, commit "
          f"{pm['checks']['gate']['supp']['protocol_commit'][:7]}), {len(pm['checks']['gate']['supp']['code_sha256'])} "
          f"supplementary code files, {pm['checks']['gate']['pmdata_code_files']} PMData code files, "
          f"{len(pm['checks']['gate']['supp']['wheel_sha256'])} wheels and {pm['checks']['gate']['supp']['final_pin_files']} "
          f"FINAL files: all SHA-256s equal PINS.md. Zip SHA-256 {pm['checks']['pmdata_copy']['zip_sha256']}, "
          f"{pm['checks']['pmdata_copy']['zip_bytes']} bytes, {pm['checks']['pmdata_copy']['members_equal']} members "
          f"equal. Pinned unit checks: {pm['checks']['prefit_tab']['summary']}. Participants: {pm['participants']}.", "",
          "| Arm | Reference | Tolerance | max abs diff, per-seed pooled (primary, secondary; one value = max of both) | max abs diff, per-answer pooled | PASS/FAIL |",
          "|---|---|---|---|---|---|"]
    p1 = pm["checks"]["part1"]
    for arm, key in (("V2 = M0", "M0"), ("wellness-only", "WO")):
        d = p1[key]["max_abs_diff"]
        R.append(f"| {arm} (pm_v2) | {'paper/results/pmdata A-R1 M0' if key == 'M0' else 'supp pmdata WO'} pooled per_seed "
                 f"| 1e-12 | {d['primary']:.3e}, {d['secondary']:.3e} | — | {'PASS' if p1[key]['passed'] else 'FAIL'} |")
    for arm, g in pm["checks"]["gates"].items():
        req = g.get("required", True)
        R.append(f"| {arm}{'' if req else ' (reported, not a gate)'} | {g['ref']} | {g['tolerance']:g} | "
                 f"{g['max_abs_diff_pooled']:.3e} | {g['max_abs_diff_per_answer']:.3e} | "
                 f"{'PASS' if g['passed'] else 'FAIL'} |")
    R += ["", f"7-day median forecasts identical to member med7: {pm['identical_median_med7']}.", "",
          "The unpacked PMData copy and every per-window forecast file were deleted after the step (CC BY-NC 4.0); "
          "only these aggregates are committed.", ""]
    (OUT / "REPRODUCTION.md").write_text("\n".join(R), encoding="utf-8")


if __name__ == "__main__":
    r, s, p = build()
    write(r, s, p)
    print("written table5.csv, table5.md, DERIVATION.md, REPRODUCTION.md")
