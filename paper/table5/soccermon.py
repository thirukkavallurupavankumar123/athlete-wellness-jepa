"""Table 5, step 1b (SoccerMon, no training; paper DECISIONS 8).

Usage:  .venv-v2/bin/python -B -m paper.table5.soccermon

1. SD_{k,q} = FoldScaler.wellness_scale of each quarter's fold, loaded through devdata (date guard on) exactly as the
   supplementary study did (common.sm_fold, history 28). The stage-RI folds (history 14) must give identical SDs.
2. Gate: the seven deterministic members are recomputed with paper/supp_baselines/features.py and scored with the
   committed rounding (FR.round_to_answers on FR.answer_grids) and metric (metric.per_variable). Their per-quarter
   per-answer scores must equal results.soccermon.scores.<member>.quarters.<q>.per_answer within 1e-12. Else STOP.
3. Points: MAE_points = committed per_answer x SD_{k,q}; RMSE_points = committed RI secondary_per_variable x SD_{k,q}
   (D0, median, v1_final only). Both averaged over the four quarters. Full precision; no rounding here.
Writes paper/table5/soccermon_points.json (aggregates only).
"""
import json
import sys

import numpy as np

from paper.supp_baselines import common as C
from paper.supp_baselines import features as FT

from confirmation import metric  # noqa: E402
from v2 import data as D  # noqa: E402
from v2.stage_ri import frame as FR  # noqa: E402

ROOT = C.ROOT
SUPP_REL = "paper/results/supp_baselines/results.json"
OUT_REL = "paper/table5/soccermon_points.json"
TOL = 1e-12
ARMS = ("V2", "WO", "BPB", "EN", "LGBM") + FT.MEMBERS
RI_ARMS = ("D0", "median", "v1_final")


def main():
    supp = json.loads((ROOT / SUPP_REL).read_text(encoding="utf-8"))["results"]["soccermon"]["scores"]
    ri = json.loads((ROOT / C.RI_REL).read_text(encoding="utf-8"))["quarters"]
    gate, sds, sd_check = {}, {}, {}
    for q in C.QUARTERS:
        fd = C.sm_fold(q)
        sd = np.asarray(fd.scaler.wellness_scale, float)
        sd14 = np.asarray(D.load_fold(C.sm_day(), D.fold(q), history=14).scaler.wellness_scale, float)
        sd_check[q] = float(np.max(np.abs(sd - sd14)))
        sds[q] = sd.tolist()
        y, ids = fd.eval.y_raw, fd.eval.athlete_id.astype(str)
        g = FR.answer_grids(fd.train.y_raw)
        mem = FT.members(fd.eval, fd.scaler)
        gate[q] = {}
        for m in FT.MEMBERS:
            r = FR.round_to_answers(mem[m], g)
            got = metric.per_variable(y, r, ids, sd)
            ref = np.asarray(supp[m]["quarters"][q]["per_answer"], float)
            pts = metric.per_variable(y, r, ids, np.ones(7))           # direct raw-unit check of the conversion
            gate[q][m] = {"max_abs_diff": float(np.max(np.abs(got - ref))),
                          "conversion_max_abs_diff": float(np.max(np.abs(ref * sd - pts)))}
    worst = max(v["max_abs_diff"] for d in gate.values() for v in d.values())
    sd_ok = max(sd_check.values()) == 0.0
    passed = bool(worst <= TOL and sd_ok)
    print(f"member gate: max |diff| {worst:.3e} (tol {TOL}); SD history-14 vs 28 max diff {max(sd_check.values())}",
          flush=True)
    out = {"step": "1b", "decision": "paper DECISIONS 8", "tolerance": TOL, "gate_passed": passed,
           "gate": gate, "sd_history14_vs_28_max_abs_diff": sd_check, "sd": sds, "answers": list(C.TARGETS),
           "max_date": C.max_date_guard(), "cutoff": str(C.devdata.CUTOFF)}
    if not passed:
        (ROOT / OUT_REL).write_text(json.dumps(out, indent=1), encoding="utf-8")
        print("STOP: member gate failed", flush=True)
        sys.exit(1)
    mae = {}
    for a in ARMS:
        per_q = {q: (np.asarray(supp[a]["quarters"][q]["per_answer"], float) * np.asarray(sds[q])).tolist()
                 for q in C.QUARTERS}
        mae[a] = {"per_quarter": per_q, "mean": np.mean([per_q[q] for q in C.QUARTERS], 0).tolist(),
                  "std_mean": supp[a]["per_answer"], "std_primary_mean": supp[a]["primary_mean"]}
    rmse = {}
    for a in RI_ARMS:
        per_q = {q: (np.asarray(ri[q]["arms"][a]["secondary_per_variable"], float) * np.asarray(sds[q])).tolist()
                 for q in C.QUARTERS}
        rmse[a] = {"per_quarter": per_q, "mean": np.mean([per_q[q] for q in C.QUARTERS], 0).tolist()}
    # consistency: supplementary V2 per-answer vs stage-RI D0 primary_per_variable (same locked model)
    cons = {q: float(np.max(np.abs(np.asarray(supp["V2"]["quarters"][q]["per_answer"])
                                   - np.asarray(ri[q]["arms"]["D0"]["primary_per_variable"])))) for q in C.QUARTERS}
    med = {q: float(np.max(np.abs(np.asarray(supp["med7"]["quarters"][q]["per_answer"])
                                  - np.asarray(ri[q]["arms"]["median"]["primary_per_variable"])))) for q in C.QUARTERS}
    out.update(mae_points=mae, rmse_arm_map={"V2": "D0", "med7": "median", "V1 final": "v1_final"},
               med7_vs_ri_median_per_answer_max_abs_diff=med, rmse_points=rmse, v2_supp_vs_ri_d0_per_answer_max_abs_diff=cons,
               rmse_not_available={a: "no per-quarter per-answer RMSE is committed for this arm" for a in
                                   ("WO", "BPB", "EN", "LGBM") + FT.MEMBERS if a != "med7"})
    (ROOT / OUT_REL).write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("written", OUT_REL, "| V2 supp vs RI D0 per-answer max diff", max(cons.values()), flush=True)


if __name__ == "__main__":
    main()
