"""Table 5, step 1c part 2 (supplementary environment only; paper DECISIONS 8): PMData BPB, Elastic Net and LightGBM
re-run with the pinned code, the reproduction gates, and errors in questionnaire units for every arm.

Usage:  /home/user/venvs/supp/bin/python -B -m paper.table5.pm_tab --work DIR --pmzip ZIP --pmdata DIR

Thin wrapper over the pinned functions, unchanged: stage2_tab.env_check / run_job / assemble, common.pm_fold,
features.athlete_sd / features / members, tabular.bpb, score.baselines / std_errors / pooled. Forecasts stay in DIR.
Gates: 7-day median and BPB pooled scores <= 1e-12; EN and LightGBM per-seed pooled scores and per-answer pooled
scores <= 1e-9; part 1 (pm_v2: M0 and wellness-only <= 1e-12) must have passed. Any failure: STOP.
Points (no SD): per window |rounded forecast - observed| in raw units; mean within participant per answer over all
fold-A windows (pooled over months); equal-weight mean over participants. RMSE: per participant sqrt(mean squared
unrounded error) per answer, then the equal-weight mean. Seeds scored separately, then averaged.
Writes paper/table5/pmdata_points.json (aggregates only; no participant identifiers).
"""
import argparse
import json
import multiprocessing as mp
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

from paper.supp_baselines import stage2_tab as S2  # sets the single-thread variables first
from paper.supp_baselines import common as C
from paper.supp_baselines import features as FT
from paper.supp_baselines import tabular as T
from paper.table5 import pm_gate

from paper.pmdata import score as PS  # noqa: E402
from v2.stage_ri.frame import round_to_answers  # noqa: E402

ROOT = C.ROOT
OUT_REL = "paper/table5/pmdata_points.json"
TOL_EXACT, TOL_TAB = 1e-12, 1e-9
SEEDED = ("V2", "WO", "LGBM")


def raw_points(fds, preds, parts):
    """preds: {fold: [N, 7] raw forecast} -> (MAE points [7], RMSE points [7]) over the pooled fold-A windows."""
    ab, sq, ids = [], [], []
    for n, fd in fds.items():
        y, p = fd.eval.y_raw.astype(float), np.asarray(preds[n], float)
        r = round_to_answers(p, PS.integer_grids(fd.train.y_raw))
        ab.append(np.abs(r - y)); sq.append((p - y) ** 2); ids.append(fd.eval.athlete_id.astype(str))
    ab, sq, ids = np.concatenate(ab), np.concatenate(sq), np.concatenate(ids)
    present = [p for p in parts if (ids == p).any()]
    mae = np.mean([ab[ids == p].mean(0) for p in present], 0)
    rmse = np.mean([np.sqrt(sq[ids == p].mean(0)) for p in present], 0)
    return mae, rmse, len(present)


def std_scores(fds, preds, parts):
    """Pinned PMData scoring: pooled primary / secondary and the per-answer pooled primary (as stage2_tab.analyse)."""
    errs = {n: PS.std_errors(fds[n], preds[n]) for n in fds}
    c = PS.pooled([(fds[n].eval.athlete_id, errs[n]) for n in fds], parts)
    ea = np.concatenate([errs[n]["abs"] for n in fds])
    ia = np.concatenate([fds[n].eval.athlete_id for n in fds]).astype(str)
    pa = np.mean([ea[ia == p].mean(0) for p in parts], 0)
    return float(np.nanmean(c["primary"])), float(np.nanmean(c["secondary"])), pa


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--pmzip", required=True)
    ap.add_argument("--pmdata", required=True)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args(argv)
    work = Path(a.work).resolve()
    if ROOT in work.parents or work == ROOT:
        raise C.Refused("--work must be outside the repository")
    pmdata = str(Path(a.pmdata).resolve())
    S2.CTX["work"] = str(work)
    checks = {"gate": pm_gate.gate(), "env": S2.env_check()}
    p1 = json.loads((work / "stage1" / "checks.json").read_text(encoding="utf-8"))
    bad = [f for f, h in p1["manifest"].items() if C.sha256(work / "stage1" / "fits" / f) != h]
    if not p1.get("passed") or bad or len(p1["manifest"]) != 18:
        raise C.Refused("part 1 (pm_v2) did not pass or its forecasts changed")
    checks["part1"] = {k: p1[k] for k in ("M0", "WO")}
    checks["pmdata_copy"] = C.check_pm_zip(a.pmzip, pmdata)
    t = subprocess.run([sys.executable, "-B", "-m", "pytest", "-q", "-p", "no:cacheprovider",
                        "paper/supp_baselines/tests/test_tab_parts.py"], cwd=ROOT, capture_output=True, text=True)
    checks["prefit_tab"] = {"returncode": t.returncode, "summary": t.stdout.strip().splitlines()[-1]}
    if t.returncode != 0:
        raise C.Refused("pinned unit checks failed: " + checks["prefit_tab"]["summary"])
    ok, d = C.pm_counts(pmdata)
    if not ok:
        raise C.Refused("PMData fold counts differ")
    print("gate, environment, part 1, zip, unit checks and counts passed", flush=True)

    # ---------------- as stage2_tab.prepare, PMData keys only
    reg = {}
    for n in C.PM_FOLDS:
        day, fd = C.pm_day(pmdata), C.pm_fold(pmdata, n, 28)
        ath = FT.athlete_sd(day, C.train_rows(day, fd))
        reg[("pm", n, None)] = {"fd": fd, "day": day, "ath": ath, "X_tr": FT.features(fd.train, fd.scaler, ath),
                                "X_ev": FT.features(fd.eval, fd.scaler, ath),
                                "mem_in": FT.members(fd.train.subset(fd.inner_slice), fd.scaler),
                                "mem_ev": FT.members(fd.eval, fd.scaler)}
    S2.CTX["reg"] = reg
    base = [("pm", n, None) for n in C.PM_FOLDS]
    jobs = [("lgb", k + (v, s)) for k in base for s in C.SEEDS for v in range(7)] + \
           [("en", k + (v,)) for k in base for v in range(7)]
    with mp.get_context("fork").Pool(a.workers) as pool:
        for i, (name, sec) in enumerate(pool.imap_unordered(S2.run_job, jobs), 1):
            print(f"[{i}/{len(jobs)}] {name} {sec}", flush=True)

    # ---------------- assemble forecasts (raw units)
    fds = {n: C.pm_fold(pmdata, n, 14) for n in C.PM_FOLDS}       # history 14 = the pinned PMData run's folds
    P = {}
    for n in C.PM_FOLDS:
        e = reg[("pm", n, None)]
        fd = e["fd"]
        if not (C.same_windows(fds[n].eval, fd.eval) and C.same_scaler(fds[n].scaler, fd.scaler)):
            raise C.Refused("PMData history-14 and history-28 folds differ")
        p_bpb, _, _ = T.bpb(fd, "pm", fd.train.subset(fd.inner_slice), e["mem_in"], e["mem_ev"])
        P[n] = {"V2": [np.load(work / "stage1" / "fits" / f"pm_{n}_100_V2_s{s}.npz")["pred"] for s in C.SEEDS],
                "WO": [np.load(work / "stage1" / "fits" / f"pm_{n}_100_WO_s{s}.npz")["pred"] for s in C.SEEDS],
                "LGBM": [S2.assemble("lgb", "pm", n, None, s)[0] for s in C.SEEDS],
                "EN": [S2.assemble("en", "pm", n, None)[0]], "BPB": [p_bpb],
                "median": [PS.baselines(fds[n])["median"]], **{m: [e["mem_ev"][m]] for m in FT.MEMBERS}}
    parts = sorted(set().union(*[set(fd.eval.athlete_id.astype(str)) for fd in fds.values()]))
    arms = list(P[C.PM_FOLDS[0]])
    for arm in arms:
        for n in C.PM_FOLDS:
            if not all(x.shape == fds[n].eval.y_raw.shape and np.isfinite(x).all() for x in P[n][arm]):
                raise C.Refused(f"bad forecast {arm} {n}")

    # ---------------- reproduction gates
    supp = json.loads((ROOT / C.RESULTS_REL / "results.json").read_text(encoding="utf-8"))["results"]["pmdata"]["scores"]
    pm = json.loads((ROOT / C.PM_RESULTS_REL).read_text(encoding="utf-8"))["results"]["A-R1"]["scores"]
    std, gates = {}, {}
    for arm in arms:
        k = len(P[C.PM_FOLDS[0]][arm])
        got = [std_scores(fds, {n: P[n][arm][s] for n in C.PM_FOLDS}, parts) for s in range(k)]
        std[arm] = {"primary_per_seed": [g[0] for g in got], "secondary_per_seed": [g[1] for g in got],
                    "per_answer": np.mean([g[2] for g in got], 0)}
        if arm == "median":
            ref = pm["median"]["pooled"]
            dp = abs(np.mean(std[arm]["primary_per_seed"]) - ref["primary"]["mean"])
            ds_ = abs(np.mean(std[arm]["secondary_per_seed"]) - ref["secondary"]["mean"])
            dpa = float(np.max(np.abs(std[arm]["per_answer"] - np.asarray(supp["med7"]["per_answer"]))))
            gates[arm] = {"ref": "paper/results/pmdata A-R1 median pooled (and supp med7 per_answer)",
                          "max_abs_diff_pooled": max(dp, ds_), "max_abs_diff_per_answer": dpa,
                          "tolerance": TOL_EXACT, "passed": bool(max(dp, ds_) <= TOL_EXACT)}
            continue
        ref = supp[arm]["pooled"]
        dp = max(abs(a_ - b_) for m in ("primary", "secondary")
                 for a_, b_ in zip(std[arm][f"{m}_per_seed"], ref[m]["per_seed"]))
        dpa = float(np.max(np.abs(std[arm]["per_answer"] - np.asarray(supp[arm]["per_answer"]))))
        if arm in ("EN", "LGBM"):
            tol, ok_ = TOL_TAB, dp <= TOL_TAB and dpa <= TOL_TAB
        elif arm in ("BPB", "V2", "WO"):
            tol, ok_ = TOL_EXACT, dp <= TOL_EXACT
        else:   # members: not a required gate (descriptive), reported
            tol, ok_ = TOL_EXACT, True
        gates[arm] = {"ref": f"paper/results/supp_baselines pmdata scores.{arm}.pooled", "max_abs_diff_pooled": dp,
                      "max_abs_diff_per_answer": dpa, "tolerance": tol, "passed": bool(ok_),
                      "required": arm in ("V2", "WO", "BPB", "EN", "LGBM")}
    checks["gates"] = gates
    passed = all(g["passed"] for g in gates.values()) and p1["passed"]
    print(json.dumps({k: [v["max_abs_diff_pooled"], v["max_abs_diff_per_answer"], v["passed"]]
                      for k, v in gates.items()}), flush=True)
    out = {"step": "1c", "decision": "paper DECISIONS 8", "checks": checks, "gate_passed": bool(passed),
           "answers": list(C.TARGETS), "participants": len(parts)}
    if not passed:
        (ROOT / OUT_REL).write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
        print("STOP: reproduction gate failed", flush=True)
        sys.exit(1)

    # ---------------- questionnaire units
    pts = {}
    for arm in arms:
        k = len(P[C.PM_FOLDS[0]][arm])
        per = [raw_points(fds, {n: P[n][arm][s] for n in C.PM_FOLDS}, parts) for s in range(k)]
        pts[arm] = {"mae_points_per_seed": [x[0].tolist() for x in per], "rmse_points_per_seed": [x[1].tolist() for x in per],
                    "mae_points": np.mean([x[0] for x in per], 0).tolist(),
                    "rmse_points": np.mean([x[1] for x in per], 0).tolist(), "participants": per[0][2],
                    "std_per_answer": std[arm]["per_answer"].tolist(),
                    "std_primary": float(np.mean(std[arm]["primary_per_seed"])),
                    "std_secondary": float(np.mean(std[arm]["secondary_per_seed"]))}
    out["points"] = pts
    out["identical_median_med7"] = bool(all(np.array_equal(P[n]["median"][0], P[n]["med7"][0]) for n in C.PM_FOLDS))
    blob = json.dumps(out, default=float)
    if re.search(r"\bpm\d\d\b|\bp\d\d\b|\bathlete_id\b", blob):
        raise C.Refused("participant identifiers in the output")
    (ROOT / OUT_REL).write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    print("written", OUT_REL, flush=True)


if __name__ == "__main__":
    main()
