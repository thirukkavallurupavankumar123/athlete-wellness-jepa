"""Table 5, step 1c part 1 (original .venv-v2 only; paper DECISIONS 8): PMData V2 (= M0) and wellness-only fits.

Usage:  .venv-v2/bin/python -B -m paper.table5.pm_v2 --work DIR --pmzip ZIP --pmdata DIR

Thin wrapper: gate (pm_gate), zip and fold-count checks (common.check_pm_zip, common.pm_counts), then the pinned
stage1_v2.fit_one, unchanged, for ("V2"|"WO", "pm", A-Jan/A-Feb/A-Mar, seeds 0/1/2). Forecasts stay in DIR (outside
the repository; never committed). Gates (tolerance 1e-12, per-seed pooled primary and secondary):
  M0  vs paper/results/pmdata/results.json A-R1 scores.M0.pooled  (stage1_v2.pm_reproduction, unchanged)
  WO  vs paper/results/supp_baselines/results.json pmdata scores.WO.pooled
"""
import argparse
import json
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np

from paper.supp_baselines import common as C
from paper.supp_baselines import stage1_v2 as S1
from paper.table5 import pm_gate

from paper.pmdata import score as PS  # noqa: E402

ROOT = C.ROOT
TOL = 1e-12


def wo_reproduction(work, data):
    ref = json.loads((ROOT / "paper/results/supp_baselines/results.json").read_text(encoding="utf-8"))
    ref = ref["results"]["pmdata"]["scores"]["WO"]["pooled"]
    fds = {n: C.pm_fold(data, n, 14) for n in C.PM_FOLDS}
    parts = sorted(set().union(*[set(fd.eval.athlete_id.astype(str)) for fd in fds.values()]))
    got = {"primary": [], "secondary": []}
    for s in C.SEEDS:
        c = PS.pooled([(fds[n].eval.athlete_id, PS.std_errors(fds[n], S1.load_pred(work, "WO", "pm", n, None, s)))
                       for n in C.PM_FOLDS], parts)
        for m in got:
            got[m].append(float(np.nanmean(c[m])))
    d = {m: max(abs(a - b) for a, b in zip(got[m], ref[m]["per_seed"])) for m in got}
    return {"per_seed": got, "max_abs_diff": d, "passed": bool(max(d.values()) <= TOL)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--pmzip", required=True)
    ap.add_argument("--pmdata", required=True)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args(argv)
    if Path(sys.prefix).resolve() != S1.VENV_V2.resolve():
        raise C.Refused("runs in the original .venv-v2 only")
    work = Path(a.work).resolve() / "stage1"
    if ROOT in work.parents:
        raise C.Refused("--work must be outside the repository")
    S1.ARGS.update(work=str(work), pmdata=str(Path(a.pmdata).resolve()))
    checks = {"gate": pm_gate.gate()}
    checks["pmdata_copy"] = C.check_pm_zip(a.pmzip, S1.ARGS["pmdata"])
    ok, d = C.pm_counts(S1.ARGS["pmdata"])
    checks["counts"] = {"passed": ok, "pmdata": d}
    if not ok:
        raise C.Refused("PMData fold counts differ: " + json.dumps(d))
    print("gate, zip and counts passed", flush=True)
    jobs = [(m, "pm", n, None, s) for m in ("V2", "WO") for n in C.PM_FOLDS for s in C.SEEDS]
    S1.run_jobs(jobs, a.workers, "fits")
    checks["M0"] = S1.pm_reproduction(work, S1.ARGS["pmdata"])
    checks["WO"] = wo_reproduction(work, S1.ARGS["pmdata"])
    checks["passed"] = bool(checks["M0"]["passed"] and checks["WO"]["passed"])
    checks["manifest"] = {S1.fit_name(*j): C.sha256(work / "fits" / S1.fit_name(*j)) for j in jobs}
    (work / "checks.json").write_text(json.dumps(checks, indent=1, default=str), encoding="utf-8")
    print("M0", checks["M0"]["max_abs_diff"], "WO", checks["WO"]["max_abs_diff"], "passed", checks["passed"], flush=True)
    if not checks["passed"]:
        print("STOP: reproduction gate failed", flush=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
