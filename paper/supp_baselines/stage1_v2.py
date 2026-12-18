"""SUPPLEMENTARY baseline study, stage 1 (original .venv-v2 only): every V2 fit (protocol §8 check 2).

Usage:  .venv-v2/bin/python -B -m paper.supp_baselines.stage1_v2 --work DIR --pmzip ZIP --pmdata DIR --run

1. Gate (protocol amendment 1, code, wheel, FINAL and PMData pins; no finished report). This must be .venv-v2.
2. Pre-fit checks: pytest paper/supp_baselines/tests/test_v2_parts.py (arm-4 proofs (a), (b), (c')).
3. PMData zip SHA-256 and member equality; SoccerMon, history-length and PMData fold counts (§8 checks 3, 8).
4. Reproductions first: 12 V2-INC (SoccerMon) + 9 M0 (PMData) fits; per-seed scores must equal the committed values
   (<= 1e-12) and FINAL's means 0.4722 / 0.7204 (§8 checks 4-5). Any failure stops before a new arm is fitted.
5. New V2 fits: arm 4 (12 SoccerMon + 9 PMData) and arm 5 (36 SoccerMon history-length fits).
6. Forecasts, their SHA-256s and the checks go to DIR/stage1 (outside the repository) for stage 2.
"""
import argparse
import json
import multiprocessing as mp
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from paper.supp_baselines import common as C

from confirmation import metric  # noqa: E402
from v2.models import recipe  # noqa: E402
from v2.stage_ri import frame as FR  # noqa: E402

from paper.pmdata import score as PS  # noqa: E402
from paper.supp_baselines import ablation as AB  # noqa: E402

ROOT = C.ROOT
VENV_V2 = ROOT / ".venv-v2"
ARGS = {}


def fit_name(model, ds, fold, frac, seed):
    return f"{ds}_{fold}_{'100' if frac is None else int(frac * 100)}_{model}_s{seed}.npz"


def fold_of(ds, fold, frac):
    if ds == "pm":
        return C.pm_fold(ARGS["pmdata"], fold, 14)        # exactly as the pinned PMData run
    return C.sm_fold(fold) if frac is None else C.sm_frac_fold(fold, frac)


def fit_one(job):
    model, ds, fold, frac, seed = job
    path = Path(ARGS["work"]) / "fits" / fit_name(*job)
    if path.exists():
        return path.name, "cached"
    recipe.set_determinism()
    fd = fold_of(ds, fold, frac)
    t0 = time.time()
    quiet = lambda *a, **k: None  # noqa: E731
    if model == "V2":
        p, meta = recipe.fit_v1_final(fd, 14, seed, log=quiet)
    elif model == "WO":
        with AB.wellness_only():
            p, meta = recipe.fit_v1_final(fd, 14, seed, log=quiet)
        if recipe.to_inputs is not AB.to_inputs:
            raise RuntimeError("ablation wrapper not restored")
    else:
        raise ValueError(model)
    keep = {k: meta[k] for k in ("encoder_best_epoch", "encoder_epochs_run", "readout_stop_epoch", "blend_weights", "inner_score")}
    keep["seconds"] = round(time.time() - t0, 1)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, pred=np.asarray(p, float), meta=json.dumps(keep, default=float))
    tmp.rename(path)
    return path.name, keep["seconds"]


def load_pred(work, *job):
    return np.load(Path(work) / "fits" / fit_name(*job))["pred"]


def run_jobs(jobs, workers, tag):
    with mp.get_context("fork").Pool(workers) as pool:
        for i, (name, sec) in enumerate(pool.imap_unordered(fit_one, jobs), 1):
            print(f"[{tag} {i}/{len(jobs)}] {name} {sec}", flush=True)


def sm_reproduction(work):
    ri = json.loads((ROOT / C.RI_REL).read_text(encoding="utf-8"))["quarters"]
    out, ok, means = {}, True, {"primary": [], "secondary": []}
    for q in C.QUARTERS:
        fd = C.sm_fold(q)
        y, ids, sd = fd.eval.y_raw, fd.eval.athlete_id.astype(str), np.asarray(fd.scaler.wellness_scale, float)
        g = FR.answer_grids(fd.train.y_raw)
        prim, sec = [], []
        for s in C.SEEDS:
            p = load_pred(work, "V2", "sm", q, None, s)
            if p.shape != y.shape or not np.isfinite(p).all():
                raise C.Refused(f"bad fit {q} s{s}")
            prim.append(float(metric.score(y, FR.round_to_answers(p, g), ids, sd)))
            sec.append(float(FR.rmse_score(y, p, ids, sd)))
        ref = ri[q]["arms"]["D0"]
        d1 = max(abs(a - b) for a, b in zip(prim, ref["primary_per_seed"]))
        d2 = max(abs(a - b) for a, b in zip(sec, ref["secondary_per_seed"]))
        out[q] = {"primary": prim, "secondary": sec, "max_abs_diff_primary": d1, "max_abs_diff_secondary": d2,
                  "passed": d1 <= 1e-12 and d2 <= 1e-12}
        ok &= out[q]["passed"]
        means["primary"].append(np.mean(prim)); means["secondary"].append(np.mean(sec))
    m = {k: float(np.mean(v)) for k, v in means.items()}
    match = all(round(m[k], 4) == C.FINAL_MEANS[k] for k in m)
    return {"per_seed": out, "means": m, "means_match_final": match, "passed": bool(ok and match)}


def pm_reproduction(work, data):
    ref = json.loads((ROOT / C.PM_RESULTS_REL).read_text(encoding="utf-8"))["results"]["A-R1"]["scores"]["M0"]["pooled"]
    fds = {n: C.pm_fold(data, n, 14) for n in C.PM_FOLDS}
    parts = sorted(set().union(*[set(fd.eval.athlete_id.astype(str)) for fd in fds.values()]))
    got = {"primary": [], "secondary": []}
    for s in C.SEEDS:
        errs = []
        for n, fd in fds.items():
            p = load_pred(work, "V2", "pm", n, None, s)
            if p.shape != fd.eval.y_raw.shape or not np.isfinite(p).all():
                raise C.Refused(f"bad PMData fit {n} s{s}")
            errs.append((fd.eval.athlete_id, PS.std_errors(fd, p)))
        c = PS.pooled(errs, parts)
        got["primary"].append(float(np.nanmean(c["primary"])))
        got["secondary"].append(float(np.nanmean(c["secondary"])))
    d = {m: max(abs(a - b) for a, b in zip(got[m], ref[m]["per_seed"])) for m in got}
    return {"per_seed": got, "max_abs_diff": d, "passed": bool(max(d.values()) <= 1e-12)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--pmzip", required=True)
    ap.add_argument("--pmdata", required=True)
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args(argv)
    if not a.run:
        raise C.Refused("--run flag required")
    if Path(sys.prefix).resolve() != VENV_V2.resolve():
        raise C.Refused("stage 1 runs in the original .venv-v2 only")
    work = Path(a.work).resolve() / "stage1"
    if ROOT in work.parents:
        raise C.Refused("--work must be outside the repository")
    ARGS.update(work=str(work), pmdata=str(Path(a.pmdata).resolve()))
    checks = {"gate": C.gate()}
    print("gate passed", flush=True)
    t = subprocess.run([sys.executable, "-B", "-m", "pytest", "-q", "-s", "-p", "no:cacheprovider",
                        "paper/supp_baselines/tests/test_v2_parts.py"], cwd=ROOT, capture_output=True, text=True)
    summary = t.stdout.strip().splitlines()[-1] if t.stdout.strip() else t.stderr[-300:]
    cp = [ln[ln.index("(c') summary"):] for ln in t.stdout.splitlines() if "(c') summary" in ln]
    checks["prefit_v2"] = {"returncode": t.returncode, "summary": summary, "c_prime": cp[0] if cp else None}
    print("pre-fit checks (arm-4 proofs):", summary, flush=True)
    if t.returncode != 0:
        raise C.Refused("pre-fit checks failed: " + summary)
    checks["pmdata_copy"] = C.check_pm_zip(a.pmzip, ARGS["pmdata"])
    ok1, d1 = C.sm_counts()
    ok2, d2 = C.pm_counts(ARGS["pmdata"])
    checks["counts"] = {"passed": ok1 and ok2, "soccermon": d1, "pmdata": d2}
    if not (ok1 and ok2):
        raise C.Refused("fold counts differ from the protocol: " + json.dumps(checks["counts"]))
    print("PMData copy and counts passed", flush=True)

    repro = [("V2", "sm", q, None, s) for q in C.QUARTERS for s in C.SEEDS] + \
            [("V2", "pm", n, None, s) for n in C.PM_FOLDS for s in C.SEEDS]
    run_jobs(repro, a.workers, "reproduction")
    checks["reproduction_soccermon"] = sm_reproduction(work)
    checks["reproduction_pmdata"] = pm_reproduction(work, ARGS["pmdata"])
    print("reproduction:", checks["reproduction_soccermon"]["passed"], checks["reproduction_soccermon"]["means"],
          checks["reproduction_pmdata"]["passed"], flush=True)
    if not (checks["reproduction_soccermon"]["passed"] and checks["reproduction_pmdata"]["passed"]):
        (work / "reproduction_failed.json").write_text(json.dumps(checks, indent=1, default=str), encoding="utf-8")
        raise C.Refused("reproduction checks failed; no new arm fitted")

    new = [("WO", "sm", q, None, s) for q in C.QUARTERS for s in C.SEEDS] + \
          [("WO", "pm", n, None, s) for n in C.PM_FOLDS for s in C.SEEDS] + \
          [("V2", "sm", q, f, s) for f in C.FRACTIONS for q in C.QUARTERS for s in C.SEEDS]
    assert len(repro) == 21 and len(new) == 57
    run_jobs(new, a.workers, "new V2 fits")
    for job in repro + new:
        z = np.load(work / "fits" / fit_name(*job))
        fd = C.pm_fold(ARGS["pmdata"], job[2], 14) if job[1] == "pm" else C.sm_fold(job[2])
        if z["pred"].shape != fd.eval.y_raw.shape or not np.isfinite(z["pred"]).all():
            raise C.Refused(f"bad fit {job}")
    checks["fits"] = {"reproduction": len(repro), "new": len(new)}
    checks["max_date"] = C.max_date_guard()
    checks["cutoff"] = str(C.devdata.CUTOFF)
    checks["passed"] = True
    manifest = {fit_name(*j): C.sha256(work / "fits" / fit_name(*j)) for j in repro + new}
    (work / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    (work / "checks.json").write_text(json.dumps(checks, indent=1, default=str), encoding="utf-8")
    print("stage 1 done:", work, flush=True)


if __name__ == "__main__":
    main()
