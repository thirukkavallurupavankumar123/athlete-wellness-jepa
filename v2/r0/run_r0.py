"""R0 reference run (protocol v2/protocols/R0.md).

The frozen V1 comparators are retrained per quarter on V2's data harness: v2.data.load_fold -> v2.r0.adapter
(bit-identical to experiments/robustness_dev run.load_split, test_r0_adapter), fitted with the frozen fitter
functions of experiments/robustness_dev/run.py, imported unchanged. Fit caches (per-window predictions) go to
v2/_work/r0/ (git-ignored, never committed); only aggregates go to v2/results/r0/.

Usage:  .venv-v2/bin/python -B -m v2.r0.run_r0 run        (resumable)
        .venv-v2/bin/python -B -m v2.r0.run_r0 smoke DIR  (mechanics only: 2-3 epochs, one quarter)
"""
import hashlib
import json
import multiprocessing as mp
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

import v2  # noqa: F401  (paths)

ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT / "v2" / "_work" / "r0"
RES = ROOT / "v2" / "results" / "r0"
REF = ROOT / "experiments" / "robustness_dev"
PROTOCOL = ROOT / "v2" / "protocols" / "R0.md"
QUARTERS = ("2020-Q4", "2021-Q1", "2021-Q2", "2021-Q3")
SEEDS = (0, 1, 2)
TOL = 1e-3
WAVE1 = [(q, a, s) for q in QUARTERS for a in ("aux_0.3", "concat") for s in SEEDS] + [("2021-Q1", "control", s) for s in SEEDS]
WAVE2 = [(q, "concat_blend", s) for q in QUARTERS for s in SEEDS]
T0 = time.time()
_D = {}


def log(*a):
    print(f"[{time.time() - T0:8.1f}s]", *a, flush=True)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def code_hashes():
    files = [ROOT / "v2" / "r0" / "run_r0.py", ROOT / "v2" / "r0" / "adapter.py", *sorted((ROOT / "v2" / "data").glob("*.py")),
             REF / "run.py", *sorted((ROOT / "experiments" / "improve").glob("*.py"))]
    return {str(f.relative_to(ROOT)): sha(f) for f in files}


def _setup(out, smoke):
    from experiments.robustness_dev import run
    run._setup(out, smoke)          # deterministic torch (1 thread), devdata.activate, write guard confined to out
    return run


def split_dict(q):
    if q not in _D:
        from v2 import data as D
        from v2.r0.adapter import to_v1_dict
        _D[q] = to_v1_dict(D.load_fold(D.load(), D.fold(q)), q)
    return _D[q]


def fit_task(task):
    q, arm, seed, out, smoke = task
    run = _setup(out, smoke)
    from confirmation import metric
    jpath, npath = run.fit_paths(q, arm, seed)
    if jpath.exists() and npath.exists():
        return q, arm, seed, "cached", run._GUARD["counters"]["denied"]
    t = time.time()
    plog = lambda *a: log(f"[{q} {arm} s{seed}]", *a)
    d = split_dict(q)
    fitter = {"concat": run.concat_fit, "concat_blend": run.concat_blend_fit}.get(arm)
    p, meta = fitter(d, seed, plog) if fitter else run.encoder_fit(d, arm, seed, plog)
    if p.shape != (len(d["idev"]), 7) or not np.isfinite(p).all():
        raise RuntimeError("bad predictions")
    score = float(metric.score(d["ev"].y_raw, p, d["idev"], d["sd"]))
    meta = {"split": q, "arm": arm, "seed": seed, "eval_score": score, "seconds": round(time.time() - t, 1),
            "protocol_sha256": sha(PROTOCOL) if PROTOCOL.exists() else None, "data_checks": d["checks"], **meta}
    jpath.parent.mkdir(parents=True, exist_ok=True)
    np.savez(npath, prediction=p, window_id=d["ev"].window_id.astype(str))
    jpath.write_text(json.dumps(meta, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)), encoding="utf-8")
    plog(f"done in {meta['seconds']}s")
    return q, arm, seed, "fitted", run._GUARD["counters"]["denied"]


def run_waves(out, smoke, waves):
    ctx = mp.get_context("spawn")
    denied = 0
    for i, wave in enumerate(waves, 1):
        log(f"wave {i}: {len(wave)} tasks")
        with ctx.Pool(4) as pool:
            for q, arm, seed, status, den in pool.imap_unordered(fit_task, [(*t, str(out), smoke) for t in wave]):
                denied = max(denied, den)
                log(f"{q} {arm} s{seed}: {status}")
    return denied


# ------------------------------------------------------------------ analysis
def _per_athlete_counts(ids):
    u, c = np.unique(ids, return_counts=True)
    return u, c


def analyse(denied):
    from confirmation import metric
    import devdata
    from experiments.robustness_dev import run
    devdata.activate()
    run.OUT = WORK          # read the cached fits; no write guard here (the main process writes v2/results/r0)
    ref_res = json.loads((REF / "results.json").read_text())
    out = {"protocol_sha256": sha(PROTOCOL), "code_sha256": code_hashes(), "guard_denied": denied, "tolerance": TOL,
           "quarters": {}, "max_abs_diff": {}, "stop": False}
    arms_main = ("aux_0.3", "concat_blend", "r7")
    for q in QUARTERS:
        d = split_dict(q)
        y, ids, sd = d["ev"].y_raw, d["idev"], d["sd"]
        u, c = _per_athlete_counts(ids)
        a14 = set(u[c >= 14])
        counts = {"train_windows": len(d["idtr"]), "inner_fit": int(d["it"].sum()), "inner_slice": int(d["iv"].sum()),
                  "eval_windows": len(ids), "eval_athletes": len(u), "athletes_ge14": len(a14),
                  "windows_ge14": int(np.isin(ids, list(a14)).sum()),
                  "eval_targets": [str(d["ev"].target_date.min()), str(d["ev"].target_date.max())]}
        qo = {"counts_all_arms": counts, "arms": {}}
        arms = list(arms_main) + ["concat"] + (["control"] if q == "2021-Q1" else [])
        for arm in arms:
            if arm == "r7":
                preds = [d["Bev"][:, :7]]
                ref_scores = [ref_res["blocks"][q]["primary"]["arms"]["r7"]["score"]]
                ref_preds = None
                sel = [{}]
            else:
                preds, ref_scores, ref_preds, sel = [], [], [], []
                for s in SEEDS:
                    jp, npz = run.fit_paths(q, arm, s)
                    with np.load(npz, allow_pickle=False) as z:
                        assert np.array_equal(z["window_id"], d["ev"].window_id.astype(str))
                        preds.append(z["prediction"])
                    m = json.loads(jp.read_text())
                    with np.load(REF / "fits" / q / f"{arm}_seed{s}.npz", allow_pickle=False) as z:
                        assert np.array_equal(z["window_id"], d["ev"].window_id.astype(str)), "reference window order"
                        ref_preds.append(z["prediction"])
                    rm = json.loads((REF / "fits" / q / f"{arm}_seed{s}.json").read_text())
                    ref_scores.append(rm["eval_score"])
                    keys = [k for k in ("encoder_best_epoch", "readout_stop_epoch", "blend_weights", "best_epoch", "concat_best_epoch")
                            if k in m]
                    sel.append({"fields": {k: m[k] for k in keys}, "identical_to_reference": all(m[k] == rm.get(k) for k in keys),
                                "inner_score": m.get("inner_score"), "ref_inner_score": rm.get("inner_score")})
            per_seed = [float(metric.score(y, p, ids, sd)) for p in preds]
            per_var = np.mean([np.asarray(metric.per_variable(y, p, ids, sd), float) for p in preds], 0).tolist()
            mean = float(np.mean(per_seed))
            ref_mean = float(np.mean(ref_scores))
            diffs = [a - b for a, b in zip(per_seed, ref_scores)] + [mean - ref_mean]
            pred_diff = None if ref_preds is None else float(max(np.abs(p - r).max() for p, r in zip(preds, ref_preds)))
            qo["arms"][arm] = {"score": mean, "per_seed": per_seed, "per_variable": per_var, "reference_score": ref_mean,
                               "reference_per_seed": ref_scores, "score_diffs": diffs, "max_abs_score_diff": float(np.max(np.abs(diffs))),
                               "max_abs_prediction_diff_raw_units": pred_diff, "selection": sel}
            out["max_abs_diff"][f"{q}/{arm}"] = float(np.max(np.abs(diffs)))
            if arm in arms_main + ("control",) and np.max(np.abs(diffs)) > TOL:
                out["stop"] = True
        out["quarters"][q] = qo
    out["mean_over_quarters"] = {arm: {"score": float(np.mean([out["quarters"][q]["arms"][arm]["score"] for q in QUARTERS])),
                                       "per_seed": [float(np.mean([out["quarters"][q]["arms"][arm]["per_seed"][i] for q in QUARTERS]))
                                                    for i in range(1 if arm == "r7" else 3)]}
                                 for arm in ("aux_0.3", "concat_blend", "r7", "concat")}
    return out


def report(out):
    L = ["# R0 reference: V1 comparators retrained through V2's data harness", "",
         f"Protocol `v2/protocols/R0.md` (sha256 `{out['protocol_sha256'][:16]}…`). Development data only (≤ 2021-09-30). "
         f"Guard denials: {out['guard_denied']}. Tolerance {out['tolerance']:g} on every score difference. "
         f"**{'STOP: a difference exceeds the tolerance' if out['stop'] else 'All differences within tolerance'}.**", "",
         "Equal-athlete standardized MAE on each quarter's evaluation block (primary population: all athletes with ≥ 1 window). "
         "Seed means over seeds 0, 1, 2 (7-day mean: one value).", "",
         "## Scores", "",
         "| Quarter | V1 final (aux_0.3 + blend) | per seed | concat + blend | per seed | 7-day mean |",
         "|---|---:|---|---:|---|---:|"]
    f = lambda v: f"{v:.6f}"
    for q in QUARTERS:
        a = out["quarters"][q]["arms"]
        L.append(f"| {q} | {f(a['aux_0.3']['score'])} | {', '.join(map(f, a['aux_0.3']['per_seed']))} | {f(a['concat_blend']['score'])} | "
                 f"{', '.join(map(f, a['concat_blend']['per_seed']))} | {f(a['r7']['score'])} |")
    m = out["mean_over_quarters"]
    L.append(f"| **mean** | {f(m['aux_0.3']['score'])} | {', '.join(map(f, m['aux_0.3']['per_seed']))} | {f(m['concat_blend']['score'])} | "
             f"{', '.join(map(f, m['concat_blend']['per_seed']))} | {f(m['r7']['score'])} |")
    L += ["", "## Reproduction of experiments/robustness_dev (cloud-dev `2e35e48`)", "",
          "Largest absolute difference over the three per-seed scores and the seed mean; largest absolute per-window prediction "
          "difference (raw units); selection fields (epochs, readout stop, blend weights) identical to the reference.", "",
          "| Quarter | Arm | max abs score diff | max abs prediction diff | selection identical |", "|---|---|---:|---:|---|"]
    for q in QUARTERS:
        for arm, a in out["quarters"][q]["arms"].items():
            pdf = "n/a (no training)" if a["max_abs_prediction_diff_raw_units"] is None else f"{a['max_abs_prediction_diff_raw_units']:.3g}"
            si = "n/a" if arm == "r7" else str(all(s["identical_to_reference"] for s in a["selection"]))
            L.append(f"| {q} | {arm} | {a['max_abs_score_diff']:.3g} | {pdf} | {si} |")
    L += ["", "## Eligible targets and athletes (identical for every arm of a quarter)", "",
          "| Quarter | Train windows | Inner fit | Inner slice | Eval windows | Eval athletes | Athletes ≥ 14 | Windows (≥ 14) | Eval targets |",
          "|---|---:|---:|---:|---:|---:|---:|---:|---|"]
    for q in QUARTERS:
        c = out["quarters"][q]["counts_all_arms"]
        L.append(f"| {q} | {c['train_windows']} | {c['inner_fit']} | {c['inner_slice']} | {c['eval_windows']} | {c['eval_athletes']} | "
                 f"{c['athletes_ge14']} | {c['windows_ge14']} | {c['eval_targets'][0]}..{c['eval_targets'][1]} |")
    L += ["", "## Selection record", ""]
    for q in QUARTERS:
        for arm in ("aux_0.3", "concat", "concat_blend") + (("control",) if q == "2021-Q1" else ()):
            for s, sel in zip(SEEDS, out["quarters"][q]["arms"][arm]["selection"]):
                L.append(f"- {q} {arm} s{s}: {json.dumps(sel['fields'])}")
    return "\n".join(L) + "\n"


def git_commit_push(paths, msg):
    subprocess.run(["git", "add", *map(str, paths)], cwd=ROOT, check=True)
    if subprocess.run(["git", "diff", "--cached", "--quiet"], cwd=ROOT).returncode == 0:
        return
    msg += "\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>\nClaude-Session: https://claude.ai/code/session_011hEf21h6DyXoUvJJnZHbw9"
    subprocess.run(["git", "commit", "-q", "-m", msg], cwd=ROOT, check=True)
    for i in range(4):
        if subprocess.run(["git", "push", "-q", "origin", "v2-dev"], cwd=ROOT).returncode == 0:
            return
        time.sleep(2 ** (i + 1))
    raise RuntimeError("push failed")


def main():
    phase = sys.argv[1]
    if phase == "smoke":
        out = Path(sys.argv[2])
        denied = run_waves(out, True, [[("2020-Q4", "aux_0.3", 0), ("2020-Q4", "concat", 0)], [("2020-Q4", "concat_blend", 0)]])
        log(f"smoke done; guard denials {denied}")
        return
    if phase != "run":
        raise SystemExit("phase: run | smoke DIR")
    if not PROTOCOL.exists():
        raise SystemExit("protocol missing")
    WORK.mkdir(parents=True, exist_ok=True)
    denied = run_waves(WORK, False, [WAVE1, WAVE2])
    out = analyse(denied)
    RES.mkdir(parents=True, exist_ok=True)
    (RES / "results.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    (RES / "REPORT.md").write_text(report(out), encoding="utf-8")
    log("STOP: difference above tolerance" if out["stop"] else "all differences within tolerance")


if __name__ == "__main__":
    main()
