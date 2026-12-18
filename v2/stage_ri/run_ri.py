"""Stage RI: re-select the incumbent under the rounded-MAE frame (protocol v2/protocols/RI.md; DECISIONS 19).

The D0 and D2 readouts are re-run on the stored stage-D latents only to recover their inner-slice predictions (checked
bit-for-bit against the cached evaluation predictions and inner scores). Selection on the inner-slice rounded MAE;
confirmatory RI* - 7-day median (rounded); both metrics reported for every arm.
Re-run caches: v2/_work/ri/ (git-ignored). Aggregates: v2/results/ri/.

Usage:  .venv-v2/bin/python -B -m v2.stage_ri.run_ri run
"""
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np

import v2  # noqa: F401  (paths)
from v2.stage_d import run_d
from v2.stage_dc import run_dc
from v2.stage_ri import frame as F
from v2.stage_t import run_t
from v2.stage_t.run_t import QUARTERS, SEEDS, ci_s, f6, fold_data, log, sha, window_ids

ROOT = run_t.ROOT
WORK = ROOT / "v2" / "_work" / "ri"
RES = ROOT / "v2" / "results" / "ri"
PROTOCOL = ROOT / "v2" / "protocols" / "RI.md"
CANDS = ("D0", "D2")
NAME = {"D0": "RI-D0", "D2": "RI-D2"}
CAP, USED_BEFORE = 15, 10


def code_hashes():
    files = [*sorted((ROOT / "v2" / "stage_ri").glob("*.py")), *sorted((ROOT / "v2" / "stage_dc").glob("*.py")),
             *sorted((ROOT / "v2" / "stage_d").glob("*.py")), *sorted((ROOT / "v2" / "stage_t").glob("*.py")),
             *sorted((ROOT / "v2" / "models").glob("*.py")), *sorted((ROOT / "v2" / "data").glob("*.py"))]
    return {str(f.relative_to(ROOT)): sha(f) for f in files}


def rerun_path(out, q, cand, s):
    return Path(out) / "readouts" / q / f"{cand}_seed{s}.npz"


def cached(q, cand, s):
    """(evaluation predictions, window ids, inner score) of the cached fit."""
    if cand == "D0":
        jp, npz = run_t.fit_paths(run_t.WORK, q, 14, s)
    else:
        jp, npz = run_d.readout_paths(run_d.WORK, q, "D2", s)
    with np.load(npz, allow_pickle=False) as z:
        return z["prediction"], z["window_id"], json.loads(jp.read_text())["inner_score"]


def readout_task(task):
    q, cand, seed, out = task
    guard = run_t.setup(out)
    from v2.models import readout
    path = rerun_path(out, q, cand, seed)
    if path.exists():
        return q, cand, seed, "cached", guard["denied"]
    t = time.time()
    sel, fin, sd = run_d.load_latents(run_d.latent_path(run_d.WORK, q, seed))
    if cand == "D0":
        inner, hp, p, p_in = readout.mlp_blend_readout(sel, fin, sd, in_sample=True, return_inner=True)
    else:
        inner, hp, p, p_in = readout.gated_readout(sel, fin, sd, loss="mae", return_inner=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, prediction=p, inner_prediction=p_in, inner_score=np.float64(inner))
    log(f"[{q} {cand} s{seed}] re-run in {time.time() - t:.1f}s (inner {inner:.6f})")
    return q, cand, seed, "fitted", guard["denied"]


def run_pool(tasks, out):
    ctx = mp.get_context("spawn")
    denied = 0
    with ctx.Pool(4) as pool:
        for q, c, s, status, den in pool.imap_unordered(readout_task, [(*t, str(out)) for t in tasks]):
            denied = max(denied, den)
            log(f"{q} {c} s{s}: {status}")
    return denied


def load_rerun(out, q, cand, s):
    with np.load(rerun_path(out, q, cand, s), allow_pickle=False) as z:
        return z["prediction"], z["inner_prediction"], float(z["inner_score"])


# ---------------------------------------------------------------- checks (§4)
def precheck(out=WORK):
    res = {"fits": {}, "passed": True}
    for q in QUARTERS:
        for c in CANDS:
            for s in SEEDS:
                p, _, inner = load_rerun(out, q, c, s)
                cp, _, cin = cached(q, c, s)
                ok = {"predictions_identical": bool(np.array_equal(p, cp)), "max_abs_diff": float(np.abs(p - cp).max()),
                      "inner_identical": inner == cin}
                ok["passed"] = ok["predictions_identical"] and ok["inner_identical"]
                res["fits"][f"{q} {c} s{s}"] = ok
                res["passed"] &= ok["passed"]
    return res


# ---------------------------------------------------------------- selection (§5)
def inner_rounded(out=WORK):
    from confirmation import metric
    per = {c: [] for c in CANDS}
    for q in QUARTERS:
        for c in CANDS:
            vals = []
            for s in SEEDS:
                sel, fin, sd = run_d.load_latents(run_d.latent_path(run_d.WORK, q, s))
                g = F.answer_grids(fin["y_fit"])
                _, p_in, _ = load_rerun(out, q, c, s)
                vals.append(float(metric.score(sel["y_eval"], F.round_to_answers(p_in, g), sel["ids_eval"], sd)))
            per[c].append(float(np.mean(vals)))
    return per, {c: float(np.mean(v)) for c, v in per.items()}


def decide(inner_mean, margin=0.002):
    gain = inner_mean["D0"] - inner_mean["D2"]
    return ("D2" if gain >= margin - 1e-12 else "D0"), float(gain)


# ---------------------------------------------------------------- analysis
ARMS = ("D0", "D2", "median", "r7", "v1_final")
LABEL = {"D0": "RI-D0 (V2-T14, MLP + blend)", "D2": "RI-D2 (V2-T14-MAE)", "median": "7-day median (C3)", "r7": "7-day mean",
         "v1_final": "V1 final (R0)"}


def contrasts(star):
    other = "D2" if star == "D0" else "D0"
    return [(f"RI* ({NAME[star]}) - 7-day median", star, "median"), (f"{NAME[other]} - 7-day median", other, "median"),
            ("RI-D2 - RI-D0", "D2", "D0"), (f"RI* ({NAME[star]}) - V1 final", star, "v1_final"),
            (f"RI* ({NAME[star]}) - 7-day mean", star, "r7")]


def arm_preds(q, arm, fd, out):
    if arm in CANDS:
        return [load_rerun(out, q, arm, s)[0] for s in SEEDS]
    if arm == "median":
        return [run_dc.rolling_median_7d(fd.eval, fd.scaler)]
    preds, _ = run_t.load_arm(q, arm, fd)
    return preds


def analyse(denied, pre, out=WORK):
    from confirmation import metric
    from v2.stage_t import stats as S
    per_q_inner, inner_mean = inner_rounded(out)
    star, gain = decide(inner_mean)
    cons = contrasts(star)
    res = {"protocol_sha256": sha(PROTOCOL), "code_sha256": code_hashes(), "guard_denied": denied, "precheck": pre,
           "selection": {"inner_rounded_per_quarter": per_q_inner, "inner_rounded_mean": inner_mean, "margin": 0.002,
                         "gain_D2_over_D0": gain, "ri_star": star},
           "configurations": {"stage_RI_new": 1, "cumulative_v2": USED_BEFORE + 1, "cap": CAP}, "quarters": {}}
    perq = {(n, m): {} for n, _, _ in cons for m in ("primary", "secondary")}
    for q in QUARTERS:
        fd = fold_data(q)
        y, ids, sd = fd.eval.y_raw, fd.eval.athlete_id.astype(str), np.asarray(fd.scaler.wellness_scale, float)
        g = F.answer_grids(fd.train.y_raw)
        athletes = np.unique(ids)
        mult = S.multiplicities(len(athletes))
        qo = {"grids": {t: [float(x[0]), float(x[-1]), float(x[1] - x[0]), len(x)] for t, x in zip(F.TARGETS, g)},
              "arms": {}, "contrasts": {}}
        comp = {}
        for arm in ARMS:
            preds = arm_preds(q, arm, fd, out)
            rp = [F.round_to_answers(p, g) for p in preds]
            prim = [float(metric.score(y, p, ids, sd)) for p in rp]
            unr = [float(metric.score(y, p, ids, sd)) for p in preds]
            sec = [F.rmse_score(y, p, ids, sd) for p in preds]
            cp, cs = [], []
            for p, r in zip(preds, rp):
                a, c1 = metric.athlete_composites(y, r, ids, sd)
                a2, c2 = F.rmse_composites(y, p, ids, sd)
                assert np.array_equal(np.asarray(a).astype(str), athletes) and np.array_equal(a2, athletes)
                cp.append(c1); cs.append(c2)
            comp[arm] = {"primary": np.mean(cp, 0), "secondary": np.mean(cs, 0)}
            qo["arms"][arm] = {"primary": float(np.mean(prim)), "primary_per_seed": prim, "mae_unrounded": float(np.mean(unr)),
                               "secondary": float(np.mean(sec)), "secondary_per_seed": sec,
                               "primary_per_variable": np.mean([metric.per_variable(y, r, ids, sd) for r in rp], 0).tolist(),
                               "secondary_per_variable": np.mean([F.rmse_per_variable(y, p, ids, sd) for p in preds], 0).tolist(),
                               "bias_share_unrounded": float(np.mean([S.bias_share(y, p, ids, sd)[0] for p in preds]))}
        for n, a, b in cons:
            for m in ("primary", "secondary"):
                diff = comp[a][m] - comp[b][m]
                perq[(n, m)][q] = {"athletes": athletes.tolist(), "athlete_delta": diff.tolist(),
                                   "delta": qo["arms"][a][m] - qo["arms"][b][m], "ci": S.ci(diff, mult)}
                qo["contrasts"][f"{n} [{m}]"] = {"delta": perq[(n, m)][q]["delta"], "ci": perq[(n, m)][q]["ci"]}
        res["quarters"][q] = qo
    confirm = cons[0][0]
    res["confirmatory_contrast"] = f"{confirm} [primary]"
    res["combined"] = {}
    for n, _, _ in cons:
        for m in ("primary", "secondary"):
            res["combined"][f"{n} [{m}]"] = S.combined(perq[(n, m)], confirmatory=(n == confirm and m == "primary"))
    res["representation_level"] = {}
    for n, _, _ in cons:
        p, s = res["combined"][f"{n} [primary]"], res["combined"][f"{n} [secondary]"]
        neg = p["combined_ci"][1] < 0 and s["combined_ci"][1] < 0
        pos = p["combined_ci"][0] > 0 and s["combined_ci"][0] > 0
        res["representation_level"][n] = "yes (favours first)" if neg else ("yes (favours second)" if pos else "no")
    c = res["combined"][res["confirmatory_contrast"]]
    res["beats_7day_median"] = c["label"] == "robust"
    res["incumbent_after_stage_RI"] = f"{NAME[star]} ({'V2-T14-MAE' if star == 'D2' else 'V2-T14'}, rounded)"
    mq = lambda f: float(np.mean([f(res["quarters"][q]) for q in QUARTERS]))  # noqa: E731
    res["mean_over_quarters"] = {arm: {k: mq(lambda o: o["arms"][arm][k]) for k in ("primary", "mae_unrounded", "secondary", "bias_share_unrounded")}
                                 | {"primary_per_seed": [mq(lambda o: o["arms"][arm]["primary_per_seed"][i]) for i in range(len(res["quarters"][QUARTERS[0]]["arms"][arm]["primary_per_seed"]))],
                                    "secondary_per_seed": [mq(lambda o: o["arms"][arm]["secondary_per_seed"][i]) for i in range(len(res["quarters"][QUARTERS[0]]["arms"][arm]["secondary_per_seed"]))],
                                    "primary_per_variable": np.mean([res["quarters"][q]["arms"][arm]["primary_per_variable"] for q in QUARTERS], 0).tolist(),
                                    "secondary_per_variable": np.mean([res["quarters"][q]["arms"][arm]["secondary_per_variable"] for q in QUARTERS], 0).tolist()}
                                 for arm in ARMS}
    return res


def report(res):
    sel, T = res["selection"], F.TARGETS
    star = sel["ri_star"]
    c = res["combined"][res["confirmatory_contrast"]]
    L = ["# Stage RI: incumbent re-selected under the rounded-MAE frame", "",
         f"Protocol `v2/protocols/RI.md` (sha256 `{res['protocol_sha256'][:16]}…`); frame of DECISIONS 19. Development data only "
         f"(≤ 2021-09-30). Guard denials: {res['guard_denied']}. Primary = equal-athlete standardized MAE of predictions rounded to "
         "valid answers (training-side grids; ties down); secondary = equal-athlete standardized RMSE of unrounded predictions. Seeds "
         f"scored separately and averaged. Configurations: 1 new (RI-D2 rounded); running total **{res['configurations']['cumulative_v2']}/"
         f"{res['configurations']['cap']}**. Nothing chosen on evaluation data.", "", "## Outcome", "",
         f"- **RI\\* = {NAME[star]}** (inner rounded gain of RI-D2 over RI-D0: {sel['gain_D2_over_D0']:+.5f}; margin 0.002).",
         f"- Confirmatory {res['confirmatory_contrast']}: mean Δ {c['mean_delta']:+.4f}, combined CI {ci_s(c['combined_ci'])}, "
         f"quarters favouring RI*: {c['quarters_favouring_first']}/4 → **{c['label']}**.",
         f"- The incumbent {'beats' if res['beats_7day_median'] else 'does **not** beat'} the 7-day median on the primary metric. "
         f"Representation-level (both metrics): **{res['representation_level'][res['confirmatory_contrast'].rsplit(' [', 1)[0]]}**.",
         f"- Incumbent after stage RI: **{res['incumbent_after_stage_RI']}**.", "",
         "## 1. Checks (§4): re-run readouts vs cached fits", "",
         f"- {sum(v['passed'] for v in res['precheck']['fits'].values())}/24 re-run readouts bit-identical to the cached evaluation "
         f"predictions with identical inner scores (max difference {max(v['max_abs_diff'] for v in res['precheck']['fits'].values()):.3g}).", "",
         "## 2. Selection on the inner slice (rounded MAE)", "", "| Candidate | " + " | ".join(QUARTERS) + " | mean |", "|---|" + "---:|" * 5]
    for cand in CANDS:
        L.append(f"| {NAME[cand]} | " + " | ".join(f6(x) for x in sel["inner_rounded_per_quarter"][cand]) + f" | {f6(sel['inner_rounded_mean'][cand])} |")
    L += ["", "## 3. Scores (mean over quarters; per quarter in results.json)", "",
          "| Arm | primary: rounded MAE | per seed | MAE unrounded | rounding effect | secondary: RMSE unrounded | per seed |",
          "|---|---:|---|---:|---:|---:|---|"]
    for arm in ARMS:
        m = res["mean_over_quarters"][arm]
        L.append(f"| {LABEL[arm]} | **{f6(m['primary'])}** | {', '.join(f6(x) for x in m['primary_per_seed'])} | {f6(m['mae_unrounded'])} | "
                 f"{m['primary'] - m['mae_unrounded']:+.4f} | {f6(m['secondary'])} | {', '.join(f6(x) for x in m['secondary_per_seed'])} |")
    L += ["", "Per quarter, primary (secondary):", "", "| Arm | " + " | ".join(QUARTERS) + " |", "|---|" + "---:|" * 4]
    for arm in ARMS:
        L.append(f"| {LABEL[arm]} | " + " | ".join(f"{f6(res['quarters'][q]['arms'][arm]['primary'])} ({f6(res['quarters'][q]['arms'][arm]['secondary'])})" for q in QUARTERS) + " |")
    L += ["", "## 4. Contrasts (Δ = first − second; negative favours the first)", "",
          "| Contrast | metric | " + " | ".join(QUARTERS) + " | mean Δ | combined 95% CI | quarters < 0 | label |", "|---|---|" + "---|" * 4 + "---:|---|---:|---|"]
    for key, cc in res["combined"].items():
        n, m = key.rsplit(" [", 1)
        cells = [f"{cc['per_quarter'][q]['delta']:+.4f} {ci_s(cc['per_quarter'][q]['ci'])}" for q in QUARTERS]
        L.append(f"| {n} | {m[:-1]} | " + " | ".join(cells) + f" | {cc['mean_delta']:+.4f} | {ci_s(cc['combined_ci'])} | {cc['quarters_favouring_first']}/4 | {cc['label']} |")
    L += ["", "Representation-level (CI excludes 0 in the same direction on both metrics):", ""]
    for n, v in res["representation_level"].items():
        L.append(f"- {n}: {v}")
    for key, title in (("primary_per_variable", "Per-target primary (rounded MAE / SD)"), ("secondary_per_variable", "Per-target secondary (RMSE / SD, unrounded)")):
        L += ["", f"## {'5' if key.startswith('primary') else '6'}. {title}, mean over quarters", "", "| Arm | " + " | ".join(T) + " |", "|---|" + "---:|" * 7]
        for arm in ARMS:
            L.append(f"| {LABEL[arm]} | " + " | ".join(f"{x:.4f}" for x in res["mean_over_quarters"][arm][key]) + " |")
    L += ["", "## 7. Athlete-bias share of MSE (unrounded predictions)", "", "| Arm | bias share |", "|---|---:|"]
    for arm in ARMS:
        L.append(f"| {LABEL[arm]} | {100 * res['mean_over_quarters'][arm]['bias_share_unrounded']:.2f}% |")
    L += ["", "## 8. Answer grids (training side; min, max, step, size)", "", "| Quarter | " + " | ".join(T) + " |", "|---|" + "---|" * 7]
    for q in QUARTERS:
        L.append(f"| {q} | " + " | ".join(f"{v[0]:g}–{v[1]:g} by {v[2]:.4g} ({v[3]})" for v in res["quarters"][q]["grids"].values()) + " |")
    return "\n".join(L) + "\n"


def main():
    if sys.argv[1] != "run":
        raise SystemExit("phase: run")
    WORK.mkdir(parents=True, exist_ok=True)
    RES.mkdir(parents=True, exist_ok=True)
    denied = run_pool([(q, c, s) for q in QUARTERS for c in CANDS for s in SEEDS], WORK)
    pre = precheck()
    (RES / "precheck.json").write_text(json.dumps(pre, indent=1), encoding="utf-8")
    log(f"checks: {sum(v['passed'] for v in pre['fits'].values())}/24 passed")
    if not pre["passed"] or denied:
        log("STOP: checks failed" if not pre["passed"] else "STOP: guard denials")
        return
    res = analyse(denied, pre)
    (RES / "results.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    (RES / "REPORT.md").write_text(report(res), encoding="utf-8")
    log(f"done: RI* = {res['selection']['ri_star']}; {res['confirmatory_contrast']}: {res['combined'][res['confirmatory_contrast']]['label']}")


if __name__ == "__main__":
    main()
