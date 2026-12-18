"""Stage D: readout / decoder on frozen V2-T14 encoders (protocol v2/protocols/D.md, amendments E1-E4).

1. Rebuild the 12 stage-T T-14 encoder pairs with the unchanged recipe; a capture hook stores the L4 readout inputs
   (git-ignored, v2/_work/d/latents). Checks (§5): every rebuilt fit equals the cached stage-T fit bit-for-bit, and D0
   (the incumbent readout) re-run on the stored latents reproduces those predictions bit-for-bit.
2. D1 (gated residual readout, MSE) and D2 (same, MAE) on the same latents, readout seed 0.
3. §6 selection, analysis and report. Only aggregates go to v2/results/d/.

Usage:  .venv-v2/bin/python -B -m v2.stage_d.run_d run        (resumable)
        .venv-v2/bin/python -B -m v2.stage_d.run_d smoke DIR  (mechanics only: 3 encoder epochs, 2020-Q4, seed 0)
"""
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np

import v2  # noqa: F401  (paths)
from v2.stage_t import run_t
from v2.stage_t.run_t import QUARTERS, SEEDS, ci_s, f6, fit_summary, fold_data, log, sha, window_ids

ROOT = run_t.ROOT
WORK = ROOT / "v2" / "_work" / "d"
RES = ROOT / "v2" / "results" / "d"
PROTOCOL = ROOT / "v2" / "protocols" / "D.md"
T_RESULTS = ROOT / "v2" / "results" / "t" / "results.json"
H = 14
LOSS = {"D1": "mse", "D2": "mae"}
NEW = ("D1", "D2")
ORDER = ("D0", "D1", "D2")
CHECK_KEYS = ("encoder_best_epoch", "encoder_epochs_run", "encoder_inner_probe", "readout_stop_epoch", "blend_weights",
              "inner_score", "inner_fit_score", "train_score", "encoder_history")
CAP, USED_BEFORE = 15, 8            # DECISIONS 14-16: 8 configurations scored before stage D
LATENT_KEYS = ("Z_fit", "y_fit", "ids_fit", "b_fit", "Z_eval", "y_eval", "ids_eval", "b_eval")
FIN_KEYS = ("Z_fit", "y_fit", "ids_fit", "b_fit", "Z_eval", "b_eval")


def code_hashes():
    files = [*sorted((ROOT / "v2" / "stage_d").glob("*.py")), *sorted((ROOT / "v2" / "stage_t").glob("*.py")),
             *sorted((ROOT / "v2" / "models").glob("*.py")), *sorted((ROOT / "v2" / "data").glob("*.py"))]
    return {str(f.relative_to(ROOT)): sha(f) for f in files}


def dump(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)), encoding="utf-8")


def enc_paths(out, q, s):
    base = Path(out) / "encoders" / q / f"T14_seed{s}"
    return base.with_suffix(".json"), base.with_suffix(".npz")


def latent_path(out, q, s):
    return Path(out) / "latents" / q / f"seed{s}.npz"


def readout_paths(out, q, arm, s):
    base = Path(out) / "readouts" / q / f"{arm}_seed{s}"
    return base.with_suffix(".json"), base.with_suffix(".npz")


def save_latents(path, sel, fin, sd):
    arrs = {f"sel_{k}": np.asarray(sel[k]) for k in LATENT_KEYS}
    arrs.update({f"fin_{k}": np.asarray(fin[k]) for k in FIN_KEYS})
    for k, v in arrs.items():
        if v.dtype == object:
            arrs[k] = v.astype(str)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, sd=np.asarray(sd, float), **arrs)


def load_latents(path):
    with np.load(path, allow_pickle=False) as z:
        sel = {k: z[f"sel_{k}"] for k in LATENT_KEYS}
        fin = {k: z[f"fin_{k}"] for k in FIN_KEYS}
        return sel, fin, z["sd"]


# ---------------------------------------------------------------- tasks (spawn workers)
def encoder_task(task):
    """Rebuild one stage-T T-14 fit with the unchanged recipe; store predictions, metadata and the readout inputs."""
    q, seed, out, smoke = task
    guard = run_t.setup(out)
    from confirmation import metric
    from v2.models import recipe
    jpath, npath = enc_paths(out, q, seed)
    lpath = latent_path(out, q, seed)
    if jpath.exists() and npath.exists() and lpath.exists():
        return q, "T14", seed, "cached", guard["denied"]
    t = time.time()
    fd = fold_data(q)
    sd = np.asarray(fd.scaler.wellness_scale, float)
    plog = lambda *a: log(f"[{q} T14 s{seed}]", *a)  # noqa: E731
    p, meta = recipe.fit_v1_final(fd, H, seed, max_epochs=3 if smoke else recipe.MAX_EPOCHS, log=plog, in_sample=True,
                                  capture=lambda sel, fin: save_latents(lpath, sel, fin, sd))
    if p.shape != (len(fd.eval), 7) or not np.isfinite(p).all():
        raise RuntimeError("bad predictions")
    meta = {"quarter": q, "history": H, "seed": seed, "smoke": smoke, "seconds": round(time.time() - t, 1),
            "eval_score": float(metric.score(fd.eval.y_raw, p, fd.eval.athlete_id.astype(str), sd)), **meta}
    npath.parent.mkdir(parents=True, exist_ok=True)
    np.savez(npath, prediction=p, window_id=window_ids(fd.eval))
    dump(jpath, meta)
    plog(f"done in {meta['seconds']}s (best epoch {meta['encoder_best_epoch']}, inner {meta['inner_score']:.5f})")
    return q, "T14", seed, "fitted", guard["denied"]


def readout_task(task):
    """D0 (incumbent readout, for the reuse check), D1 or D2 on the stored latents of one encoder fit."""
    q, arm, seed, out, smoke = task
    guard = run_t.setup(out)
    from v2.models import readout
    jpath, npath = readout_paths(out, q, arm, seed)
    if jpath.exists() and npath.exists():
        return q, arm, seed, "cached", guard["denied"]
    t = time.time()
    sel, fin, sd = load_latents(latent_path(out, q, seed))
    if arm == "D0":
        inner, hp, p = readout.mlp_blend_readout(sel, fin, sd, in_sample=True)
    else:
        inner, hp, p = readout.gated_readout(sel, fin, sd, loss=LOSS[arm])
    if not np.isfinite(p).all():
        raise RuntimeError("non-finite predictions")
    with np.load(enc_paths(out, q, seed)[1], allow_pickle=False) as z:
        wid = z["window_id"]
    meta = {"quarter": q, "arm": arm, "seed": seed, "readout_seed": 0, "loss": LOSS.get(arm), "smoke": smoke,
            "inner_score": inner, "seconds": round(time.time() - t, 1), "protocol_sha256": sha(PROTOCOL), **hp}
    npath.parent.mkdir(parents=True, exist_ok=True)
    np.savez(npath, prediction=p, window_id=wid)
    dump(jpath, meta)
    log(f"[{q} {arm} s{seed}] readout done in {meta['seconds']}s (stop {hp['stop_epoch']}, inner {inner:.5f})")
    return q, arm, seed, "fitted", guard["denied"]


def run_pool(fn, tasks, out, smoke):
    ctx = mp.get_context("spawn")
    denied = 0
    log(f"{len(tasks)} tasks ({fn.__name__})")
    with ctx.Pool(4) as pool:
        for q, arm, seed, status, den in pool.imap_unordered(fn, [(*t, str(out), smoke) for t in tasks]):
            denied = max(denied, den)
            log(f"{q} {arm} s{seed}: {status}")
    return denied


# ---------------------------------------------------------------- checks (§5)
def precheck(out=WORK):
    res = {"reference": "stage-T T-14 fit caches (v2/_work/t), all 4 quarters x 3 seeds", "fits": {}, "passed": True}
    for q in QUARTERS:
        for s in SEEDS:
            rj, rn = run_t.fit_paths(run_t.WORK, q, H, s)
            ref = json.loads(rj.read_text())
            with np.load(rn) as z:
                ref_p, ref_w = z["prediction"], z["window_id"]
            ej, en = enc_paths(out, q, s)
            m = json.loads(ej.read_text())
            with np.load(en) as z:
                p, w = z["prediction"], z["window_id"]
            dj, dn = readout_paths(out, q, "D0", s)
            md = json.loads(dj.read_text())
            with np.load(dn) as z:
                pd_ = z["prediction"]
            c = {"rebuilt_predictions_identical": bool(np.array_equal(p, ref_p) and np.array_equal(w, ref_w)),
                 "rebuilt_max_abs_diff": float(np.abs(p - ref_p).max()),
                 "rebuilt_fields_identical": {k: m[k] == ref[k] for k in CHECK_KEYS},
                 "D0_on_latents_identical": bool(np.array_equal(pd_, ref_p)),
                 "D0_on_latents_max_abs_diff": float(np.abs(pd_ - ref_p).max()),
                 "D0_selection_identical": {k: md[k] == ref[r] for k, r in
                                            (("stop_epoch", "readout_stop_epoch"), ("blend_weights", "blend_weights"),
                                             ("inner_score", "inner_score"), ("inner_fit_score", "inner_fit_score"),
                                             ("train_score", "train_score"))}}
            c["passed"] = (c["rebuilt_predictions_identical"] and all(c["rebuilt_fields_identical"].values())
                           and c["D0_on_latents_identical"] and all(c["D0_selection_identical"].values()))
            res["fits"][f"{q} s{s}"] = c
            res["passed"] &= c["passed"]
    return res


# ---------------------------------------------------------------- analysis
ARMS = ("D0", "D1", "D2", "v1_final", "r7")
LABEL = {"D0": "D0 = V2-T14 (incumbent: MLP + post-hoc blend)", "D1": "D1 gated residual, MSE", "D2": "D2 gated residual, MAE",
         "v1_final": "V1 final (R0)", "r7": "7-day mean"}
CONTRASTS = ([(f"{a} - V2-T14", a, "D0") for a in NEW] + [("D2 - D1", "D2", "D1")] +
             [(f"{a} - V1 final", a, "v1_final") for a in NEW] + [(f"{a} - 7-day mean", a, "r7") for a in NEW])
RULES = run_t.RULES


def load(q, arm, fd):
    if arm == "D0":
        return run_t.load_arm(q, "T14", fd)
    if arm in ("v1_final", "r7"):
        return run_t.load_arm(q, arm, fd)
    ids = window_ids(fd.eval)
    preds, metas = [], []
    for s in SEEDS:
        jp, npz = readout_paths(WORK, q, arm, s)
        with np.load(npz, allow_pickle=False) as z:
            if not np.array_equal(z["window_id"], ids):
                raise RuntimeError(f"STOP: {q} {arm} s{s}: evaluation keys differ")
            preds.append(z["prediction"])
        metas.append(json.loads(jp.read_text()))
    return preds, metas


def decide(inner_mean):
    """§6: order D0 -> D1 -> D2, margin 0.002; a non-D0 winner must also beat V2-T14 (= D0) by 0.002."""
    from v2.stage_t import stats as S
    d_star, steps = S.choose_sequential(ORDER, inner_mean)
    gain = inner_mean["D0"] - inner_mean[d_star]
    if d_star == "D0":
        return d_star, steps, gain, "null: D* = D0; no confirmatory test; V2-T14 remains incumbent", None
    if gain < S.MARGIN - 1e-12:          # implied by the sequential rule because D0 = V2-T14; checked anyway
        return d_star, steps, gain, f"null: D* = {d_star} does not beat V2-T14 by >= {S.MARGIN}", None
    return d_star, steps, gain, f"D* = {d_star} (gain over V2-T14 {gain:+.5f}); {d_star} - V2-T14 is confirmatory", f"{d_star} - V2-T14"


def readout_summary(m):
    return {k: m[k] for k in ("stop_epoch", "alpha_selection", "alpha_final", "inner_score", "seconds", "inner_curve",
                              "alpha_curve_selection", "alpha_curve_final")}


def analyse(denied, pre):
    from confirmation import metric
    from v2.stage_t import stats as S
    tres = json.loads(T_RESULTS.read_text())
    tname = {"D0": "T14", "v1_final": "v1_final", "r7": "r7"}
    out = {"protocol_sha256": sha(PROTOCOL), "code_sha256": code_hashes(), "guard_denied": denied, "precheck": pre,
           "parameter_counts": {"D0": 73351 + 0, "D1": 73351 + 7, "D2": 73351 + 7,
                                "note": "encoder 73,351 online parameters (frozen in stage D); D1/D2 add 7 gate parameters s_k; readout MLP 64->32->7 (2,311) in every arm"},
           "configurations": {"stage_D_arms_scored": 3, "stage_D_new": 2, "cumulative_v2": USED_BEFORE + 2, "cap": CAP},
           "quarters": {}}
    perq = {name: {} for name, _, _ in CONTRASTS}
    inner = {a: [] for a in ORDER}
    for q in QUARTERS:
        fd = fold_data(q)
        y, ids, sd = fd.eval.y_raw, fd.eval.athlete_id.astype(str), np.asarray(fd.scaler.wellness_scale, float)
        base = np.asarray(fd.eval.baseline_raw, float)
        athletes = np.unique(ids)
        mult = S.multiplicities(len(athletes))
        qo = {"counts": {"train_windows": len(fd.train), "inner_fit": int(fd.inner_fit.sum()), "inner_slice": int(fd.inner_slice.sum()),
                         "eval_windows": len(ids), "eval_athletes": len(athletes)},
              "arms": {}, "contrasts": {}, "swing": {}, "fits": {}, "bias": {}, "dispersion": {}}
        thr = S.tercile_thresholds(fd.train.y_raw, fd.train.baseline_raw, sd)
        labels = {"sd_rule": S.sd_rule(y, base, sd), "tercile_rule": S.tercile_rule(y, base, sd, thr)}
        labels["v1_window_rule"], _ = S.v1_window_rule(y, base, sd)
        comp = {}
        for arm in ARMS:
            preds, metas = load(q, arm, fd)
            per_seed = [float(metric.score(y, p, ids, sd)) for p in preds]
            if arm in tname and per_seed != tres["quarters"][q]["arms"][tname[arm]]["per_seed"]:
                raise RuntimeError(f"STOP: {q} {arm}: reused scores do not reproduce stage T")
            cs = []
            for p in preds:
                a, cc = metric.athlete_composites(y, p, ids, sd)
                assert np.array_equal(np.asarray(a).astype(str), athletes)
                cs.append(cc)
            comp[arm] = np.mean(cs, 0)
            qo["arms"][arm] = {"score": float(np.mean(per_seed)), "per_seed": per_seed,
                               "per_variable": np.mean([metric.per_variable(y, p, ids, sd) for p in preds], 0).tolist()}
            for rule, names in RULES.items():
                st = S.mean_bin_stats([S.bin_stats(y, p, ids, sd, labels[rule], len(names)) for p in preds])
                qo["swing"].setdefault(rule, {})[arm] = {n: v for n, v in zip(names, st)}
            bs_ = [S.bias_share(y, p, ids, sd) for p in preds]
            qo["bias"][arm] = {"bias_share_of_mse": float(np.mean([b[0] for b in bs_])),
                               "mae_after_oracle_debias": float(np.mean([b[1] for b in bs_]))}
            ds = [S.dispersion(y, p, ids) for p in preds]
            qo["dispersion"][arm] = [{k: float(np.mean([d[i][k] for d in ds])) for k in ds[0][i]} for i in range(7)]
            if arm == "D0":
                qo["fits"][arm] = [fit_summary(m) for m in metas]
            elif arm in NEW:
                qo["fits"][arm] = [readout_summary(m) for m in metas]
            if arm in ORDER:
                inner[arm].append(float(np.mean([m["inner_score"] for m in metas])))
        for name, a, b in CONTRASTS:
            diff = comp[a] - comp[b]
            perq[name][q] = {"athletes": athletes.tolist(), "athlete_delta": diff.tolist(),
                             "delta": qo["arms"][a]["score"] - qo["arms"][b]["score"], "ci": S.ci(diff, mult)}
            qo["contrasts"][name] = {"delta": perq[name][q]["delta"], "ci": perq[name][q]["ci"]}
        out["quarters"][q] = qo
    inner_mean = {a: float(np.mean(v)) for a, v in inner.items()}
    if abs(inner_mean["D0"] - tres["selection"]["inner_mean"]["14"]) > 1e-12:
        raise RuntimeError("STOP: V2-T14 inner score does not reproduce stage T")
    d_star, steps, gain, outcome, confirm = decide(inner_mean)
    out["selection"] = {"inner_per_quarter": inner, "inner_mean": inner_mean, "margin": S.MARGIN, "steps": steps,
                        "d_star": d_star, "gain_vs_T14": gain, "outcome": outcome}
    out["confirmatory_contrast"] = confirm
    out["combined"] = {name: S.combined(perq[name], confirmatory=(name == confirm)) for name, _, _ in CONTRASTS}
    out["promoted"] = bool(confirm and out["combined"][confirm]["label"] == "robust")
    out["incumbent_after_stage_D"] = f"V2-T14 with readout {d_star}" if out["promoted"] else "V2-T14"
    mq = lambda f: float(np.mean([f(out["quarters"][q]) for q in QUARTERS]))  # noqa: E731
    out["mean_over_quarters"] = {arm: {"score": mq(lambda o: o["arms"][arm]["score"]),
                                       "per_seed": [mq(lambda o: o["arms"][arm]["per_seed"][i]) for i in range(1 if arm == "r7" else 3)],
                                       "per_variable": np.mean([out["quarters"][q]["arms"][arm]["per_variable"] for q in QUARTERS], 0).tolist(),
                                       "bias_share_of_mse": mq(lambda o: o["bias"][arm]["bias_share_of_mse"]),
                                       "mae_after_oracle_debias": mq(lambda o: o["bias"][arm]["mae_after_oracle_debias"]),
                                       "dispersion": [{k: mq(lambda o: o["dispersion"][arm][i][k]) for k in out["quarters"][QUARTERS[0]]["dispersion"][arm][i]}
                                                      for i in range(7)]}
                                 for arm in ARMS}
    out["swing_mean_over_quarters"] = {
        rule: {arm: {n: {k: mq(lambda o: o["swing"][rule][arm][n][k]) for k in ("mae", "share_of_error", "share_of_cells")}
                     for n in names} for arm in ARMS} for rule, names in RULES.items()}
    # E3: alpha beside D0's blend weights
    out["alpha"] = {q: {"D0_blend_weight_seed0": out["quarters"][q]["fits"]["D0"][0]["blend_weights"],
                        **{a: {"final_seed0": out["quarters"][q]["fits"][a][0]["alpha_final"],
                               "selection_seed0": out["quarters"][q]["fits"][a][0]["alpha_selection"],
                               "final_mean_over_seeds": np.mean([f["alpha_final"] for f in out["quarters"][q]["fits"][a]], 0).tolist(),
                               "final_min_over_seeds": np.min([f["alpha_final"] for f in out["quarters"][q]["fits"][a]], 0).tolist(),
                               "final_max_over_seeds": np.max([f["alpha_final"] for f in out["quarters"][q]["fits"][a]], 0).tolist()}
                           for a in NEW}} for q in QUARTERS}
    return out


# ---------------------------------------------------------------- report
CURVE_EPOCHS = (1, 2, 3, 5, 10, 15, 20, 30, 40, 60, 80, 100)


def report(out):
    sel, cfg = out["selection"], out["configurations"]
    T = run_t.TARGETS
    L = ["# Stage D: readout / decoder on frozen V2-T14 encoders", "",
         f"Protocol `v2/protocols/D.md` with amendments E1–E4 (sha256 `{out['protocol_sha256'][:16]}…`). Development data only "
         f"(≤ 2021-09-30). Guard denials: {out['guard_denied']}. Equal-athlete standardized MAE, primary population, encoder seeds "
         f"0/1/2 scored separately and averaged; readout seed 0. All arms read the same L4 latents of the rebuilt T-14 encoders. "
         f"Configurations: {cfg['stage_D_arms_scored']} arms in stage D ({cfg['stage_D_new']} new; D0 = stage-T T-14); running total "
         f"**{cfg['cumulative_v2']}/{cfg['cap']}**. Nothing chosen on evaluation data.", "", "## Outcome", ""]
    if out["confirmatory_contrast"] is None:
        L.append(f"- **Stage D is null.** {sel['outcome']}. All evaluation contrasts below are descriptive.")
    else:
        c = out["combined"][out["confirmatory_contrast"]]
        L.append(f"- {sel['outcome']}. Confirmatory: mean Δ {c['mean_delta']:+.4f}, combined CI {ci_s(c['combined_ci'])}, "
                 f"quarters favouring {sel['d_star']}: {c['quarters_favouring_first']}/4 → **{c['label']}**.")
    L += [f"- Incumbent after stage D: **{out['incumbent_after_stage_D']}**.", "",
          "## 1. Checks (§5): rebuilt encoders and D0 on stored latents vs cached stage-T T-14 fits", "",
          "| Fit | rebuilt predictions identical | rebuilt fields identical | D0 on latents identical | max diff (rebuilt / D0) | pass |",
          "|---|---|---|---|---|---|"]
    for k, c in out["precheck"]["fits"].items():
        L.append(f"| {k} | {c['rebuilt_predictions_identical']} | {all(c['rebuilt_fields_identical'].values())} | "
                 f"{c['D0_on_latents_identical'] and all(c['D0_selection_identical'].values())} | "
                 f"{c['rebuilt_max_abs_diff']:.3g} / {c['D0_on_latents_max_abs_diff']:.3g} | {c['passed']} |")
    L += ["", "## 2. Selection on the inner slice (§6)", "",
          f"Inner score: seed mean per quarter, then mean over quarters. Move to a more complex arm only if lower by ≥ {sel['margin']}. "
          "D0 uses the inner slice for its stopping epoch and its blend weights; D1/D2 only for the stopping epoch.", "",
          "| Arm | " + " | ".join(QUARTERS) + " | mean |", "|---|" + "---:|" * 5]
    for a in ORDER:
        L.append(f"| {LABEL[a]} | " + " | ".join(f6(x) for x in sel["inner_per_quarter"][a]) + f" | {f6(sel['inner_mean'][a])} |")
    for s in sel["steps"]:
        L.append(f"- {s['candidate']} vs current {s['against']}: inner gain {s['inner_gain']:+.5f} → {'accepted' if s['accepted'] else 'rejected'}")
    L += [f"- **D\\* = {sel['d_star']}**. {sel['outcome']}.", "",
          "## 3. Evaluation scores", "", "| Arm | " + " | ".join(QUARTERS) + " | mean | per seed (mean over quarters) |",
          "|---|" + "---:|" * 5 + "---|"]
    for arm in ARMS:
        m = out["mean_over_quarters"][arm]
        L.append(f"| {LABEL[arm]} | " + " | ".join(f6(out['quarters'][q]['arms'][arm]['score']) for q in QUARTERS) +
                 f" | **{f6(m['score'])}** | {', '.join(f6(x) for x in m['per_seed'])} |")
    L += ["", "## 4. Contrasts (Δ = first − second; negative favours the first)", "",
          "| Contrast | " + " | ".join(QUARTERS) + " | mean Δ | combined 95% CI | quarters < 0 | label |", "|---|" + "---|" * 4 + "---:|---|---:|---|"]
    for name, _, _ in CONTRASTS:
        c = out["combined"][name]
        cells = [f"{c['per_quarter'][q]['delta']:+.4f} {ci_s(c['per_quarter'][q]['ci'])}" for q in QUARTERS]
        L.append(f"| {name} | " + " | ".join(cells) + f" | {c['mean_delta']:+.4f} | {ci_s(c['combined_ci'])} | {c['quarters_favouring_first']}/4 | {c['label']} |")
    L += ["", "## 5. Learned gate α_k vs D0's post-hoc blend (E3)", "",
          "D0's forecast is (1 − w_k)·MLP + w_k·b, so its equivalent gate is α = 1 − w_k. Seed 0, final readouts.", ""]
    for q in QUARTERS:
        a = out["alpha"][q]
        w = np.asarray(a["D0_blend_weight_seed0"], float)
        L += [f"**{q}**", "", "| | " + " | ".join(T) + " |", "|---|" + "---:|" * 7,
              "| D0 blend weight w | " + " | ".join(f"{x:.1f}" for x in w) + " |",
              "| D0 equivalent α = 1 − w | " + " | ".join(f"{1 - x:.1f}" for x in w) + " |"]
        for arm in NEW:
            L.append(f"| {arm} α (final, seed 0) | " + " | ".join(f"{x:.3f}" for x in a[arm]["final_seed0"]) + " |")
            L.append(f"| {arm} α (selection, seed 0) | " + " | ".join(f"{x:.3f}" for x in a[arm]["selection_seed0"]) + " |")
        L.append("")
    L += ["Final α, mean over seeds and quarters [min, max over seeds and quarters]:", "", "| Arm | " + " | ".join(T) + " |", "|---|" + "---:|" * 7]
    for arm in NEW:
        mean = np.mean([out["alpha"][q][arm]["final_mean_over_seeds"] for q in QUARTERS], 0)
        lo = np.min([out["alpha"][q][arm]["final_min_over_seeds"] for q in QUARTERS], 0)
        hi = np.max([out["alpha"][q][arm]["final_max_over_seeds"] for q in QUARTERS], 0)
        L.append(f"| {arm} | " + " | ".join(f"{m:.3f} [{l:.2f}, {h:.2f}]" for m, l, h in zip(mean, lo, hi)) + " |")
    w_all = np.mean([[1 - x for x in f["blend_weights"]] for q in QUARTERS for f in out["quarters"][q]["fits"]["D0"]], 0)
    L.append("| D0 equivalent 1 − w (mean) | " + " | ".join(f"{x:.3f}" for x in w_all) + " |")
    L += ["", "**α learning curves (seed 0; α per target at selected epochs).**", ""]
    for q in QUARTERS:
        for arm in NEW:
            f0 = out["quarters"][q]["fits"][arm][0]
            for kind in ("selection", "final"):
                cur = f0[f"alpha_curve_{kind}"]
                eps = [e for e in CURVE_EPOCHS if e <= len(cur)] + ([len(cur)] if len(cur) not in CURVE_EPOCHS else [])
                L.append(f"- {q} {arm} {kind} ({len(cur)} epochs): " + "; ".join(
                    f"e{e} [" + ", ".join(f"{x:.2f}" for x in cur[e - 1]) + "]" for e in eps))
    L += ["", f"Target order in brackets: {', '.join(T)}.", "",
          "## 6. Per-target MAE / SD (mean over quarters)", "", "| Arm | " + " | ".join(T) + " |", "|---|" + "---:|" * 7]
    for arm in ARMS:
        L.append(f"| {LABEL[arm]} | " + " | ".join(f"{x:.4f}" for x in out["mean_over_quarters"][arm]["per_variable"]) + " |")
    L += ["", "Per quarter, stress and mood (seed means):", "", "| Arm | " + " | ".join(f"{q} stress | {q} mood" for q in QUARTERS) + " |",
          "|---|" + "---:|---:|" * 4]
    for arm in ARMS:
        L.append(f"| {LABEL[arm]} | " + " | ".join(f"{out['quarters'][q]['arms'][arm]['per_variable'][4]:.4f} | "
                                                   f"{out['quarters'][q]['arms'][arm]['per_variable'][6]:.4f}" for q in QUARTERS) + " |")
    L += ["", "## 7. Spread and athlete bias (diagnostics §4c, §4a; mean over seeds and quarters)", ""]
    for key, title in (("within_athlete_sd_ratio", "Within-athlete SD ratio, prediction / truth"), ("sd_ratio", "Overall SD ratio, prediction / truth"),
                       ("within_athlete_calibration_slope", "Within-athlete calibration slope (1 = calibrated)")):
        L += [f"**{title}**", "", "| Arm | " + " | ".join(T) + " |", "|---|" + "---:|" * 7]
        for arm in ARMS:
            L.append(f"| {LABEL[arm]} | " + " | ".join(f"{d[key]:.3f}" for d in out["mean_over_quarters"][arm]["dispersion"]) + " |")
        L.append("")
    L += ["| Arm | athlete-bias share of MSE | MAE after oracle per-athlete debias |", "|---|---:|---:|"]
    for arm in ARMS:
        m = out["mean_over_quarters"][arm]
        L.append(f"| {LABEL[arm]} | {100 * m['bias_share_of_mse']:.2f}% | {m['mae_after_oracle_debias']:.4f} |")
    L += ["", "## 8. Swing vs stable (mean over quarters; bin MAE and share of total error)", ""]
    desc = {"sd_rule": "Rule 1: |y − 7-day mean| ≥ 1 training SD", "tercile_rule": "Rule 2: per-target terciles, training-side thresholds",
            "v1_window_rule": "Rule 3: V1 diagnostic, window mean over targets, evaluation terciles"}
    for rule, bins in RULES.items():
        L += [f"**{desc[rule]}**", "", "| Arm | " + " | ".join(f"{n} MAE | {n} share" for n in bins) + " |", "|---|" + "---:|---:|" * len(bins)]
        for arm in ARMS:
            v = out["swing_mean_over_quarters"][rule][arm]
            L.append(f"| {LABEL[arm]} | " + " | ".join(f"{v[n]['mae']:.4f} | {100 * v[n]['share_of_error']:.1f}%" for n in bins) + " |")
        L.append("")
    L += ["## 9. Readout learning curves and selection record", "",
          "Inner-slice score per epoch of the selection readouts (seed mean over the epochs all seeds reached):", ""]
    for arm in NEW:
        for q in QUARTERS:
            curves = [f["inner_curve"] for f in out["quarters"][q]["fits"][arm]]
            n = min(len(c) for c in curves)
            L.append(f"- {arm} {q}: " + ", ".join(f"e{e} {np.mean([c[e - 1] for c in curves]):.4f}" for e in CURVE_EPOCHS if e <= n))
    L += ["", "| Arm | Quarter | stop epoch per seed | inner score per seed |", "|---|---|---|---|"]
    for arm in ORDER:
        for q in QUARTERS:
            fs = out["quarters"][q]["fits"][arm]
            stop = [f["readout_stop_epoch"] if arm == "D0" else f["stop_epoch"] for f in fs]
            L.append(f"| {arm} | {q} | {', '.join(map(str, stop))} | {', '.join(format(f['inner_score'], '.5f') for f in fs)} |")
    return "\n".join(L) + "\n"


# ---------------------------------------------------------------- main
def main():
    phase = sys.argv[1]
    if phase == "smoke":
        out = Path(sys.argv[2])
        denied = run_pool(encoder_task, [("2020-Q4", 0)], out, True)
        denied = max(denied, run_pool(readout_task, [("2020-Q4", a, 0) for a in ORDER], out, True))
        for a in ORDER:
            m = json.loads(readout_paths(out, "2020-Q4", a, 0)[0].read_text())
            log(f"smoke {a}: stop {m['stop_epoch']}, inner {m['inner_score']:.5f}, alpha {m.get('alpha_final')}")
        log(f"smoke done; guard denials {denied}")
        return
    if phase != "run":
        raise SystemExit("phase: run | smoke DIR")
    WORK.mkdir(parents=True, exist_ok=True)
    RES.mkdir(parents=True, exist_ok=True)
    log("rebuilding the 12 stage-T T-14 encoder fits with latent capture")
    denied = run_pool(encoder_task, [(q, s) for q in QUARTERS for s in SEEDS], WORK, False)
    denied = max(denied, run_pool(readout_task, [(q, "D0", s) for q in QUARTERS for s in SEEDS], WORK, False))
    pre = precheck()
    (RES / "precheck.json").write_text(json.dumps(pre, indent=1), encoding="utf-8")
    for k, c in pre["fits"].items():
        log(f"check {k}: passed {c['passed']} (max diff rebuilt {c['rebuilt_max_abs_diff']:.3g}, D0 {c['D0_on_latents_max_abs_diff']:.3g})")
    if not pre["passed"] or denied:
        log("STOP: checks failed" if not pre["passed"] else "STOP: guard denials")
        return
    log("checks passed; readouts D1, D2")
    denied = max(denied, run_pool(readout_task, [(q, a, s) for a in NEW for q in QUARTERS for s in SEEDS], WORK, False))
    if denied:
        log("STOP: guard denials")
        return
    out = analyse(denied, pre)
    (RES / "results.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    (RES / "REPORT.md").write_text(report(out), encoding="utf-8")
    log(f"done: D* = {out['selection']['d_star']}; {out['selection']['outcome']}; promoted = {out['promoted']}")


if __name__ == "__main__":
    main()
