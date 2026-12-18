"""Stage B: personal-baseline inputs on the incumbent V2-T14 (protocol v2/protocols/B.md, amendments C1-C3).

Checks (§4), before any new fit: B0 retrained, B1 frozen at zero and B2 frozen at zero must each equal the cached
stage-T T-14 fit (2020-Q4, seed 0) bit-for-bit. Then B1 (window baseline -> context) and B2 (clipped daily deviations ->
fused states, no bias), 4 quarters x 3 seeds each, and the analysis. B0 = V2-T14 = the stage-T T-14 fits (v2/_work/t).
Fit caches go to v2/_work/b/ (git-ignored); only aggregates go to v2/results/b/.

Usage:  .venv-v2/bin/python -B -m v2.stage_b.run_b run        (resumable)
        .venv-v2/bin/python -B -m v2.stage_b.run_b smoke DIR  (mechanics only: 3 encoder epochs, 2020-Q4, seed 0)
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
WORK = ROOT / "v2" / "_work" / "b"
RES = ROOT / "v2" / "results" / "b"
PROTOCOL = ROOT / "v2" / "protocols" / "B.md"
T_RESULTS = ROOT / "v2" / "results" / "t" / "results.json"
H = 14
BASELINE = {"B0": None, "B1": "window", "B2": "daily"}
NEW = ("B1", "B2")
ORDER = ("B0", "B1", "B2")
SEL_KEYS = ("encoder_best_epoch", "readout_stop_epoch", "blend_weights", "inner_score")
CAP, USED_BEFORE = 15, 6            # DECISIONS 14-15: 6 configurations scored before stage B
FEATURES = tuple(__import__("v2.data.calendar", fromlist=["VALUES"]).VALUES)


def code_hashes():
    files = [*sorted((ROOT / "v2" / "stage_b").glob("*.py")), *sorted((ROOT / "v2" / "stage_t").glob("*.py")),
             *sorted((ROOT / "v2" / "models").glob("*.py")), *sorted((ROOT / "v2" / "data").glob("*.py"))]
    return {str(f.relative_to(ROOT)): sha(f) for f in files}


# ---------------------------------------------------------------- analysis-only summaries computed in the worker
def inspect(arm, xev):
    """Projection norms of the final encoder's personal-baseline layer (descriptive)."""
    W = arm.pb_proj.weight.detach().numpy().astype(float)
    if arm.baseline == "window":
        cols = lambda idx: [b * 10 + i for b in range(3) for i in idx]  # noqa: E731
        out = {"blocks": {k: float(np.linalg.norm(W[:, v])) for k, v in
                          {"means": slice(0, 10), "sds": slice(10, 20), "counts": slice(20, 30)}.items()},
               "groups": {"training": float(np.linalg.norm(W[:, cols(range(3))])),
                          "wellness": float(np.linalg.norm(W[:, cols(range(3, 10))]))},
               "bias_norm": float(np.linalg.norm(arm.pb_proj.bias.detach().numpy()))}
    else:
        out = {"frobenius": float(np.linalg.norm(W)), "groups": {"training": float(np.linalg.norm(W[:, :3])),
                                                                "wellness": float(np.linalg.norm(W[:, 3:]))},
               "per_feature": {f: float(np.linalg.norm(W[:, i])) for i, f in enumerate(FEATURES)}}
    return out


# ---------------------------------------------------------------- fitting
def fit_paths(out, q, arm, s, sub="fits"):
    base = Path(out) / sub / q / f"{arm}_seed{s}"
    return base.with_suffix(".json"), base.with_suffix(".npz")


def fit_task(task):
    q, arm, seed, out, smoke = task
    guard = run_t.setup(out)
    from confirmation import metric
    from v2.models import recipe
    frozen = arm.endswith("frozen")
    base_arm = arm.replace("frozen", "")
    sub = "precheck" if (frozen or arm == "B0") else "fits"
    jpath, npath = fit_paths(out, q, arm, seed, sub)
    if jpath.exists() and npath.exists():
        return q, arm, seed, "cached", guard["denied"]
    t = time.time()
    fd = fold_data(q)
    plog = lambda *a: log(f"[{q} {arm} s{seed}]", *a)  # noqa: E731
    bl = BASELINE[base_arm]
    p, meta = recipe.fit_v1_final(fd, H, seed, max_epochs=3 if smoke else recipe.MAX_EPOCHS, log=plog, in_sample=True,
                                  baseline=bl, freeze_baseline=frozen,
                                  inspect=inspect if (bl is not None and not frozen) else None)
    if p.shape != (len(fd.eval), 7) or not np.isfinite(p).all():
        raise RuntimeError("bad predictions")
    sd = np.asarray(fd.scaler.wellness_scale, float)
    meta = {"quarter": q, "arm": arm, "baseline": bl, "frozen": frozen, "history": H, "seed": seed,
            "eval_score": float(metric.score(fd.eval.y_raw, p, fd.eval.athlete_id.astype(str), sd)),
            "seconds": round(time.time() - t, 1), "smoke": smoke, "protocol_sha256": sha(PROTOCOL), **meta}
    jpath.parent.mkdir(parents=True, exist_ok=True)
    np.savez(npath, prediction=p, window_id=window_ids(fd.eval))
    jpath.write_text(json.dumps(meta, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)), encoding="utf-8")
    plog(f"done in {meta['seconds']}s (best epoch {meta['encoder_best_epoch']}, inner {meta['inner_score']:.5f})")
    return q, arm, seed, "fitted", guard["denied"]


def run_tasks(out, smoke, tasks):
    ctx = mp.get_context("spawn")
    denied = 0
    log(f"{len(tasks)} tasks")
    with ctx.Pool(4) as pool:
        for q, arm, seed, status, den in pool.imap_unordered(fit_task, [(*t, str(out), smoke) for t in tasks]):
            denied = max(denied, den)
            log(f"{q} {arm} s{seed}: {status}")
    return denied


PRECHECK = ("B0", "B1frozen", "B2frozen")


# ---------------------------------------------------------------- checks (§4)
def precheck():
    ref_j, ref_n = run_t.fit_paths(run_t.WORK, "2020-Q4", H, 0)
    ref = json.loads(ref_j.read_text())
    with np.load(ref_n) as z:
        ref_p, ref_w = z["prediction"], z["window_id"]
    out = {"reference": "stage-T T-14, 2020-Q4, seed 0", "checks": {}, "passed": True}
    for arm in PRECHECK:
        jp, npz = fit_paths(WORK, "2020-Q4", arm, 0, "precheck")
        m = json.loads(jp.read_text())
        with np.load(npz) as z:
            p, w = z["prediction"], z["window_id"]
        c = {"predictions_identical": bool(np.array_equal(p, ref_p) and np.array_equal(w, ref_w)),
             "max_abs_prediction_diff": float(np.abs(p - ref_p).max()),
             "selection_identical": {k: m[k] == ref[k] for k in SEL_KEYS},
             "encoder_history_identical": m["encoder_history"] == ref["encoder_history"]}
        c["passed"] = c["predictions_identical"] and all(c["selection_identical"].values()) and c["encoder_history_identical"]
        out["checks"][arm] = c
        out["passed"] &= c["passed"]
    return out


# ---------------------------------------------------------------- analysis
ARMS = ("B0", "B1", "B2", "v1_final", "r7")
LABEL = {"B0": "B0 = V2-T14 (incumbent)", "B1": "B1 window baseline → context", "B2": "B2 daily deviations → days",
         "v1_final": "V1 final (R0)", "r7": "7-day mean"}
CONTRASTS = ([(f"{a} - V2-T14", a, "B0") for a in NEW] + [("B2 - B1", "B2", "B1")] +
             [(f"{a} - V1 final", a, "v1_final") for a in NEW] + [(f"{a} - 7-day mean", a, "r7") for a in NEW])
RULES = run_t.RULES


def load(q, arm, fd):
    if arm == "B0":
        return run_t.load_arm(q, "T14", fd)
    if arm in ("v1_final", "r7"):
        return run_t.load_arm(q, arm, fd)
    ids = window_ids(fd.eval)
    preds, metas = [], []
    for s in SEEDS:
        jp, npz = fit_paths(WORK, q, arm, s)
        with np.load(npz, allow_pickle=False) as z:
            if not np.array_equal(z["window_id"], ids):
                raise RuntimeError(f"STOP: {q} {arm} s{s}: evaluation keys differ")
            preds.append(z["prediction"])
        metas.append(json.loads(jp.read_text()))
    return preds, metas


def decide(inner_mean):
    """§5: order B0 -> B1 -> B2, margin 0.002; a non-B0 winner must also beat V2-T14 (= B0) by 0.002."""
    from v2.stage_t import stats as S
    b_star, steps = S.choose_sequential(ORDER, inner_mean)
    gain = inner_mean["B0"] - inner_mean[b_star]
    if b_star == "B0":
        return b_star, steps, gain, "null: B* = B0; no confirmatory test; V2-T14 remains incumbent", None
    if gain < S.MARGIN - 1e-12:          # implied by the sequential rule because B0 = V2-T14; checked anyway
        return b_star, steps, gain, f"null: B* = {b_star} does not beat V2-T14 by >= {S.MARGIN}", None
    return b_star, steps, gain, f"B* = {b_star} (gain over V2-T14 {gain:+.5f}); {b_star} - V2-T14 is confirmatory", f"{b_star} - V2-T14"


def input_description(fd):
    """Fallback shares (eval windows) and |pb_dev| on observed days (training side, H = 14), with the clip share."""
    ev, tr = fd.eval, fd.train.last(H)
    obs = np.concatenate([tr.train_mask, tr.well_mask], -1) > 0
    dev = np.abs(tr.pb_dev[obs])
    return {"eval_windows_with_any_fallback": float(ev.pb_fallback.any(1).mean()), "eval_feature_fallback_share": float(ev.pb_fallback.mean()),
            "train_abs_dev_median": float(np.median(dev)), "train_abs_dev_p99": float(np.percentile(dev, 99)),
            "train_abs_dev_max": float(dev.max()), "train_share_clipped": float((dev > 5).mean()),
            "eval_share_clipped": float((np.abs(ev.last(H).pb_dev[np.concatenate([ev.last(H).train_mask, ev.last(H).well_mask], -1) > 0]) > 5).mean())}


def analyse(denied, pre):
    from confirmation import metric
    from v2.models import v1_front
    from v2.stage_t import stats as S
    tres = json.loads(T_RESULTS.read_text())
    tname = {"B0": "T14", "v1_final": "v1_final", "r7": "r7"}
    out = {"protocol_sha256": sha(PROTOCOL), "code_sha256": code_hashes(), "guard_denied": denied, "precheck": pre,
           "parameter_counts": {a: v1_front.parameter_counts("final", BASELINE[a])["online_trainable"] for a in ORDER},
           "configurations": {"stage_B_arms_scored": 3, "stage_B_new": 2, "cumulative_v2": USED_BEFORE + 2, "cap": CAP},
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
              "inputs": input_description(fd), "arms": {}, "contrasts": {}, "swing": {}, "fits": {}, "bias": {}, "dispersion": {},
              "projection": {}}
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
            if arm in ORDER:
                qo["fits"][arm] = [fit_summary(m) for m in metas]
                inner[arm].append(float(np.mean([m["inner_score"] for m in metas])))
            if arm in NEW:
                qo["projection"][arm] = [m["inspect"] for m in metas]
        for name, a, b in CONTRASTS:
            diff = comp[a] - comp[b]
            perq[name][q] = {"athletes": athletes.tolist(), "athlete_delta": diff.tolist(),
                             "delta": qo["arms"][a]["score"] - qo["arms"][b]["score"], "ci": S.ci(diff, mult)}
            qo["contrasts"][name] = {"delta": perq[name][q]["delta"], "ci": perq[name][q]["ci"]}
        out["quarters"][q] = qo
    inner_mean = {a: float(np.mean(v)) for a, v in inner.items()}
    if abs(inner_mean["B0"] - tres["selection"]["inner_mean"]["14"]) > 1e-12:
        raise RuntimeError("STOP: V2-T14 inner score does not reproduce stage T")
    b_star, steps, gain, outcome, confirm = decide(inner_mean)
    out["selection"] = {"inner_per_quarter": inner, "inner_mean": inner_mean, "margin": S.MARGIN, "steps": steps,
                        "b_star": b_star, "gain_vs_T14": gain, "outcome": outcome}
    out["confirmatory_contrast"] = confirm
    out["combined"] = {name: S.combined(perq[name], confirmatory=(name == confirm)) for name, _, _ in CONTRASTS}
    out["promoted"] = bool(confirm and out["combined"][confirm]["label"] == "robust")
    out["incumbent_after_stage_B"] = f"{b_star} (V2-T14 + {BASELINE[b_star]} baseline)" if out["promoted"] else "V2-T14"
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
    return out


# ---------------------------------------------------------------- report
def report(out):
    sel, cfg = out["selection"], out["configurations"]
    L = ["# Stage B: personal-baseline inputs on V2-T14", "",
         f"Protocol `v2/protocols/B.md` with amendments C1–C3 (sha256 `{out['protocol_sha256'][:16]}…`). Development data only "
         f"(≤ 2021-09-30). Guard denials: {out['guard_denied']}. Equal-athlete standardized MAE, primary population, seeds 0/1/2 "
         f"scored separately and averaged. Configurations: {cfg['stage_B_arms_scored']} arms in stage B ({cfg['stage_B_new']} new; "
         f"B0 = stage-T T-14); running total **{cfg['cumulative_v2']}/{cfg['cap']}**. Nothing chosen on evaluation data.", "",
         "## Outcome", ""]
    if out["confirmatory_contrast"] is None:
        L.append(f"- **Stage B is null.** {sel['outcome']}. All evaluation contrasts below are descriptive.")
    else:
        c = out["combined"][out["confirmatory_contrast"]]
        L.append(f"- {sel['outcome']}. Confirmatory: mean Δ {c['mean_delta']:+.4f}, combined CI {ci_s(c['combined_ci'])}, "
                 f"quarters favouring {sel['b_star']}: {c['quarters_favouring_first']}/4 → **{c['label']}**.")
    L += [f"- Incumbent after stage B: **{out['incumbent_after_stage_B']}**.", "",
          "## 1. Checks (§4): reference = cached stage-T T-14 fit, 2020-Q4, seed 0", "",
          "| Fit | predictions identical | max prediction diff | selection identical | encoder history identical | pass |",
          "|---|---|---:|---|---|---|"]
    names = {"B0": "B0 retrained", "B1frozen": "B1, projection frozen at 0", "B2frozen": "B2, projection frozen at 0"}
    for k, c in out["precheck"]["checks"].items():
        L.append(f"| {names[k]} | {c['predictions_identical']} | {c['max_abs_prediction_diff']:.3g} | "
                 f"{all(c['selection_identical'].values())} | {c['encoder_history_identical']} | {c['passed']} |")
    L += ["", "## 2. Selection on the inner slice (§5)", "",
          f"Inner score: seed mean per quarter, then mean over quarters. Move to a more complex arm only if lower by ≥ {sel['margin']}.", "",
          "| Arm | " + " | ".join(QUARTERS) + " | mean |", "|---|" + "---:|" * 5]
    for a in ORDER:
        L.append(f"| {LABEL[a]} | " + " | ".join(f6(x) for x in sel["inner_per_quarter"][a]) + f" | {f6(sel['inner_mean'][a])} |")
    for s in sel["steps"]:
        L.append(f"- {s['candidate']} vs current {s['against']}: inner gain {s['inner_gain']:+.5f} → {'accepted' if s['accepted'] else 'rejected'}")
    L += [f"- **B\\* = {sel['b_star']}**. {sel['outcome']}.", "",
          "## 3. Evaluation scores", "", "| Arm | params | " + " | ".join(QUARTERS) + " | mean | per seed (mean over quarters) |",
          "|---|---:|" + "---:|" * 5 + "---|"]
    pc = dict(out["parameter_counts"], v1_final=73351)
    for arm in ARMS:
        m = out["mean_over_quarters"][arm]
        p = f"{pc[arm]:,}" if arm in pc else "–"
        L.append(f"| {LABEL[arm]} | {p} | " + " | ".join(f6(out['quarters'][q]['arms'][arm]['score']) for q in QUARTERS) +
                 f" | **{f6(m['score'])}** | {', '.join(f6(x) for x in m['per_seed'])} |")
    L += ["", "## 4. Contrasts (Δ = first − second; negative favours the first)", "",
          "| Contrast | " + " | ".join(QUARTERS) + " | mean Δ | combined 95% CI | quarters < 0 | label |", "|---|" + "---|" * 4 + "---:|---|---:|---|"]
    for name, _, _ in CONTRASTS:
        c = out["combined"][name]
        cells = [f"{c['per_quarter'][q]['delta']:+.4f} {ci_s(c['per_quarter'][q]['ci'])}" for q in QUARTERS]
        L.append(f"| {name} | " + " | ".join(cells) + f" | {c['mean_delta']:+.4f} | {ci_s(c['combined_ci'])} | {c['quarters_favouring_first']}/4 | {c['label']} |")
    L += ["", "## 5. Per-target MAE / SD (mean over quarters)", "", "| Arm | " + " | ".join(run_t.TARGETS) + " |", "|---|" + "---:|" * 7]
    for arm in ARMS:
        L.append(f"| {LABEL[arm]} | " + " | ".join(f"{x:.4f}" for x in out["mean_over_quarters"][arm]["per_variable"]) + " |")
    L += ["", "## 6. Athlete bias and spread (diagnostics §4a, §4c; mean over seeds and quarters)", "",
          "| Arm | athlete-bias share of MSE | MAE after oracle per-athlete debias |", "|---|---:|---:|"]
    for arm in ARMS:
        m = out["mean_over_quarters"][arm]
        L.append(f"| {LABEL[arm]} | {100 * m['bias_share_of_mse']:.2f}% | {m['mae_after_oracle_debias']:.4f} |")
    for key, title in (("sd_ratio", "Overall SD ratio, prediction / truth"), ("within_athlete_sd_ratio", "Within-athlete SD ratio, prediction / truth"),
                       ("within_athlete_calibration_slope", "Within-athlete calibration slope (1 = calibrated)")):
        L += ["", f"**{title}**", "", "| Arm | " + " | ".join(run_t.TARGETS) + " |", "|---|" + "---:|" * 7]
        for arm in ARMS:
            L.append(f"| {LABEL[arm]} | " + " | ".join(f"{d[key]:.3f}" for d in out["mean_over_quarters"][arm]["dispersion"]) + " |")
    L += ["", "## 7. Swing vs stable (mean over quarters; bin MAE and share of total error)", ""]
    desc = {"sd_rule": "Rule 1: |y − 7-day mean| ≥ 1 training SD", "tercile_rule": "Rule 2: per-target terciles, training-side thresholds",
            "v1_window_rule": "Rule 3: V1 diagnostic, window mean over targets, evaluation terciles"}
    for rule, bins in RULES.items():
        L += [f"**{desc[rule]}**", "", "| Arm | " + " | ".join(f"{n} MAE | {n} share" for n in bins) + " |", "|---|" + "---:|---:|" * len(bins)]
        for arm in ARMS:
            v = out["swing_mean_over_quarters"][rule][arm]
            L.append(f"| {LABEL[arm]} | " + " | ".join(f"{v[n]['mae']:.4f} | {100 * v[n]['share_of_error']:.1f}%" for n in bins) + " |")
        L.append("")
    L += ["## 8. Train–inner gap and learning curves (seed means)", "",
          "| Arm | Quarter | inner-fit (in-sample) | inner slice | gap | training side (final) | best epoch per seed | epochs run | readout stop |",
          "|---|---|---:|---:|---:|---:|---|---|---|"]
    for arm in ORDER:
        for q in QUARTERS:
            fs = out["quarters"][q]["fits"][arm]
            mean = lambda k: np.mean([x[k] for x in fs])  # noqa: E731
            L.append(f"| {LABEL[arm]} | {q} | {mean('inner_fit_score'):.4f} | {mean('inner_score'):.4f} | {mean('train_inner_gap'):+.4f} | "
                     f"{mean('train_score'):.4f} | {', '.join(str(x['encoder_best_epoch']) for x in fs)} | "
                     f"{', '.join(str(x['encoder_epochs_run']) for x in fs)} | {', '.join(str(x['readout_stop_epoch']) for x in fs)} |")
    L += ["", "Inner-slice Ridge-probe curves (selection runs, seed mean over epochs all seeds reached):", ""]
    for arm in ORDER:
        for q in QUARTERS:
            curves = [x["learning_curve"]["inner_probe"] for x in out["quarters"][q]["fits"][arm]]
            common = sorted(set.intersection(*[set(c) for c in curves]), key=int)
            L.append(f"- {arm} {q}: " + ", ".join(f"e{e} {np.mean([c[e] for c in curves]):.4f}" for e in common))
    L += ["", "## 9. Projection summaries (final encoders; mean over seeds and quarters; descriptive)", ""]
    pr = lambda arm, f: np.mean([f(x) for q in QUARTERS for x in out["quarters"][q]["projection"][arm]])  # noqa: E731
    L += ["| B1 block / group | Frobenius norm |", "|---|---:|"]
    for k in ("means", "sds", "counts"):
        L.append(f"| {k} | {pr('B1', lambda x: x['blocks'][k]):.4f} |")
    for k in ("training", "wellness"):
        L.append(f"| {k} features | {pr('B1', lambda x: x['groups'][k]):.4f} |")
    L.append(f"| bias | {pr('B1', lambda x: x['bias_norm']):.4f} |")
    L += ["", "| B2 feature | column norm |", "|---|---:|"]
    for f in FEATURES:
        L.append(f"| {f} | {pr('B2', lambda x: x['per_feature'][f]):.4f} |")
    L.append(f"| all (Frobenius) | {pr('B2', lambda x: x['frobenius']):.4f} |")
    L += ["", "## 10. Inputs and counts", "",
          "| Quarter | Train windows | Eval windows | Eval athletes | eval windows with any fallback | eval feature fallback share | train |dev| median / p99 / max | clipped (train / eval) |",
          "|---|---:|---:|---:|---:|---:|---|---|"]
    for q in QUARTERS:
        c, i = out["quarters"][q]["counts"], out["quarters"][q]["inputs"]
        L.append(f"| {q} | {c['train_windows']} | {c['eval_windows']} | {c['eval_athletes']} | {100 * i['eval_windows_with_any_fallback']:.1f}% | "
                 f"{100 * i['eval_feature_fallback_share']:.1f}% | {i['train_abs_dev_median']:.2f} / {i['train_abs_dev_p99']:.2f} / {i['train_abs_dev_max']:.2f} | "
                 f"{100 * i['train_share_clipped']:.3f}% / {100 * i['eval_share_clipped']:.3f}% |")
    L += ["", "## 11. Selection record (new fits)", ""]
    for arm in NEW:
        for q in QUARTERS:
            for s, x in zip(SEEDS, out["quarters"][q]["fits"][arm]):
                L.append(f"- {arm} {q} s{s}: encoder epoch {x['encoder_best_epoch']} (run {x['encoder_epochs_run']}), readout stop "
                         f"{x['readout_stop_epoch']}, blend {x['blend_weights']}, inner {x['inner_score']:.5f}, {x['seconds']}s")
    return "\n".join(L) + "\n"


# ---------------------------------------------------------------- main
def main():
    phase = sys.argv[1]
    if phase == "smoke":
        out = Path(sys.argv[2])
        denied = run_tasks(out, True, [("2020-Q4", a, 0) for a in ("B1", "B2", "B1frozen", "B2frozen")])
        log(f"smoke done; guard denials {denied}")
        return
    if phase != "run":
        raise SystemExit("phase: run | smoke DIR")
    WORK.mkdir(parents=True, exist_ok=True)
    RES.mkdir(parents=True, exist_ok=True)
    log("checks: B0 retrained, B1 and B2 frozen at zero vs cached T-14 (2020-Q4, seed 0)")
    denied = run_tasks(WORK, False, [("2020-Q4", a, 0) for a in PRECHECK])
    pre = precheck()
    (RES / "precheck.json").write_text(json.dumps(pre, indent=1), encoding="utf-8")
    for k, c in pre["checks"].items():
        log(f"check {k}: passed {c['passed']} (max prediction diff {c['max_abs_prediction_diff']:.3g})")
    if not pre["passed"] or denied:
        log("STOP: checks failed" if not pre["passed"] else "STOP: guard denials")
        return
    log("checks passed; new fits B1, B2")
    denied = max(denied, run_tasks(WORK, False, [(q, a, s) for a in NEW for q in QUARTERS for s in SEEDS]))
    if denied:
        log("STOP: guard denials")
        return
    out = analyse(denied, pre)
    (RES / "results.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    (RES / "REPORT.md").write_text(report(out), encoding="utf-8")
    log(f"done: B* = {out['selection']['b_star']}; {out['selection']['outcome']}; promoted = {out['promoted']}")


if __name__ == "__main__":
    main()
