"""Stage A: aggregation of the 28-day history (protocol v2/protocols/A.md, amendments B1-B4).

Pre-check (§4, B3), before any new fit: (a) A0 (2020-Q4, seed 0) retrained through this runner must equal the cached
stage-T T-28 fit bit-for-bit; (b) A1 with its projection frozen at zero must equal it too. Then A1, A2, A3 (4 quarters x
3 seeds) and the analysis. A0 = the stage-T T-28 fits, V2-T14 = the stage-T T-14 fits (v2/_work/t), V1 final = R0.
Fit caches go to v2/_work/a/ (git-ignored); only aggregates go to v2/results/a/.

Usage:  .venv-v2/bin/python -B -m v2.stage_a.run_a run        (resumable)
        .venv-v2/bin/python -B -m v2.stage_a.run_a smoke DIR  (mechanics only: 3 encoder epochs, 2020-Q4, seed 0)
"""
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np

import v2  # noqa: F401  (paths)
from v2.stage_t import run_t
from v2.stage_t.run_t import QUARTERS, SEEDS, ci_s, f6, fit_summary, fold_data, log, nys_counts, sha, window_ids

ROOT = run_t.ROOT
WORK = ROOT / "v2" / "_work" / "a"
RES = ROOT / "v2" / "results" / "a"
PROTOCOL = ROOT / "v2" / "protocols" / "A.md"
T_RESULTS = ROOT / "v2" / "results" / "t" / "results.json"
H = 28
AGG = {"A0": "final", "A1": "means", "A2": "attention", "A3": "means+attention"}
NEW = ("A1", "A2", "A3")
ORDER = ("A0", "A1", "A2", "A3")
SEL_KEYS = ("encoder_best_epoch", "readout_stop_epoch", "blend_weights", "inner_score")
CAP, USED_BEFORE = 15, 3            # DECISIONS 14: T-7, T-14, T-28 scored before stage A


def code_hashes():
    files = [*sorted((ROOT / "v2" / "stage_a").glob("*.py")), *sorted((ROOT / "v2" / "stage_t").glob("*.py")),
             *sorted((ROOT / "v2" / "models").glob("*.py")), *sorted((ROOT / "v2" / "data").glob("*.py"))]
    return {str(f.relative_to(ROOT)): sha(f) for f in files}


# ---------------------------------------------------------------- analysis-only summaries computed in the worker
def inspect(arm, xev):
    """Attention-weight summary (A2, A3) and window-means projection block norms (A1, A3), final encoder, eval windows."""
    from v2.models import recipe, temporal
    agg = arm.aggregation
    att = agg if isinstance(agg, temporal.MultiScaleAttention) else getattr(agg, "attention", None)
    means = agg if isinstance(agg, temporal.WindowMeans) else getattr(agg, "means", None)
    out = {}
    if att is not None:
        att.record = []
        recipe.representations(arm, xev)
        W = np.concatenate([w.numpy() for w in att.record]).astype(float)     # [N, 4, T]
        att.record = None
        T = xev.shape[1]
        valid = xev[..., 26] < .5
        unobs = (xev[..., 20] < .5) & (xev[..., 21] < .5) & valid
        out["attention"] = {}
        for i, s in enumerate(temporal.SCALES):
            sl = slice(T - s, T)
            w, vm, um = W[:, i, sl], valid[:, sl], unobs[:, sl]
            n = vm.sum(1)
            with np.errstate(divide="ignore", invalid="ignore"):
                ent = -np.where(w > 0, w * np.log(w), 0).sum(1)
            multi = n > 1
            out["attention"][str(s)] = {
                "mean_weight_by_lag": w.mean(0)[::-1].tolist(),                # index 0 = u-1
                "normalised_entropy": float((ent[multi] / np.log(n[multi])).mean()),
                "weight_on_unobserved_days": float((w * um).sum(1).mean()),
                "unobserved_share_of_valid_days": float((um.sum(1) / np.maximum(n, 1)).mean())}
    if means is not None:
        Wp = means.proj.weight.detach().numpy().astype(float)
        blocks = {"m28": slice(0, 64), "m3-m28": slice(64, 128), "m7-m28": slice(128, 192), "m14-m28": slice(192, 256),
                  "fractions": slice(256, 260)}
        out["means_projection_norms"] = {k: float(np.linalg.norm(Wp[:, v])) for k, v in blocks.items()}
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
    frozen = arm == "A1frozen"
    sub = "precheck" if arm in ("A0", "A1frozen") else "fits"
    jpath, npath = fit_paths(out, q, arm, seed, sub)
    if jpath.exists() and npath.exists():
        return q, arm, seed, "cached", guard["denied"]
    t = time.time()
    fd = fold_data(q)
    plog = lambda *a: log(f"[{q} {arm} s{seed}]", *a)  # noqa: E731
    agg = "means" if frozen else AGG[arm]
    p, meta = recipe.fit_v1_final(fd, H, seed, aggregation=agg, max_epochs=3 if smoke else recipe.MAX_EPOCHS, log=plog,
                                  in_sample=True, freeze_aggregation=frozen,
                                  inspect=None if arm in ("A0", "A1frozen") else inspect)
    if p.shape != (len(fd.eval), 7) or not np.isfinite(p).all():
        raise RuntimeError("bad predictions")
    sd = np.asarray(fd.scaler.wellness_scale, float)
    meta = {"quarter": q, "arm": arm, "aggregation": agg, "frozen": frozen, "history": H, "seed": seed,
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


# ---------------------------------------------------------------- pre-check (§4, B3)
def precheck():
    ref_j, ref_n = run_t.fit_paths(run_t.WORK, "2020-Q4", H, 0)
    ref = json.loads(ref_j.read_text())
    with np.load(ref_n) as z:
        ref_p, ref_w = z["prediction"], z["window_id"]
    out = {"reference": "stage-T T-28, 2020-Q4, seed 0", "checks": {}, "passed": True}
    for arm in ("A0", "A1frozen"):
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
ARMS = ("A0", "A1", "A2", "A3", "T14", "v1_final", "r7")
LABEL = {"A0": "A0 final state (T-28)", "A1": "A1 window means", "A2": "A2 attention", "A3": "A3 means + attention",
         "T14": "V2-T14 (incumbent)", "v1_final": "V1 final (R0)", "r7": "7-day mean"}
CONTRASTS = ([(f"{a} - V2-T14", a, "T14") for a in ORDER] + [(f"{a} - A0", a, "A0") for a in NEW] +
             [(f"{a} - V1 final", a, "v1_final") for a in ORDER] + [(f"{a} - 7-day mean", a, "r7") for a in ORDER])
RULES = run_t.RULES


def load(q, arm, fd):
    if arm == "A0":
        return run_t.load_arm(q, "T28", fd)
    if arm in ("T14", "v1_final", "r7"):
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


def summarise_inspect(metas):
    """Mean over seeds of the per-fit inspect summaries."""
    ins = [m["inspect"] for m in metas]
    out = {}
    if "attention" in ins[0]:
        out["attention"] = {s: {k: (np.mean([i["attention"][s][k] for i in ins], 0).tolist()) for k in ins[0]["attention"][s]}
                            for s in ins[0]["attention"]}
    if "means_projection_norms" in ins[0]:
        out["means_projection_norms"] = {k: float(np.mean([i["means_projection_norms"][k] for i in ins]))
                                         for k in ins[0]["means_projection_norms"]}
    return out


def decide(inner_mean):
    """§5 + B1 + B2 from inner-slice means {A0..A3, T14} -> (A*, steps, gain of A* over T14, outcome, confirmatory)."""
    from v2.stage_t import stats as S
    a_star, steps = S.choose_sequential(ORDER, inner_mean)
    gain = inner_mean["T14"] - inner_mean[a_star]
    if a_star == "A0":
        return a_star, steps, gain, "null (B1): A* = A0; no confirmatory test; V2-T14 remains incumbent", None
    if gain < S.MARGIN - 1e-12:
        return a_star, steps, gain, (f"null (B2): A* = {a_star} does not beat V2-T14 on the inner slice by >= {S.MARGIN} "
                                     f"(gain {gain:+.5f}); V2-T14 remains incumbent"), None
    return a_star, steps, gain, f"A* = {a_star} passes B2 (gain {gain:+.5f}); {a_star} - V2-T14 is confirmatory", f"{a_star} - V2-T14"


def analyse(denied, pre):
    from confirmation import metric
    from v2.models import v1_front
    from v2.stage_t import stats as S
    tres = json.loads(T_RESULTS.read_text())
    tname = {"A0": "T28", "T14": "T14", "v1_final": "v1_final", "r7": "r7"}
    out = {"protocol_sha256": sha(PROTOCOL), "code_sha256": code_hashes(), "guard_denied": denied, "precheck": pre,
           "parameter_counts": {a: v1_front.parameter_counts(AGG[a])["online_trainable"] for a in ORDER},
           "configurations": {"stage_A_arms_scored": 4, "stage_A_new": 3, "cumulative_v2": USED_BEFORE + 3, "cap": CAP},
           "quarters": {}}
    perq = {name: {} for name, _, _ in CONTRASTS}
    inner = {a: [] for a in ORDER + ("T14",)}
    for q in QUARTERS:
        fd = fold_data(q)
        y, ids, sd = fd.eval.y_raw, fd.eval.athlete_id.astype(str), np.asarray(fd.scaler.wellness_scale, float)
        base = np.asarray(fd.eval.baseline_raw, float)
        athletes = np.unique(ids)
        mult = S.multiplicities(len(athletes))
        qo = {"counts": {"train_windows": len(fd.train), "inner_fit": int(fd.inner_fit.sum()), "inner_slice": int(fd.inner_slice.sum()),
                         "eval_windows": len(ids), "eval_athletes": len(athletes)},
              "nys": nys_counts(fd)["28"], "arms": {}, "contrasts": {}, "swing": {}, "fits": {}, "inspect": {}}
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
            if arm in ORDER or arm == "T14":
                qo["fits"][arm] = [fit_summary(m) for m in metas]
                inner[arm].append(float(np.mean([m["inner_score"] for m in metas])))
            if arm in NEW:
                qo["inspect"][arm] = summarise_inspect(metas)
        for name, a, b in CONTRASTS:
            diff = comp[a] - comp[b]
            perq[name][q] = {"athletes": athletes.tolist(), "athlete_delta": diff.tolist(),
                             "delta": qo["arms"][a]["score"] - qo["arms"][b]["score"], "ci": S.ci(diff, mult)}
            qo["contrasts"][name] = {"delta": perq[name][q]["delta"], "ci": perq[name][q]["ci"]}
        out["quarters"][q] = qo
    inner_mean = {a: float(np.mean(v)) for a, v in inner.items()}
    if abs(inner_mean["T14"] - tres["selection"]["inner_mean"]["14"]) > 1e-12:
        raise RuntimeError("STOP: V2-T14 inner score does not reproduce stage T")
    a_star, steps, gate_gain, outcome, confirm = decide(inner_mean)
    out["selection"] = {"inner_per_quarter": inner, "inner_mean": inner_mean, "margin": S.MARGIN, "steps": steps,
                        "a_star": a_star, "b2_gain_vs_T14": gate_gain, "outcome": outcome}
    out["confirmatory_contrast"] = confirm
    out["combined"] = {name: S.combined(perq[name], confirmatory=(name == confirm)) for name, _, _ in CONTRASTS}
    out["promoted"] = bool(confirm and out["combined"][confirm]["label"] == "robust")
    out["incumbent_after_stage_A"] = f"{a_star} (H = 28)" if out["promoted"] else "V2-T14"
    out["mean_over_quarters"] = {arm: {"score": float(np.mean([out["quarters"][q]["arms"][arm]["score"] for q in QUARTERS])),
                                       "per_seed": [float(np.mean([out["quarters"][q]["arms"][arm]["per_seed"][i] for q in QUARTERS]))
                                                    for i in range(1 if arm == "r7" else 3)],
                                       "per_variable": np.mean([out["quarters"][q]["arms"][arm]["per_variable"] for q in QUARTERS], 0).tolist()}
                                 for arm in ARMS}
    out["swing_mean_over_quarters"] = {
        rule: {arm: {n: {k: float(np.mean([out["quarters"][q]["swing"][rule][arm][n][k] for q in QUARTERS]))
                         for k in ("mae", "share_of_error", "share_of_cells")} for n in names} for arm in ARMS}
        for rule, names in RULES.items()}
    return out


# ---------------------------------------------------------------- report
def report(out):
    sel, cfg = out["selection"], out["configurations"]
    L = ["# Stage A: aggregation of the 28-day history (V1 final recipe)", "",
         f"Protocol `v2/protocols/A.md` with amendments B1–B4 (sha256 `{out['protocol_sha256'][:16]}…`). Development data only "
         f"(≤ 2021-09-30). Guard denials: {out['guard_denied']}. Equal-athlete standardized MAE, primary population, seeds 0/1/2 "
         f"scored separately and averaged. Configurations: {cfg['stage_A_arms_scored']} arms scored in stage A "
         f"({cfg['stage_A_new']} new; A0 = stage-T T-28); cumulative V2 configurations {cfg['cumulative_v2']} of the cap {cfg['cap']}. "
         "Nothing chosen on evaluation data.", "", "## Outcome", ""]
    if out["confirmatory_contrast"] is None:
        L.append(f"- **Stage A is null.** {sel['outcome']}. All evaluation contrasts below are descriptive.")
    else:
        c = out["combined"][out["confirmatory_contrast"]]
        L.append(f"- {sel['outcome']}. Confirmatory: mean Δ {c['mean_delta']:+.4f}, combined CI {ci_s(c['combined_ci'])}, "
                 f"quarters favouring {sel['a_star']}: {c['quarters_favouring_first']}/4 → **{c['label']}**.")
    L += [f"- Incumbent after stage A: **{out['incumbent_after_stage_A']}**.", "",
          "## 1. Pre-check (§4, B3): reference = cached stage-T T-28 fit, 2020-Q4, seed 0", "",
          "| Fit | predictions identical | max prediction diff | selection identical | encoder history identical | pass |",
          "|---|---|---:|---|---|---|"]
    for k, c in out["precheck"]["checks"].items():
        L.append(f"| {'A0 retrained' if k == 'A0' else 'A1, projection frozen at 0'} | {c['predictions_identical']} | "
                 f"{c['max_abs_prediction_diff']:.3g} | {all(c['selection_identical'].values())} | {c['encoder_history_identical']} | {c['passed']} |")
    L += ["", "## 2. Selection on the inner slice (§5, B1, B2)", "",
          f"Inner score: seed mean per quarter, then mean over quarters. Move to a more complex arm only if lower by ≥ {sel['margin']}.", "",
          "| Arm | " + " | ".join(QUARTERS) + " | mean |", "|---|" + "---:|" * 5]
    for a in ORDER + ("T14",):
        L.append(f"| {LABEL[a]} | " + " | ".join(f6(x) for x in sel["inner_per_quarter"][a]) + f" | {f6(sel['inner_mean'][a])} |")
    for s in sel["steps"]:
        L.append(f"- {s['candidate']} vs current {s['against']}: inner gain {s['inner_gain']:+.5f} → {'accepted' if s['accepted'] else 'rejected'}")
    L += [f"- **A\\* = {sel['a_star']}**; inner gain of A\\* over V2-T14: {sel['b2_gain_vs_T14']:+.5f}.", f"- {sel['outcome']}.", "",
          "## 3. Evaluation scores", "", "| Arm | params | " + " | ".join(QUARTERS) + " | mean | per seed (mean over quarters) |",
          "|---|---:|" + "---:|" * 5 + "---|"]
    pc = dict(out["parameter_counts"], T14=73351, v1_final=73351)
    pc = {k: f"{v:,}" for k, v in pc.items()}
    for arm in ARMS:
        m = out["mean_over_quarters"][arm]
        L.append(f"| {LABEL[arm]} | {pc.get(arm, '–')} | " + " | ".join(f6(out['quarters'][q]['arms'][arm]['score']) for q in QUARTERS) +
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
    L += ["", "## 6. Swing vs stable (mean over quarters; bin MAE and share of total error)", ""]
    desc = {"sd_rule": "Rule 1: |y − 7-day mean| ≥ 1 training SD", "tercile_rule": "Rule 2: per-target terciles, training-side thresholds",
            "v1_window_rule": "Rule 3 (continuity): V1 diagnostic, window mean over targets, evaluation terciles"}
    for rule, names in RULES.items():
        L += [f"**{desc[rule]}**", "", "| Arm | " + " | ".join(f"{n} MAE | {n} share" for n in names) + " |", "|---|" + "---:|---:|" * len(names)]
        for arm in ARMS:
            v = out["swing_mean_over_quarters"][rule][arm]
            L.append(f"| {LABEL[arm]} | " + " | ".join(f"{v[n]['mae']:.4f} | {100 * v[n]['share_of_error']:.1f}%" for n in names) + " |")
        L.append("")
    L += ["## 7. Train–inner gap and learning curves (seed means)", "",
          "| Arm | Quarter | inner-fit (in-sample) | inner slice | gap | training side (final) | best epoch per seed | epochs run | readout stop |",
          "|---|---|---:|---:|---:|---:|---|---|---|"]
    for arm in ORDER + ("T14",):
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
    L += ["", "## 8. Attention weights (A2, A3; final encoders on evaluation windows; mean over seeds and quarters; descriptive)", "",
          "| Arm | slice | normalised entropy (1 = uniform) | weight on days with no observed modality | those days' share of valid days | weight on u−1, u−2, u−3 |",
          "|---|---:|---:|---:|---:|---|"]
    for arm in ("A2", "A3"):
        for s in ("3", "7", "14", "28"):
            g = lambda k: np.mean([out["quarters"][q]["inspect"][arm]["attention"][s][k] for q in QUARTERS], 0)  # noqa: E731
            lag = g("mean_weight_by_lag")
            L.append(f"| {arm} | {s} | {g('normalised_entropy'):.4f} | {g('weight_on_unobserved_days'):.4f} | "
                     f"{g('unobserved_share_of_valid_days'):.4f} | {', '.join(f'{x:.3f}' for x in lag[:3])} |")
    L += ["", "Window-means projection, Frobenius norm per feature block (A1, A3; mean over seeds and quarters):", "",
          "| Arm | m28 | m3−m28 | m7−m28 | m14−m28 | fractions |", "|---|---:|---:|---:|---:|---:|"]
    for arm in ("A1", "A3"):
        n = {k: np.mean([out["quarters"][q]["inspect"][arm]["means_projection_norms"][k] for q in QUARTERS])
             for k in ("m28", "m3-m28", "m7-m28", "m14-m28", "fractions")}
        L.append(f"| {arm} | " + " | ".join(f"{v:.4f}" for v in n.values()) + " |")
    L += ["", "## 9. Counts", "", "| Quarter | Train windows | Inner fit | Inner slice | Eval windows | Eval athletes | windows with NYS days (H=28) |",
          "|---|---:|---:|---:|---:|---:|---:|"]
    for q in QUARTERS:
        c, n = out["quarters"][q]["counts"], out["quarters"][q]["nys"]
        L.append(f"| {q} | {c['train_windows']} | {c['inner_fit']} | {c['inner_slice']} | {c['eval_windows']} | {c['eval_athletes']} | "
                 f"{100 * n['share_windows_with_nys']:.1f}% |")
    L += ["", "## 10. Selection record (new fits)", ""]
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
        denied = run_tasks(out, True, [("2020-Q4", a, 0) for a in ("A3", "A2", "A1", "A1frozen")])
        ins = json.loads(fit_paths(out, "2020-Q4", "A3", 0)[0].read_text())["inspect"]
        log(f"smoke inspect keys: {sorted(ins)}; guard denials {denied}")
        return
    if phase != "run":
        raise SystemExit("phase: run | smoke DIR")
    WORK.mkdir(parents=True, exist_ok=True)
    RES.mkdir(parents=True, exist_ok=True)
    log("pre-check: A0 retrained and A1 frozen vs cached T-28 (2020-Q4, seed 0)")
    denied = run_tasks(WORK, False, [("2020-Q4", "A0", 0), ("2020-Q4", "A1frozen", 0)])
    pre = precheck()
    (RES / "precheck.json").write_text(json.dumps(pre, indent=1), encoding="utf-8")
    for k, c in pre["checks"].items():
        log(f"pre-check {k}: passed {c['passed']} (max prediction diff {c['max_abs_prediction_diff']:.3g})")
    if not pre["passed"] or denied:
        log("STOP: pre-check failed" if not pre["passed"] else "STOP: guard denials")
        return
    log("pre-check passed; new fits A1, A2, A3")
    denied = max(denied, run_tasks(WORK, False, [(q, a, s) for a in ("A3", "A2", "A1") for q in QUARTERS for s in SEEDS]))
    if denied:
        log("STOP: guard denials")
        return
    out = analyse(denied, pre)
    (RES / "results.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    (RES / "REPORT.md").write_text(report(out), encoding="utf-8")
    log(f"done: A* = {out['selection']['a_star']}; {out['selection']['outcome']}; promoted = {out['promoted']}")


if __name__ == "__main__":
    main()
