"""Stage L: training objective under the decision-19 frame (protocol v2/protocols/L.md).

L0 = V2-INC (stage-T T-14 fits + stage-RI inner predictions, reused and checked); L1 = hybrid (1.0 x forecast-head MSE
+ 0.1 x JEPA terms); L2 = supervised-only (forecast-head MSE; probe/readout on L3). D0 readout, predictions rounded
(primary) or unrounded RMSE (secondary). Fit caches: v2/_work/l/ (git-ignored). Aggregates: v2/results/l/.

Usage:  .venv-v2/bin/python -B -m v2.stage_l.run_l run        (resumable)
        .venv-v2/bin/python -B -m v2.stage_l.run_l smoke DIR  (mechanics only: 3 epochs, 2020-Q4, seed 0)
"""
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np

import v2  # noqa: F401  (paths)
from v2.stage_dc import run_dc
from v2.stage_ri import frame as F
from v2.stage_ri import run_ri
from v2.stage_t import run_t
from v2.stage_t.run_t import QUARTERS, SEEDS, ci_s, f6, fit_summary, fold_data, log, sha, window_ids

ROOT = run_t.ROOT
WORK = ROOT / "v2" / "_work" / "l"
RES = ROOT / "v2" / "results" / "l"
PROTOCOL = ROOT / "v2" / "protocols" / "L.md"
RI_RESULTS = ROOT / "v2" / "results" / "ri" / "results.json"
H = 14
SPEC = {"L0": ("v1", "L4"), "L1": ("hybrid", "L4"), "L2": ("supervised", "L3")}
NEW = ("L1", "L2")
ORDER = ("L0", "L1", "L2")
CAP, USED_BEFORE = 15, 11
SEL_KEYS = ("encoder_best_epoch", "encoder_epochs_run", "readout_stop_epoch", "blend_weights", "inner_score",
            "inner_fit_score", "train_score", "encoder_history")


def code_hashes():
    files = [*sorted((ROOT / "v2" / "stage_l").glob("*.py")), *sorted((ROOT / "v2" / "stage_ri").glob("*.py")),
             *sorted((ROOT / "v2" / "stage_t").glob("*.py")), *sorted((ROOT / "v2" / "models").glob("*.py")),
             *sorted((ROOT / "v2" / "data").glob("*.py"))]
    return {str(f.relative_to(ROOT)): sha(f) for f in files}


def fit_paths(out, q, arm, s, sub="fits"):
    base = Path(out) / sub / q / f"{arm}_seed{s}"
    return base.with_suffix(".json"), base.with_suffix(".npz")


def fit_task(task):
    q, arm, seed, out, smoke = task
    guard = run_t.setup(out)
    from confirmation import metric
    from v2.models import recipe
    sub = "precheck" if arm == "L0" else "fits"
    jpath, npath = fit_paths(out, q, arm, seed, sub)
    if jpath.exists() and npath.exists():
        return q, arm, seed, "cached", guard["denied"]
    t = time.time()
    fd = fold_data(q)
    objective, layer = SPEC[arm]
    inner = {}
    plog = lambda *a: log(f"[{q} {arm} s{seed}]", *a)  # noqa: E731
    p, meta = recipe.fit_v1_final(fd, H, seed, max_epochs=3 if smoke else recipe.MAX_EPOCHS, log=plog, in_sample=True,
                                  objective=objective, layer=layer,
                                  inner_hook=None if arm == "L0" else (lambda pi: inner.setdefault("p", pi)))
    if p.shape != (len(fd.eval), 7) or not np.isfinite(p).all():
        raise RuntimeError("bad predictions")
    sd = np.asarray(fd.scaler.wellness_scale, float)
    meta = {"quarter": q, "arm": arm, "objective": objective, "layer": layer, "history": H, "seed": seed, "smoke": smoke,
            "eval_score_unrounded": float(metric.score(fd.eval.y_raw, p, fd.eval.athlete_id.astype(str), sd)),
            "seconds": round(time.time() - t, 1), "protocol_sha256": sha(PROTOCOL), **meta}
    npath.parent.mkdir(parents=True, exist_ok=True)
    arrs = {"prediction": p, "window_id": window_ids(fd.eval)}
    if "p" in inner:
        arrs["inner_prediction"] = inner["p"]
    np.savez(npath, **arrs)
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


# ---------------------------------------------------------------- loading
def load_arm(q, arm, fd, out=WORK):
    """(evaluation predictions per seed, inner-slice predictions per seed or None, metas)."""
    ids = window_ids(fd.eval)
    if arm == "L0":
        preds, metas = run_t.load_arm(q, "T14", fd)
        inner = [run_ri.load_rerun(run_ri.WORK, q, "D0", s)[1] for s in SEEDS]
        return preds, inner, metas
    if arm in ("v1_final", "r7"):
        preds, _ = run_t.load_arm(q, arm, fd)
        return preds, None, None
    if arm == "median":
        return [run_dc.rolling_median_7d(fd.eval, fd.scaler)], None, None
    preds, inner, metas = [], [], []
    for s in SEEDS:
        jp, npz = fit_paths(out, q, arm, s)
        with np.load(npz, allow_pickle=False) as z:
            if not np.array_equal(z["window_id"], ids):
                raise RuntimeError(f"STOP: {q} {arm} s{s}: evaluation keys differ")
            preds.append(z["prediction"]); inner.append(z["inner_prediction"])
        metas.append(json.loads(jp.read_text()))
    return preds, inner, metas


# ---------------------------------------------------------------- checks (§4)
def precheck(out=WORK):
    ref_j, ref_n = run_t.fit_paths(run_t.WORK, "2020-Q4", H, 0)
    ref = json.loads(ref_j.read_text())
    with np.load(ref_n) as z:
        ref_p, ref_w = z["prediction"], z["window_id"]
    jp, npz = fit_paths(out, "2020-Q4", "L0", 0, "precheck")
    m = json.loads(jp.read_text())
    with np.load(npz) as z:
        p, w = z["prediction"], z["window_id"]
    c = {"predictions_identical": bool(np.array_equal(p, ref_p) and np.array_equal(w, ref_w)),
         "max_abs_prediction_diff": float(np.abs(p - ref_p).max()), "fields_identical": {k: m[k] == ref[k] for k in SEL_KEYS}}
    c["passed"] = c["predictions_identical"] and all(c["fields_identical"].values())
    return {"L0_retrained_vs_T14_2020Q4_s0": c, "passed": c["passed"]}


def inner_rounded(fd, inner_preds):
    from confirmation import metric
    tr = fd.train
    y, ids = tr.y_raw[fd.inner_slice], tr.athlete_id.astype(str)[fd.inner_slice]
    g = F.answer_grids(tr.y_raw)
    sd = np.asarray(fd.scaler.wellness_scale, float)
    return [float(metric.score(y, F.round_to_answers(p, g), ids, sd)) for p in inner_preds]


def decide(inner_mean, margin=0.002):
    from v2.stage_t import stats as S
    star, steps = S.choose_sequential(ORDER, inner_mean, margin)
    gain = inner_mean["L0"] - inner_mean[star]
    if star == "L0":
        return star, steps, gain, "null: L* = L0; no confirmatory test; V2-INC remains incumbent", None
    if gain < margin - 1e-12:
        return star, steps, gain, f"null: L* = {star} does not beat V2-INC by >= {margin}", None
    return star, steps, gain, f"L* = {star} (inner gain over V2-INC {gain:+.5f}); {star} - V2-INC is confirmatory", f"{star} - V2-INC"


# ---------------------------------------------------------------- analysis
ARMS = ("L0", "L1", "L2", "median", "v1_final", "r7")
LABEL = {"L0": "L0 = V2-INC (V1 JEPA + 0.3 head)", "L1": "L1 hybrid (1.0 head MSE + 0.1 JEPA)", "L2": "L2 supervised-only (head MSE; L3)",
         "median": "7-day median", "v1_final": "V1 final (R0)", "r7": "7-day mean"}
RULES = run_t.RULES


def contrast_list(confirm):
    base = [("JEPA value: L2 - L0", "L2", "L0"), ("L1 - L0", "L1", "L0"), ("L2 - L1", "L2", "L1")]
    for a in NEW:
        base += [(f"{a} - 7-day median", a, "median"), (f"{a} - V1 final", a, "v1_final"), (f"{a} - 7-day mean", a, "r7")]
    if confirm:
        a = confirm.split(" - ")[0]
        base = [(confirm, a, "L0")] + [c for c in base if c[0] != f"{a} - L0"]
    return base


def analyse(denied, pre, out=WORK):
    from confirmation import metric
    from v2.stage_t import stats as S
    ri = json.loads(RI_RESULTS.read_text())
    res = {"protocol_sha256": sha(PROTOCOL), "code_sha256": code_hashes(), "guard_denied": denied, "precheck": pre,
           "configurations": {"stage_L_new": 2, "cumulative_v2": USED_BEFORE + 2, "cap": CAP}, "quarters": {}}
    inner = {a: [] for a in ORDER}
    cache = {}
    for q in QUARTERS:
        fd = fold_data(q)
        for arm in ORDER:
            preds, inn, metas = load_arm(q, arm, fd, out)
            vals = inner_rounded(fd, inn)
            if arm == "L0" and abs(np.mean(vals) - ri["selection"]["inner_rounded_per_quarter"]["D0"][QUARTERS.index(q)]) > 1e-12:
                raise RuntimeError(f"STOP: {q} L0 inner rounded score does not reproduce stage RI")
            inner[arm].append(float(np.mean(vals)))
            cache[(q, arm)] = (preds, metas, vals)
    inner_mean = {a: float(np.mean(v)) for a, v in inner.items()}
    star, steps, gain, outcome, confirm = decide(inner_mean)
    res["selection"] = {"inner_rounded_per_quarter": inner, "inner_rounded_mean": inner_mean, "margin": 0.002, "steps": steps,
                        "l_star": star, "gain_vs_V2INC": gain, "outcome": outcome}
    res["confirmatory_contrast"] = f"{confirm} [primary]" if confirm else None
    cons = contrast_list(confirm)
    perq = {(n, m): {} for n, _, _ in cons for m in ("primary", "secondary")}
    for q in QUARTERS:
        fd = fold_data(q)
        y, ids, sd = fd.eval.y_raw, fd.eval.athlete_id.astype(str), np.asarray(fd.scaler.wellness_scale, float)
        base = np.asarray(fd.eval.baseline_raw, float)
        g = F.answer_grids(fd.train.y_raw)
        athletes = np.unique(ids)
        mult = S.multiplicities(len(athletes))
        thr = S.tercile_thresholds(fd.train.y_raw, fd.train.baseline_raw, sd)
        labels = {"sd_rule": S.sd_rule(y, base, sd), "tercile_rule": S.tercile_rule(y, base, sd, thr)}
        labels["v1_window_rule"], _ = S.v1_window_rule(y, base, sd)
        qo = {"arms": {}, "contrasts": {}, "swing": {}, "fits": {}}
        comp = {}
        for arm in ARMS:
            if arm in ORDER:
                preds, metas, ivals = cache[(q, arm)]
            else:
                preds, _, metas = load_arm(q, arm, fd, out)
                ivals = None
            rp = [F.round_to_answers(p, g) for p in preds]
            prim = [float(metric.score(y, r, ids, sd)) for r in rp]
            sec = [F.rmse_score(y, p, ids, sd) for p in preds]
            ref = {"L0": "D0", "median": "median", "v1_final": "v1_final", "r7": "r7"}.get(arm)
            if ref and (prim != ri["quarters"][q]["arms"][ref]["primary_per_seed"] or sec != ri["quarters"][q]["arms"][ref]["secondary_per_seed"]):
                raise RuntimeError(f"STOP: {q} {arm}: reused scores do not reproduce stage RI")
            cp, cs = [], []
            for p, r in zip(preds, rp):
                a, c1 = metric.athlete_composites(y, r, ids, sd)
                a2, c2 = F.rmse_composites(y, p, ids, sd)
                assert np.array_equal(np.asarray(a).astype(str), athletes) and np.array_equal(a2, athletes)
                cp.append(c1); cs.append(c2)
            comp[arm] = {"primary": np.mean(cp, 0), "secondary": np.mean(cs, 0)}
            ds = [S.dispersion(y, p, ids) for p in preds]
            qo["arms"][arm] = {"primary": float(np.mean(prim)), "primary_per_seed": prim, "secondary": float(np.mean(sec)), "secondary_per_seed": sec,
                               "mae_unrounded": float(np.mean([metric.score(y, p, ids, sd) for p in preds])),
                               "primary_per_variable": np.mean([metric.per_variable(y, r, ids, sd) for r in rp], 0).tolist(),
                               "secondary_per_variable": np.mean([F.rmse_per_variable(y, p, ids, sd) for p in preds], 0).tolist(),
                               "bias_share_unrounded": float(np.mean([S.bias_share(y, p, ids, sd)[0] for p in preds])),
                               "within_athlete_sd_ratio": [float(np.mean([d[i]["within_athlete_sd_ratio"] for d in ds])) for i in range(7)],
                               "inner_rounded_per_seed": ivals}
            for rule, names in RULES.items():
                st = S.mean_bin_stats([S.bin_stats(y, r, ids, sd, labels[rule], len(names)) for r in rp])
                qo["swing"].setdefault(rule, {})[arm] = {n: v for n, v in zip(names, st)}
            if arm in ORDER:
                qo["fits"][arm] = [fit_summary(m) | ({"components_last_epoch": m["encoder_history"][-1].get("components")} if arm == "L1" else {})
                                   for m in metas]
        for n, a, b in cons:
            for m in ("primary", "secondary"):
                diff = comp[a][m] - comp[b][m]
                perq[(n, m)][q] = {"athletes": athletes.tolist(), "athlete_delta": diff.tolist(),
                                   "delta": qo["arms"][a][m] - qo["arms"][b][m], "ci": S.ci(diff, mult)}
                qo["contrasts"][f"{n} [{m}]"] = {"delta": perq[(n, m)][q]["delta"], "ci": perq[(n, m)][q]["ci"]}
        res["quarters"][q] = qo
    res["combined"] = {}
    for n, _, _ in cons:
        for m in ("primary", "secondary"):
            res["combined"][f"{n} [{m}]"] = S.combined(perq[(n, m)], confirmatory=(confirm is not None and n == confirm and m == "primary"))
    res["representation_level"] = {}
    for n, _, b in cons:
        p, s = res["combined"][f"{n} [primary]"], res["combined"][f"{n} [secondary]"]
        neg = p["combined_ci"][1] < 0 and s["combined_ci"][1] < 0
        pos = p["combined_ci"][0] > 0 and s["combined_ci"][0] > 0
        lab = "yes (favours first)" if neg else ("yes (favours second)" if pos else "no")
        res["representation_level"][n] = lab + (" — secondary vs median: median is not RMSE-optimal" if b == "median" else "")
    res["promoted"] = bool(confirm and res["combined"][f"{confirm} [primary]"]["label"] == "robust")
    res["incumbent_after_stage_L"] = f"{star} (D0 readout, rounded)" if res["promoted"] else "V2-INC"
    mq = lambda f: float(np.mean([f(res["quarters"][q]) for q in QUARTERS]))  # noqa: E731
    nseed = lambda arm: len(res["quarters"][QUARTERS[0]]["arms"][arm]["primary_per_seed"])  # noqa: E731
    res["mean_over_quarters"] = {arm: {k: mq(lambda o: o["arms"][arm][k]) for k in ("primary", "secondary", "mae_unrounded", "bias_share_unrounded")}
                                 | {"primary_per_seed": [mq(lambda o: o["arms"][arm]["primary_per_seed"][i]) for i in range(nseed(arm))],
                                    "secondary_per_seed": [mq(lambda o: o["arms"][arm]["secondary_per_seed"][i]) for i in range(nseed(arm))],
                                    **{k: np.mean([res["quarters"][q]["arms"][arm][k] for q in QUARTERS], 0).tolist()
                                       for k in ("primary_per_variable", "secondary_per_variable", "within_athlete_sd_ratio")}}
                                 for arm in ARMS}
    res["swing_mean_over_quarters"] = {rule: {arm: {n: {k: mq(lambda o: o["swing"][rule][arm][n][k]) for k in ("mae", "share_of_error")}
                                                    for n in names} for arm in ARMS} for rule, names in RULES.items()}
    return res


def report(res):
    sel, T = res["selection"], F.TARGETS
    L = ["# Stage L: training objective under the decision-19 frame", "",
         f"Protocol `v2/protocols/L.md` (sha256 `{res['protocol_sha256'][:16]}…`). Development data only (≤ 2021-09-30). Guard denials: "
         f"{res['guard_denied']}. Primary = equal-athlete standardized MAE of rounded predictions; secondary = equal-athlete standardized RMSE of "
         "unrounded predictions. Seeds 0/1/2 scored separately and averaged; readout seed 0. Configurations: 2 new (L1, L2); running total "
         f"**{res['configurations']['cumulative_v2']}/{res['configurations']['cap']}**. Nothing chosen on evaluation data. On the secondary "
         "metric, the contrasts cited as evidence are those vs V1 final and the 7-day mean; contrasts vs the 7-day median are labelled "
         "(the median is not RMSE-optimal).", "", "## Outcome", ""]
    if res["confirmatory_contrast"] is None:
        L.append(f"- **Stage L is null.** {sel['outcome']}.")
    else:
        c = res["combined"][res["confirmatory_contrast"]]
        L.append(f"- {sel['outcome']}. Confirmatory (primary): mean Δ {c['mean_delta']:+.4f}, combined CI {ci_s(c['combined_ci'])}, "
                 f"quarters favouring {sel['l_star']}: {c['quarters_favouring_first']}/4 → **{c['label']}**.")
    jp, js = res["combined"]["JEPA value: L2 - L0 [primary]"], res["combined"]["JEPA value: L2 - L0 [secondary]"]
    L += [f"- Pre-registered **JEPA value** (L2 − L0; positive = JEPA helps): primary {jp['mean_delta']:+.4f} {ci_s(jp['combined_ci'])}, "
          f"{jp['quarters_favouring_first']}/4 quarters favour L2; secondary {js['mean_delta']:+.4f} {ci_s(js['combined_ci'])}, "
          f"{js['quarters_favouring_first']}/4.", f"- Incumbent after stage L: **{res['incumbent_after_stage_L']}**.", "",
          "## 1. Checks (§4)", ""]
    c = res["precheck"]["L0_retrained_vs_T14_2020Q4_s0"]
    L += [f"- L0 retrained through the stage-L runner (2020-Q4, seed 0) vs the cached T-14 fit: predictions identical {c['predictions_identical']} "
          f"(max diff {c['max_abs_prediction_diff']:.3g}); fields identical {all(c['fields_identical'].values())}.",
          "- L0 = V2-INC reused: rounded primary, unrounded secondary and rounded inner scores reproduce stage RI exactly (checked per quarter and seed).",
          "", "## 2. Selection on the inner slice (rounded MAE)", "", "| Arm | " + " | ".join(QUARTERS) + " | mean |", "|---|" + "---:|" * 5]
    for a in ORDER:
        L.append(f"| {LABEL[a]} | " + " | ".join(f6(x) for x in sel["inner_rounded_per_quarter"][a]) + f" | {f6(sel['inner_rounded_mean'][a])} |")
    for s in sel["steps"]:
        L.append(f"- {s['candidate']} vs current {s['against']}: inner gain {s['inner_gain']:+.5f} → {'accepted' if s['accepted'] else 'rejected'}")
    L += [f"- **L\\* = {sel['l_star']}**. {sel['outcome']}.", "", "## 3. Scores (mean over quarters)", "",
          "| Arm | primary: rounded MAE | per seed | MAE unrounded | secondary: RMSE | per seed |", "|---|---:|---|---:|---:|---|"]
    for arm in ARMS:
        m = res["mean_over_quarters"][arm]
        L.append(f"| {LABEL[arm]} | **{f6(m['primary'])}** | {', '.join(f6(x) for x in m['primary_per_seed'])} | {f6(m['mae_unrounded'])} | "
                 f"{f6(m['secondary'])} | {', '.join(f6(x) for x in m['secondary_per_seed'])} |")
    L += ["", "Per quarter, primary (secondary):", "", "| Arm | " + " | ".join(QUARTERS) + " |", "|---|" + "---:|" * 4]
    for arm in ARMS:
        L.append(f"| {LABEL[arm]} | " + " | ".join(f"{f6(res['quarters'][q]['arms'][arm]['primary'])} ({f6(res['quarters'][q]['arms'][arm]['secondary'])})" for q in QUARTERS) + " |")
    L += ["", "## 4. Contrasts (Δ = first − second; negative favours the first)", "",
          "| Contrast | metric | " + " | ".join(QUARTERS) + " | mean Δ | combined 95% CI | quarters < 0 | label |", "|---|---|" + "---|" * 4 + "---:|---|---:|---|"]
    for key, cc in res["combined"].items():
        n, m = key.rsplit(" [", 1)
        m = m[:-1] + (" (median not RMSE-optimal)" if m.startswith("secondary") and n.endswith("median") else "")
        cells = [f"{cc['per_quarter'][q]['delta']:+.4f} {ci_s(cc['per_quarter'][q]['ci'])}" for q in QUARTERS]
        L.append(f"| {n} | {m} | " + " | ".join(cells) + f" | {cc['mean_delta']:+.4f} | {ci_s(cc['combined_ci'])} | {cc['quarters_favouring_first']}/4 | {cc['label']} |")
    L += ["", "Representation-level (CI excludes 0 in the same direction on both metrics):", ""]
    L += [f"- {n}: {v}" for n, v in res["representation_level"].items()]
    for key, title in (("primary_per_variable", "Per-target primary (rounded MAE / SD)"), ("secondary_per_variable", "Per-target secondary (RMSE / SD)"),
                       ("within_athlete_sd_ratio", "Within-athlete SD ratio, prediction / truth (unrounded)")):
        L += ["", f"## {title}, mean over quarters", "", "| Arm | " + " | ".join(T) + " |", "|---|" + "---:|" * 7]
        for arm in ARMS:
            L.append(f"| {LABEL[arm]} | " + " | ".join(f"{x:.4f}" for x in res["mean_over_quarters"][arm][key]) + " |")
    L += ["", "## Athlete-bias share of MSE (unrounded)", "", "| Arm | bias share |", "|---|---:|"]
    L += [f"| {LABEL[a]} | {100 * res['mean_over_quarters'][a]['bias_share_unrounded']:.2f}% |" for a in ARMS]
    L += ["", "## Swing vs stable (rounded predictions; mean over quarters)", ""]
    desc = {"sd_rule": "Rule 1: |y − 7-day mean| ≥ 1 training SD", "tercile_rule": "Rule 2: per-target terciles, training-side thresholds",
            "v1_window_rule": "Rule 3: V1 diagnostic, window mean over targets, evaluation terciles"}
    for rule, bins in RULES.items():
        L += [f"**{desc[rule]}**", "", "| Arm | " + " | ".join(f"{n} MAE | {n} share" for n in bins) + " |", "|---|" + "---:|---:|" * len(bins)]
        for arm in ARMS:
            v = res["swing_mean_over_quarters"][rule][arm]
            L.append(f"| {LABEL[arm]} | " + " | ".join(f"{v[n]['mae']:.4f} | {100 * v[n]['share_of_error']:.1f}%" for n in bins) + " |")
        L.append("")
    L += ["## Learning curves and selection record", "", "| Arm | Quarter | best epoch per seed | epochs run | readout stop | blend weights (seed 0) |", "|---|---|---|---|---|---|"]
    for arm in ORDER:
        for q in QUARTERS:
            fs = res["quarters"][q]["fits"][arm]
            L.append(f"| {arm} | {q} | {', '.join(str(f['encoder_best_epoch']) for f in fs)} | {', '.join(str(f['encoder_epochs_run']) for f in fs)} | "
                     f"{', '.join(str(f['readout_stop_epoch']) for f in fs)} | {fs[0]['blend_weights']} |")
    L += ["", "Inner-slice Ridge-probe curves (seed mean over epochs all seeds reached):", ""]
    for arm in ORDER:
        for q in QUARTERS:
            curves = [f["learning_curve"]["inner_probe"] for f in res["quarters"][q]["fits"][arm]]
            common = sorted(set.intersection(*[set(c) for c in curves]), key=int)
            L.append(f"- {arm} {q}: " + ", ".join(f"e{e} {np.mean([c[e] for c in curves]):.4f}" for e in common))
    L += ["", "L1 loss components at the last training epoch of the final encoder (seed mean):", ""]
    for q in QUARTERS:
        cs = [f["components_last_epoch"] for f in res["quarters"][q]["fits"]["L1"] if f.get("components_last_epoch")]
        if cs:
            L.append(f"- {q}: " + ", ".join(f"{k} {np.mean([c[k] for c in cs]):.4f}" for k in cs[0]))
    return "\n".join(L) + "\n"


def main():
    phase = sys.argv[1]
    if phase == "smoke":
        out = Path(sys.argv[2])
        denied = run_tasks(out, True, [("2020-Q4", a, 0) for a in NEW])
        for a in NEW:
            m = json.loads(fit_paths(out, "2020-Q4", a, 0)[0].read_text())
            log(f"smoke {a}: objective {m['objective']}, layer {m['layer']}, inner {m['inner_score']:.5f}, "
                f"components {m['encoder_history'][-1].get('components')}")
        log(f"smoke done; guard denials {denied}")
        return
    if phase != "run":
        raise SystemExit("phase: run | smoke DIR")
    WORK.mkdir(parents=True, exist_ok=True)
    RES.mkdir(parents=True, exist_ok=True)
    denied = run_tasks(WORK, False, [("2020-Q4", "L0", 0)])
    pre = precheck()
    (RES / "precheck.json").write_text(json.dumps(pre, indent=1), encoding="utf-8")
    log(f"check L0 retrained: passed {pre['passed']}")
    if not pre["passed"] or denied:
        log("STOP: checks failed" if not pre["passed"] else "STOP: guard denials")
        return
    denied = max(denied, run_tasks(WORK, False, [(q, a, s) for a in NEW for q in QUARTERS for s in SEEDS]))
    if denied:
        log("STOP: guard denials")
        return
    res = analyse(denied, pre)
    (RES / "results.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    (RES / "REPORT.md").write_text(report(res), encoding="utf-8")
    log(f"done: L* = {res['selection']['l_star']}; {res['selection']['outcome']}; promoted = {res['promoted']}")


if __name__ == "__main__":
    main()
