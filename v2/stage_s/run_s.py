"""Stage S: the full V2 spec front end under the V2-INC recipe (protocol v2/protocols/S.md).

S0 = V2-INC (stage-T T-14 fits + stage-RI inner predictions, reused and checked); S1 = V2 spec daily front end
(feature-wise encoders with missing tokens, metadata encoder + FiLM, gated fusion), GRU final state, V1 predictor,
V1 JEPA + 0.3 aux, D0 readout. Predictions rounded (primary) or unrounded RMSE (secondary). Fit caches: v2/_work/s/
(git-ignored). Aggregates: v2/results/s/.

Usage:  .venv-v2/bin/python -B -m v2.stage_s.run_s run        (resumable)
        .venv-v2/bin/python -B -m v2.stage_s.run_s smoke DIR  (mechanics only: 3 epochs, 2020-Q4, seed 0)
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
WORK = ROOT / "v2" / "_work" / "s"
RES = ROOT / "v2" / "results" / "s"
PROTOCOL = ROOT / "v2" / "protocols" / "S.md"
RI_RESULTS = ROOT / "v2" / "results" / "ri" / "results.json"
H = 14
ORDER = ("S0", "S1")
CAP, USED_BEFORE = 15, 13
SEL_KEYS = ("encoder_best_epoch", "encoder_epochs_run", "readout_stop_epoch", "blend_weights", "inner_score",
            "inner_fit_score", "train_score", "encoder_history")


def code_hashes():
    files = [*sorted((ROOT / "v2" / "stage_s").glob("*.py")), *sorted((ROOT / "v2" / "stage_ri").glob("*.py")),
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
    from v2.models import recipe, spec_front
    sub = "precheck" if arm == "S0" else "fits"
    jpath, npath = fit_paths(out, q, arm, seed, sub)
    if jpath.exists() and npath.exists():
        return q, arm, seed, "cached", guard["denied"]
    t = time.time()
    fd = fold_data(q)
    inner = {}
    plog = lambda *a: log(f"[{q} {arm} s{seed}]", *a)  # noqa: E731
    if arm == "S0":
        p, meta = recipe.fit_v1_final(fd, H, seed, max_epochs=3 if smoke else recipe.MAX_EPOCHS, log=plog, in_sample=True)
    else:
        p, meta = recipe.fit_v1_final(fd, H, seed, max_epochs=3 if smoke else recipe.MAX_EPOCHS, log=plog, in_sample=True,
                                      front="spec", inner_hook=lambda pi: inner.setdefault("p", pi),
                                      inspect=lambda a, x: {"block_usage": spec_front.block_usage(a, x)})
    if p.shape != (len(fd.eval), 7) or not np.isfinite(p).all():
        raise RuntimeError("bad predictions")
    sd = np.asarray(fd.scaler.wellness_scale, float)
    meta = {"quarter": q, "arm": arm, "history": H, "seed": seed, "smoke": smoke,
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
    if arm == "S0":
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
def init_identity_check(q="2020-Q4", seed=0, batch=512):
    """§4.3 on real training-side windows: FiLM returns its input exactly, fusion gates are exactly 1, the EMA target
    equals the online wellness encoder (S1 at init, seed 0)."""
    import torch
    from v2.models import recipe
    from v2.models.spec_front import SpecArm, spec_inputs
    recipe.set_determinism()
    fd = fold_data(q)
    X = torch.as_tensor(spec_inputs(fd.train, H))
    torch.manual_seed(seed)
    arm = SpecArm().eval()
    m = arm.model
    film_ok, gate_ok = True, True
    with torch.no_grad():
        for s in range(0, len(X), batch):
            b, valid = m.split(X[s:s + batch])
            c = m.metadata(b["flags"], b["gap_log"])
            for enc, film, v, k in ((m.training_encoder, m.film_training, "train_val", "train_mask"),
                                    (m.wellness_encoder, m.film_wellness, "well_val", "well_mask")):
                z = enc(b[v], b[k])
                film_ok &= bool(torch.equal(film(z, c), z))
            rec = {}
            arm(X[s:s + batch], rec)
            gate_ok &= bool(torch.all(rec["gates"] == 1))
    tgt = m.target_encoder.state_dict()
    target_ok = all(torch.equal(tgt[k], v) for k, v in m.wellness_encoder.state_dict().items())
    return {"windows": int(len(X)), "film_identity_exact": film_ok, "gates_exactly_one": gate_ok,
            "target_equals_online": target_ok, "passed": film_ok and gate_ok and target_ok}


def precheck(out=WORK):
    ref_j, ref_n = run_t.fit_paths(run_t.WORK, "2020-Q4", H, 0)
    ref = json.loads(ref_j.read_text())
    with np.load(ref_n) as z:
        ref_p, ref_w = z["prediction"], z["window_id"]
    jp, npz = fit_paths(out, "2020-Q4", "S0", 0, "precheck")
    m = json.loads(jp.read_text())
    with np.load(npz) as z:
        p, w = z["prediction"], z["window_id"]
    c = {"predictions_identical": bool(np.array_equal(p, ref_p) and np.array_equal(w, ref_w)),
         "max_abs_prediction_diff": float(np.abs(p - ref_p).max()), "fields_identical": {k: m[k] == ref[k] for k in SEL_KEYS}}
    c["passed"] = c["predictions_identical"] and all(c["fields_identical"].values())
    init = init_identity_check()
    return {"S0_retrained_vs_T14_2020Q4_s0": c, "S1_identity_at_init_2020Q4_s0": init, "passed": c["passed"] and init["passed"]}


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
    gain = inner_mean["S0"] - inner_mean[star]
    if star == "S0":
        return star, steps, gain, "null: S* = S0; no confirmatory test; V2-INC remains incumbent", None
    return star, steps, gain, f"S* = S1 (inner gain over V2-INC {gain:+.5f}); S1 - V2-INC is confirmatory", "S1 - V2-INC"


# ---------------------------------------------------------------- analysis
ARMS = ("S0", "S1", "median", "v1_final", "r7")
LABEL = {"S0": "S0 = V2-INC (V1 front end)", "S1": "S1 = V2 spec front end", "median": "7-day median",
         "v1_final": "V1 final (R0)", "r7": "7-day mean"}
RULES = run_t.RULES
CONTRASTS = (("S1 - V2-INC", "S1", "S0"), ("S1 - 7-day median", "S1", "median"), ("S1 - V1 final", "S1", "v1_final"),
             ("S1 - 7-day mean", "S1", "r7"))


def analyse(denied, pre, out=WORK):
    from confirmation import metric
    from v2.models import spec_front, v1_front
    from v2.stage_t import stats as S
    ri = json.loads(RI_RESULTS.read_text())
    res = {"protocol_sha256": sha(PROTOCOL), "code_sha256": code_hashes(), "guard_denied": denied, "precheck": pre,
           "configurations": {"stage_S_new": 1, "cumulative_v2": USED_BEFORE + 1, "cap": CAP},
           "parameter_counts": {"S0": v1_front.parameter_counts("final"), "S1": spec_front.parameter_counts()}, "quarters": {}}
    inner = {a: [] for a in ORDER}
    cache = {}
    for q in QUARTERS:
        fd = fold_data(q)
        for arm in ORDER:
            preds, inn, metas = load_arm(q, arm, fd, out)
            vals = inner_rounded(fd, inn)
            if arm == "S0" and abs(np.mean(vals) - ri["selection"]["inner_rounded_per_quarter"]["D0"][QUARTERS.index(q)]) > 1e-12:
                raise RuntimeError(f"STOP: {q} S0 inner rounded score does not reproduce stage RI")
            inner[arm].append(float(np.mean(vals)))
            cache[(q, arm)] = (preds, metas, vals)
    inner_mean = {a: float(np.mean(v)) for a, v in inner.items()}
    star, steps, gain, outcome, confirm = decide(inner_mean)
    res["selection"] = {"inner_rounded_per_quarter": inner, "inner_rounded_mean": inner_mean, "margin": 0.002, "steps": steps,
                        "s_star": star, "gain_vs_V2INC": gain, "outcome": outcome}
    res["confirmatory_contrast"] = f"{confirm} [primary]" if confirm else None
    perq = {(n, m): {} for n, _, _ in CONTRASTS for m in ("primary", "secondary")}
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
            ref = {"S0": "D0", "median": "median", "v1_final": "v1_final", "r7": "r7"}.get(arm)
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
                qo["fits"][arm] = [fit_summary(m) | ({"block_usage": m["inspect"]["block_usage"]} if arm == "S1" else {}) for m in metas]
        for n, a, b in CONTRASTS:
            for m in ("primary", "secondary"):
                diff = comp[a][m] - comp[b][m]
                perq[(n, m)][q] = {"athletes": athletes.tolist(), "athlete_delta": diff.tolist(),
                                   "delta": qo["arms"][a][m] - qo["arms"][b][m], "ci": S.ci(diff, mult)}
                qo["contrasts"][f"{n} [{m}]"] = {"delta": perq[(n, m)][q]["delta"], "ci": perq[(n, m)][q]["ci"]}
        res["quarters"][q] = qo
    res["combined"] = {}
    for n, _, _ in CONTRASTS:
        for m in ("primary", "secondary"):
            res["combined"][f"{n} [{m}]"] = S.combined(perq[(n, m)], confirmatory=(confirm is not None and n == confirm and m == "primary"))
    res["representation_level"] = {}
    for n, _, b in CONTRASTS:
        p, s = res["combined"][f"{n} [primary]"], res["combined"][f"{n} [secondary]"]
        neg = p["combined_ci"][1] < 0 and s["combined_ci"][1] < 0
        pos = p["combined_ci"][0] > 0 and s["combined_ci"][0] > 0
        lab = "yes (favours first)" if neg else ("yes (favours second)" if pos else "no")
        res["representation_level"][n] = lab + (" — secondary vs median: median is not RMSE-optimal" if b == "median" else "")
    res["promoted"] = bool(confirm and res["combined"][f"{confirm} [primary]"]["label"] == "robust")
    res["incumbent_after_stage_S"] = "S1 (V2 spec front end, D0 readout, rounded)" if res["promoted"] else "V2-INC"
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
    keys = res["quarters"][QUARTERS[0]]["fits"]["S1"][0]["block_usage"].keys()
    res["block_usage"] = {q: {k: float(np.mean([f["block_usage"][k] for f in res["quarters"][q]["fits"]["S1"]])) for k in keys} for q in QUARTERS}
    return res


def report(res):
    sel, T = res["selection"], F.TARGETS
    L = ["# Stage S: the full V2 spec front end", "",
         f"Protocol `v2/protocols/S.md` (sha256 `{res['protocol_sha256'][:16]}…`). Development data only (≤ 2021-09-30). Guard denials: "
         f"{res['guard_denied']}. Primary = equal-athlete standardized MAE of rounded predictions; secondary = equal-athlete standardized RMSE of "
         "unrounded predictions. Seeds 0/1/2 scored separately and averaged; readout seed 0. Configurations: 1 new (S1); running total "
         f"**{res['configurations']['cumulative_v2']}/{res['configurations']['cap']}**. Nothing chosen on evaluation data. On the secondary "
         "metric, the contrasts cited as evidence are those vs V1 final and the 7-day mean; contrasts vs the 7-day median are labelled "
         "(the median is not RMSE-optimal). S1 changes the encoders, missing tokens, metadata + FiLM and fusion together: no per-block "
         "attribution.", "", "## Outcome", ""]
    if res["confirmatory_contrast"] is None:
        L.append(f"- **Stage S is null.** {sel['outcome']}.")
    else:
        c = res["combined"][res["confirmatory_contrast"]]
        L.append(f"- {sel['outcome']}. Confirmatory (primary): mean Δ {c['mean_delta']:+.4f}, combined CI {ci_s(c['combined_ci'])}, "
                 f"quarters favouring S1: {c['quarters_favouring_first']}/4 → **{c['label']}**.")
    sp, ss = res["combined"]["S1 - V2-INC [primary]"], res["combined"]["S1 - V2-INC [secondary]"]
    L += [f"- S1 − V2-INC (reported regardless of selection): primary {sp['mean_delta']:+.4f} {ci_s(sp['combined_ci'])}, "
          f"{sp['quarters_favouring_first']}/4 quarters favour S1; secondary {ss['mean_delta']:+.4f} {ci_s(ss['combined_ci'])}, "
          f"{ss['quarters_favouring_first']}/4.", f"- Incumbent after stage S: **{res['incumbent_after_stage_S']}**.", "",
          "## 1. Checks (§4)", ""]
    c = res["precheck"]["S0_retrained_vs_T14_2020Q4_s0"]
    i = res["precheck"]["S1_identity_at_init_2020Q4_s0"]
    L += [f"- S0 retrained through the stage-S runner (2020-Q4, seed 0) vs the cached T-14 fit: predictions identical {c['predictions_identical']} "
          f"(max diff {c['max_abs_prediction_diff']:.3g}); fields identical {all(c['fields_identical'].values())}.",
          "- S0 = V2-INC reused: rounded primary, unrounded secondary and rounded inner scores reproduce stage RI exactly (checked per quarter and seed).",
          f"- S1 at init on {i['windows']} real 2020-Q4 training-side windows (seed 0): FiLM identity exact {i['film_identity_exact']}; "
          f"fusion gates exactly 1 {i['gates_exactly_one']}; EMA target = online wellness encoder {i['target_equals_online']}.",
          f"- Parameters (online trainable): S0 {res['parameter_counts']['S0']['online_trainable']:,}, S1 {res['parameter_counts']['S1']['online_trainable']:,} "
          f"(S1 parts: {', '.join(f'{k} {v:,}' for k, v in res['parameter_counts']['S1']['parts'].items())}).",
          "", "## 2. Selection on the inner slice (rounded MAE)", "", "| Arm | " + " | ".join(QUARTERS) + " | mean |", "|---|" + "---:|" * 5]
    for a in ORDER:
        L.append(f"| {LABEL[a]} | " + " | ".join(f6(x) for x in sel["inner_rounded_per_quarter"][a]) + f" | {f6(sel['inner_rounded_mean'][a])} |")
    for s in sel["steps"]:
        L.append(f"- {s['candidate']} vs current {s['against']}: inner gain {s['inner_gain']:+.5f} → {'accepted' if s['accepted'] else 'rejected'}")
    L += [f"- **S\\* = {sel['s_star']}**. {sel['outcome']}.", "", "## 3. Scores (mean over quarters)", "",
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
    bu = res["block_usage"]
    keys = list(bu[QUARTERS[0]])
    L += ["## Block usage of S1 (final encoders, evaluation windows, seed means)", "",
          "FiLM: mean |γ − 1| and mean |β| over observed days of the modality (0 = identity). Gates: 1 + tanh(·), 1 = neutral. "
          "Missing-token share: missing features among observed days of the modality.", "",
          "| Quarter | " + " | ".join(keys) + " |", "|---|" + "---:|" * len(keys)]
    L += [f"| {q} | " + " | ".join(f"{bu[q][k]:.4f}" for k in keys) + " |" for q in QUARTERS]
    L += ["", "## Learning curves and selection record", "", "| Arm | Quarter | best epoch per seed | epochs run | readout stop | blend weights (seed 0) |", "|---|---|---|---|---|---|"]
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
    return "\n".join(L) + "\n"


def main():
    phase = sys.argv[1]
    if phase == "smoke":
        out = Path(sys.argv[2])
        denied = run_tasks(out, True, [("2020-Q4", "S1", 0)])
        m = json.loads(fit_paths(out, "2020-Q4", "S1", 0)[0].read_text())
        log(f"smoke S1: front {m.get('front')}, inner {m['inner_score']:.5f}, seconds {m['seconds']}, block usage {m['inspect']['block_usage']}")
        log(f"smoke done; guard denials {denied}")
        return
    if phase != "run":
        raise SystemExit("phase: run | smoke DIR")
    WORK.mkdir(parents=True, exist_ok=True)
    RES.mkdir(parents=True, exist_ok=True)
    denied = run_tasks(WORK, False, [("2020-Q4", "S0", 0)])
    pre = precheck()
    (RES / "precheck.json").write_text(json.dumps(pre, indent=1), encoding="utf-8")
    log(f"checks: S0 retrained {pre['S0_retrained_vs_T14_2020Q4_s0']['passed']}; S1 identity at init {pre['S1_identity_at_init_2020Q4_s0']['passed']}")
    if not pre["passed"] or denied:
        log("STOP: checks failed" if not pre["passed"] else "STOP: guard denials")
        return
    denied = max(denied, run_tasks(WORK, False, [(q, "S1", s) for q in QUARTERS for s in SEEDS]))
    if denied:
        log("STOP: guard denials")
        return
    res = analyse(denied, pre)
    (RES / "results.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    (RES / "REPORT.md").write_text(report(res), encoding="utf-8")
    log(f"done: S* = {res['selection']['s_star']}; {res['selection']['outcome']}; promoted = {res['promoted']}")


if __name__ == "__main__":
    main()
