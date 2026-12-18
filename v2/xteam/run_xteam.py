"""XTEAM: cross-team check of the final V2 (protocol v2/protocols/XTEAM.md, amendments X-a..X-e).

8 team-quarter folds (A->B, B->A x 4 quarters); training side, inner slice and normalizer from the training team only;
evaluation on the other team. Arms (all fixed earlier): V2-INC (T-14), V1 final (T-7), T-28, N (T-28 + B2), L2
(supervised-only, L3), S1 (spec front end), each with the D0 readout; 7-day median and mean. Primary = rounded MAE
with the standard fold's answer grids (X-e) and training-team SDs; secondary = unrounded RMSE.
Confirmatory: X1 V2-INC - V1 final, X2 V2-INC - 7-day median (pooled CI excludes 0 and >= 6/8 folds < 0); X3 N - V2-INC
(both directions < 0 and pooled CI excludes 0). Unadjusted, plus a Holm line (X-c).

Fit caches: v2/_work/xteam/ (git-ignored). Aggregates: v2/results/xteam/.

Usage:  .venv-v2/bin/python -B -m v2.xteam.run_xteam run        (checks, transparency fit, 144 fits, analysis; resumable)
        .venv-v2/bin/python -B -m v2.xteam.run_xteam smoke DIR  (mechanics only: 3 epochs, 2020-Q4, both directions, seed 0)
"""
import hashlib
import json
import multiprocessing as mp
import re
import sys
import time
from pathlib import Path

import numpy as np

import v2  # noqa: F401  (paths)
from v2.stage_ri import frame as F
from v2.stage_t import run_t
from v2.stage_t.run_t import QUARTERS, SEEDS, ci_s, f6, fit_summary, log, sha, window_ids
from v2.xteam import folds as X

ROOT = run_t.ROOT
WORK = ROOT / "v2" / "_work" / "xteam"
RES = ROOT / "v2" / "results" / "xteam"
PROTOCOL = ROOT / "v2" / "protocols" / "XTEAM.md"
FINAL = ROOT / "v2" / "protocols" / "FINAL.md"

FIT_ARMS = {"V2INC": {"history": 14}, "V1F": {"history": 7}, "T28": {"history": 28},
            "N": {"history": 28, "baseline": "daily"}, "L2": {"history": 14, "objective": "supervised", "layer": "L3"},
            "S1": {"history": 14, "front": "spec"}}
TASK_ORDER = ("N", "T28", "S1", "V2INC", "L2", "V1F")        # slowest first
DIRS = tuple(X.direction_name(a, b) for a, b in X.DIRECTIONS)   # "A->B", "B->A"
TEAMS_OF = {X.direction_name(a, b): (a, b) for a, b in X.DIRECTIONS}
FOLDS = tuple(f"{d} {q}" for d in DIRS for q in QUARTERS)
SEL_KEYS = ("encoder_best_epoch", "encoder_epochs_run", "readout_stop_epoch", "blend_weights", "inner_score",
            "inner_fit_score", "train_score", "encoder_history")
_STATE = {}


def code_hashes():
    files = [*sorted((ROOT / "v2" / "xteam").glob("*.py")), *sorted((ROOT / "v2" / "stage_ri").glob("*.py")),
             *sorted((ROOT / "v2" / "stage_t").glob("*.py")), *sorted((ROOT / "v2" / "models").glob("*.py")),
             *sorted((ROOT / "v2" / "data").glob("*.py"))]
    return {str(f.relative_to(ROOT)): sha(f) for f in files}


def day():
    if "day" not in _STATE:
        from v2 import data as D
        _STATE["day"] = D.load()
    return _STATE["day"]


def team_fold(q, direction):
    """(FoldData, eval scaler) for direction "A->B" / "B->A" / "both"; cached per process."""
    key = (q, direction)
    if key not in _STATE:
        tr, ev = ("both", "both") if direction == "both" else TEAMS_OF[direction]
        _STATE[key] = X.team_fold(day(), q, tr, ev, history=28, with_eval_scaler=True)
    return _STATE[key]


def fit_paths(out, q, direction, arm, s, sub="fits"):
    base = Path(out) / sub / q / f"{direction.replace('->', 'to')}_{arm}_seed{s}"
    return base.with_suffix(".json"), base.with_suffix(".npz")


# ---------------------------------------------------------------- fits
def fit_task(task):
    q, direction, arm, seed, out, smoke = task
    guard = run_t.setup(out)
    from confirmation import metric
    from v2.models import recipe, spec_front
    sub = "precheck" if direction == "both" else "fits"
    jpath, npath = fit_paths(out, q, direction, arm, seed, sub)
    if jpath.exists() and npath.exists():
        return q, direction, arm, seed, "cached", guard["denied"]
    t = time.time()
    fd, _ = team_fold(q, direction)
    spec = dict(FIT_ARMS[arm])
    h = spec.pop("history")
    if spec.get("front") == "spec":
        spec["inspect"] = lambda a, x: {"block_usage": spec_front.block_usage(a, x)}
    plog = lambda *a: log(f"[{q} {direction} {arm} s{seed}]", *a)  # noqa: E731
    p, meta = recipe.fit_v1_final(fd, h, seed, max_epochs=3 if smoke else recipe.MAX_EPOCHS, log=plog, in_sample=True, **spec)
    if p.shape != (len(fd.eval), 7) or not np.isfinite(p).all():
        raise RuntimeError("bad predictions")
    sd = np.asarray(fd.scaler.wellness_scale, float)
    meta = {"quarter": q, "direction": direction, "arm": arm, "history": h, "seed": seed, "smoke": smoke,
            "eval_score_unrounded": float(metric.score(fd.eval.y_raw, p, fd.eval.athlete_id.astype(str), sd)),
            "n_train": int(len(fd.train)), "n_eval": int(len(fd.eval)),
            "seconds": round(time.time() - t, 1), "protocol_sha256": sha(PROTOCOL), **meta}
    npath.parent.mkdir(parents=True, exist_ok=True)
    np.savez(npath, prediction=p, window_id=window_ids(fd.eval))
    jpath.write_text(json.dumps(meta, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)), encoding="utf-8")
    plog(f"done in {meta['seconds']}s (best epoch {meta['encoder_best_epoch']}, inner {meta['inner_score']:.5f})")
    return q, direction, arm, seed, "fitted", guard["denied"]


def run_tasks(out, smoke, tasks):
    denied = 0
    log(f"{len(tasks)} tasks")
    with mp.get_context("spawn").Pool(4) as pool:
        for q, d, arm, seed, status, den in pool.imap_unordered(fit_task, [(*t, str(out), smoke) for t in tasks]):
            denied = max(denied, den)
            log(f"{q} {d} {arm} s{seed}: {status}")
    return denied


# ---------------------------------------------------------------- checks (§7)
def final_pin():
    text = FINAL.read_text(encoding="utf-8")
    pins = dict(re.findall(r"\| `(v2/[^`]+\.py)` \| `([0-9a-f]{64})` \|", text))
    got = {f: hashlib.sha256((ROOT / f).read_bytes()).hexdigest() for f in pins}
    return {"files": len(pins), "mismatched": [f for f in pins if got[f] != pins[f]], "passed": len(pins) == 11 and all(got[f] == pins[f] for f in pins)}


def standard_grids(q):
    """X-e: the standard fold's answer grids (both teams' training-side answers)."""
    fd, _ = team_fold(q, "both")
    return F.answer_grids(fd.train.y_raw)


def data_checks():
    guard = run_t.setup(WORK)
    from v2 import data as D
    out = {"final_code_pin": final_pin(), "grids": {}, "folds": {}, "transparency": {}}
    for q in QUARTERS:
        g = X.grid_check(day(), q)
        ref = D.load_fold(day(), D.fold(q), history=28)
        g["standard_equals_standard_fold"] = all(np.array_equal(a, b) for a, b in zip(standard_grids(q), F.answer_grids(ref.train.y_raw)))
        out["grids"][q] = g
        out["transparency"][q] = X.same_fold(team_fold(q, "both")[0], ref)
        for d in DIRS:
            tr, ev = TEAMS_OF[d]
            out["folds"][f"{d} {q}"] = X.invariants(team_fold(q, d)[0], tr, ev, day(), ref)
    out["grids_ok"] = all(g["integer_scales_identical"] and g["standard_equals_standard_fold"] for g in out["grids"].values())
    out["guard_denied"] = guard["denied"]
    out["passed"] = (out["final_code_pin"]["passed"] and all(out["transparency"].values()) and out["grids_ok"]
                     and all(c["passed"] for c in out["folds"].values()) and not guard["denied"])
    return out


def transparency_fit_check(out=WORK):
    ref_j, ref_n = run_t.fit_paths(run_t.WORK, "2020-Q4", 14, 0)
    ref = json.loads(ref_j.read_text())
    with np.load(ref_n) as z:
        ref_p, ref_w = z["prediction"], z["window_id"]
    jp, npz = fit_paths(out, "2020-Q4", "both", "V2INC", 0, "precheck")
    m = json.loads(jp.read_text())
    with np.load(npz) as z:
        p, w = z["prediction"], z["window_id"]
    c = {"predictions_identical": bool(np.array_equal(p, ref_p) and np.array_equal(w, ref_w)),
         "max_abs_prediction_diff": float(np.abs(p - ref_p).max()), "fields_identical": {k: m[k] == ref[k] for k in SEL_KEYS}}
    c["passed"] = c["predictions_identical"] and all(c["fields_identical"].values())
    return c


# ---------------------------------------------------------------- statistics
def pooled(per_fold):
    """One multiplicity matrix over the union of athletes; statistic = unweighted mean of the fold means (per draw).
    Returns (draws, combined summary from v2.stage_t.stats.combined)."""
    from v2.stage_t import stats as S
    union = sorted(set().union(*[set(v["athletes"]) for v in per_fold.values()]))
    pos = {a: i for i, a in enumerate(union)}
    M = S.multiplicities(len(union)).astype(float)
    draws = []
    for v in per_fold.values():
        Mq = M[:, [pos[a] for a in v["athletes"]]]
        tot = Mq.sum(1)
        draws.append((Mq @ np.asarray(v["athlete_delta"], float)) / np.where(tot > 0, tot, np.nan))
    return np.mean(draws, 0), S.combined(per_fold)


def boot_p(draws):
    d = np.asarray(draws, float)
    d = d[np.isfinite(d)]
    return float(min(1.0, 2 * min((d >= 0).mean(), (d <= 0).mean())))


def rule_x12(c):
    """X1/X2: pooled CI excludes 0 (below) and >= 6 of 8 folds < 0."""
    return bool(c["combined_ci"][1] < 0 and c["folds_favouring_first"] >= 6)


def rule_x3(c, direction_means):
    """X3 (DECISIONS 16, X-a): both direction means < 0 and pooled CI excludes 0 (below)."""
    return bool(all(v < 0 for v in direction_means.values()) and c["combined_ci"][1] < 0)


def holm(pvals, alpha=0.05):
    """Holm step-down: {name: rejected}."""
    order = sorted(pvals, key=lambda k: pvals[k])
    out, stop = {}, False
    for i, k in enumerate(order):
        rej = (not stop) and pvals[k] <= alpha / (len(order) - i)
        stop = stop or not rej
        out[k] = bool(rej)
    return out


# ---------------------------------------------------------------- analysis
ARMS = ("V2INC", "V1F", "median", "r7", "N", "T28", "L2", "S1")
LABEL = {"V2INC": "V2-INC (final V2)", "V1F": "V1 final (T-7)", "median": "7-day median", "r7": "7-day mean",
         "N": "N = T-28 + B2", "T28": "T-28", "L2": "L2 supervised-only", "S1": "S1 spec front end"}
CONFIRM = (("X1: V2-INC - V1 final", "V2INC", "V1F"), ("X2: V2-INC - 7-day median", "V2INC", "median"),
           ("X3: N - V2-INC", "N", "V2INC"))
DESCRIPTIVE = (("D15: T-28 - V2-INC", "T28", "V2INC"), ("JEPA value: L2 - L0 (= L2 - V2-INC)", "L2", "V2INC"),
               ("S1 - V2-INC", "S1", "V2INC"), ("V2-INC - 7-day mean", "V2INC", "r7"), ("V1 final - 7-day median", "V1F", "median"),
               ("N - T-28", "N", "T28"))
RULES = run_t.RULES


def load_fold_arm(q, d, arm, fd, ev_scaler, out=WORK):
    from v2.stage_dc import run_dc
    if arm == "median":
        return [run_dc.rolling_median_7d(fd.eval, ev_scaler)], None
    if arm == "r7":
        return [np.asarray(fd.eval.baseline_raw, float)], None
    ids = window_ids(fd.eval)
    preds, metas = [], []
    for s in SEEDS:
        jp, npz = fit_paths(out, q, d, arm, s)
        with np.load(npz, allow_pickle=False) as z:
            if not np.array_equal(z["window_id"], ids):
                raise RuntimeError(f"STOP: {q} {d} {arm} s{s}: evaluation keys differ")
            preds.append(z["prediction"])
        metas.append(json.loads(jp.read_text()))
    return preds, metas


def analyse(denied, pre, out=WORK):
    from confirmation import metric
    from v2.stage_t import stats as S
    res = {"protocol_sha256": sha(PROTOCOL), "code_sha256": code_hashes(), "guard_denied": denied, "precheck": pre,
           "configurations": "none new (no selection; DECISIONS 14, 16)", "folds": {}}
    names = [c[0] for c in CONFIRM + DESCRIPTIVE] + ["transfer: V2-INC cross - standard", "transfer: V1 final cross - standard"]
    perf = {(n, m): {} for n in names for m in ("primary", "secondary")}
    for q in QUARTERS:
        g_std = standard_grids(q)
        std_fd, _ = team_fold(q, "both")
        std_pred = {a: run_t.load_arm(q, t, std_fd)[0] for a, t in (("V2INC", "T14"), ("V1F", "T7"))}
        std_ids = window_ids(std_fd.eval)
        for d in DIRS:
            key = f"{d} {q}"
            fd, ev_scaler = team_fold(q, d)
            y, ids, sd = fd.eval.y_raw, fd.eval.athlete_id.astype(str), np.asarray(fd.scaler.wellness_scale, float)
            base = np.asarray(fd.eval.baseline_raw, float)
            g_team = F.answer_grids(fd.train.y_raw)
            athletes = np.unique(ids)
            mult = S.multiplicities(len(athletes))
            thr = S.tercile_thresholds(fd.train.y_raw, fd.train.baseline_raw, sd)
            labels = {"sd_rule": S.sd_rule(y, base, sd), "tercile_rule": S.tercile_rule(y, base, sd, thr)}
            labels["v1_window_rule"], _ = S.v1_window_rule(y, base, sd)
            fo = {"n_eval": int(len(y)), "eval_athletes": int(len(athletes)), "n_train": int(len(fd.train)),
                  "train_athletes": int(len(np.unique(fd.train.athlete_id))), "arms": {}, "contrasts": {}, "swing": {}, "fits": {}}
            comp = {}

            def score_arm(preds):
                rp = [F.round_to_answers(p, g_std) for p in preds]
                cp, cs = [], []
                for p, r in zip(preds, rp):
                    a, c1 = metric.athlete_composites(y, r, ids, sd)
                    a2, c2 = F.rmse_composites(y, p, ids, sd)
                    assert np.array_equal(np.asarray(a).astype(str), athletes) and np.array_equal(a2, athletes)
                    cp.append(c1); cs.append(c2)
                return rp, {"primary": np.mean(cp, 0), "secondary": np.mean(cs, 0)}

            for arm in ARMS:
                preds, metas = load_fold_arm(q, d, arm, fd, ev_scaler, out)
                rp, comp[arm] = score_arm(preds)
                prim = [float(metric.score(y, r, ids, sd)) for r in rp]
                sec = [F.rmse_score(y, p, ids, sd) for p in preds]
                rt = [F.round_to_answers(p, g_team) for p in preds]
                ds = [S.dispersion(y, p, ids) for p in preds]
                fo["arms"][arm] = {"primary": float(np.mean(prim)), "primary_per_seed": prim, "secondary": float(np.mean(sec)), "secondary_per_seed": sec,
                                   "mae_unrounded": float(np.mean([metric.score(y, p, ids, sd) for p in preds])),
                                   "primary_per_variable": np.mean([metric.per_variable(y, r, ids, sd) for r in rp], 0).tolist(),
                                   "secondary_per_variable": np.mean([F.rmse_per_variable(y, p, ids, sd) for p in preds], 0).tolist(),
                                   "bias_share_unrounded": float(np.mean([S.bias_share(y, p, ids, sd)[0] for p in preds])),
                                   "within_athlete_sd_ratio": [float(np.mean([dd[i]["within_athlete_sd_ratio"] for dd in ds])) for i in range(7)],
                                   "grid_sensitivity": {"sleep_predictions_rounding_differently_per_seed": [int((a[:, 2] != b[:, 2]).sum()) for a, b in zip(rp, rt)],
                                                        "primary_change_team_minus_standard": float(np.mean([metric.score(y, r, ids, sd) for r in rt]) - np.mean(prim))}}
                for rule, bins in RULES.items():
                    st = S.mean_bin_stats([S.bin_stats(y, r, ids, sd, labels[rule], len(bins)) for r in rp])
                    fo["swing"].setdefault(rule, {})[arm] = {n: v for n, v in zip(bins, st)}
                if metas is not None:
                    fo["fits"][arm] = [fit_summary(m) | ({"block_usage": m["inspect"]["block_usage"]} if arm == "S1" else {}) for m in metas]
            # transfer cost: standard (both-teams) fits restricted to this fold's scored team, same grids and SDs
            sel = np.isin(std_ids, window_ids(fd.eval))
            if not np.array_equal(std_ids[sel], window_ids(fd.eval)):
                raise RuntimeError(f"STOP: {key}: standard keys do not align with the scored team")
            for arm in ("V2INC", "V1F"):
                _, comp[f"std_{arm}"] = score_arm([p[sel] for p in std_pred[arm]])
                fo["arms"][arm]["standard_fit_primary"] = float(comp[f"std_{arm}"]["primary"].mean())
                fo["arms"][arm]["standard_fit_secondary"] = float(comp[f"std_{arm}"]["secondary"].mean())
            pairs = list(CONFIRM + DESCRIPTIVE) + [("transfer: V2-INC cross - standard", "V2INC", "std_V2INC"),
                                                   ("transfer: V1 final cross - standard", "V1F", "std_V1F")]
            for n, a, b in pairs:
                for m in ("primary", "secondary"):
                    diff = comp[a][m] - comp[b][m]
                    perf[(n, m)][key] = {"athletes": athletes.tolist(), "athlete_delta": diff.tolist(),
                                         "delta": float(comp[a][m].mean() - comp[b][m].mean()), "ci": S.ci(diff, mult)}
                    fo["contrasts"][f"{n} [{m}]"] = {"delta": perf[(n, m)][key]["delta"], "ci": perf[(n, m)][key]["ci"]}
            res["folds"][key] = fo
    res["pooled"], pvals, dirmeans = {}, {}, {}
    for n in names:
        for m in ("primary", "secondary"):
            draws, c = pooled(perf[(n, m)])
            c["label"] = "descriptive"
            c["folds_favouring_first"] = c.pop("quarters_favouring_first")
            c["folds_favouring_second"] = c.pop("quarters_favouring_second")
            c["per_fold"] = c.pop("per_quarter")
            c["direction_mean_delta"] = {d: float(np.mean([perf[(n, m)][f"{d} {q}"]["delta"] for q in QUARTERS])) for d in DIRS}
            c["direction_ci"] = {d: pooled({k: v for k, v in perf[(n, m)].items() if k.startswith(d)})[1]["combined_ci"] for d in DIRS}
            c["bootstrap_p"] = boot_p(draws)
            res["pooled"][f"{n} [{m}]"] = c
    for n, _, _ in CONFIRM:
        c = res["pooled"][f"{n} [primary]"]
        robust = rule_x3(c, c["direction_mean_delta"]) if n.startswith("X3") else rule_x12(c)
        c["label"] = "robust" if robust else ("not robust (comparator better)" if c["combined_ci"][0] > 0 else "not robust")
        pvals[n] = c["bootstrap_p"]
    h = holm(pvals)
    res["holm"] = {}
    for n, _, _ in CONFIRM:
        c = res["pooled"][f"{n} [primary]"]
        side = rule_x3(c, c["direction_mean_delta"]) if n.startswith("X3") else rule_x12(c)
        res["holm"][n] = {"bootstrap_p": pvals[n], "holm_rejected": h[n], "robust_after_holm": bool(h[n] and side)}
    res["representation_level"] = {}
    for n in names:
        p, s = res["pooled"][f"{n} [primary]"], res["pooled"][f"{n} [secondary]"]
        neg = p["combined_ci"][1] < 0 and s["combined_ci"][1] < 0
        pos = p["combined_ci"][0] > 0 and s["combined_ci"][0] > 0
        res["representation_level"][n] = ("yes (favours first)" if neg else ("yes (favours second)" if pos else "no")) + \
            (" — secondary vs median: median is not RMSE-optimal" if n.endswith("median") else "")
    mf = lambda f, keys=FOLDS: float(np.mean([f(res["folds"][k]) for k in keys]))  # noqa: E731
    res["mean_over_folds"] = {}
    for arm in ARMS:
        r = {k: mf(lambda o: o["arms"][arm][k]) for k in ("primary", "secondary", "mae_unrounded", "bias_share_unrounded")}
        for d in DIRS:
            ks = [f"{d} {q}" for q in QUARTERS]
            r[f"primary_{d}"] = mf(lambda o: o["arms"][arm]["primary"], ks)
            r[f"secondary_{d}"] = mf(lambda o: o["arms"][arm]["secondary"], ks)
        nseed = len(res["folds"][FOLDS[0]]["arms"][arm]["primary_per_seed"])
        r["primary_per_seed"] = [mf(lambda o: o["arms"][arm]["primary_per_seed"][i]) for i in range(nseed)]
        r["secondary_per_seed"] = [mf(lambda o: o["arms"][arm]["secondary_per_seed"][i]) for i in range(nseed)]
        for k in ("primary_per_variable", "secondary_per_variable", "within_athlete_sd_ratio"):
            r[k] = np.mean([res["folds"][f]["arms"][arm][k] for f in FOLDS], 0).tolist()
        gs = [res["folds"][f]["arms"][arm]["grid_sensitivity"] for f in FOLDS]
        r["grid_sensitivity"] = {"sleep_predictions_rounding_differently_total_per_seed_mean": float(np.mean([np.mean(g["sleep_predictions_rounding_differently_per_seed"]) for g in gs]) * len(FOLDS)),
                                 "sleep_predictions_total": int(sum(res["folds"][f]["n_eval"] for f in FOLDS)),
                                 "primary_change_mean_over_folds": float(np.mean([g["primary_change_team_minus_standard"] for g in gs]))}
        res["mean_over_folds"][arm] = r
    res["swing_mean_over_folds"] = {rule: {arm: {n: {k: mf(lambda o: o["swing"][rule][arm][n][k]) for k in ("mae", "share_of_error")}
                                                 for n in bins} for arm in ARMS} for rule, bins in RULES.items()}
    return res


def report(res):
    T = F.TARGETS
    P = res["pooled"]
    L = ["# XTEAM: cross-team check of the final V2", "",
         f"Protocol `v2/protocols/XTEAM.md` (sha256 `{res['protocol_sha256'][:16]}…`, amendments X-a..X-e). Development data only "
         f"(≤ 2021-09-30). Guard denials: {res['guard_denied']}. 8 team-quarter folds (A→B, B→A × 4 quarters): training side, inner "
         "slice and normalizer from the training team only; the other team scored. Primary = equal-athlete standardized MAE of rounded "
         "predictions (standard fold answer grids, X-e; training-team SDs); secondary = equal-athlete standardized RMSE of unrounded "
         "predictions. Seeds 0/1/2 scored separately and averaged; readout seed 0. Pooled CI: one multiplicity matrix over the union of "
         "athletes, unweighted mean of the 8 fold means. No configuration is new and nothing is selected. X3 is weaker evidence "
         "(DECISIONS 16). On the secondary metric, contrasts vs the 7-day median are labelled (the median is not RMSE-optimal).", "",
         "## Outcome (confirmatory, primary metric, unadjusted)", ""]
    for n, _, _ in CONFIRM:
        c = P[f"{n} [primary]"]
        dm = ", ".join(f"{d} {v:+.4f}" for d, v in c["direction_mean_delta"].items())
        L.append(f"- **{n}**: pooled Δ {c['mean_delta']:+.4f} {ci_s(c['combined_ci'])}; folds < 0: {c['folds_favouring_first']}/8; "
                 f"directions: {dm} → **{c['label']}**.")
    L += ["", "X1–X3 are reported unadjusted, as pre-registered. Holm-adjusted (family X1–X3, α = 0.05, bootstrap p = 2 × min tail share; "
          "the fold / direction part of each rule unchanged): " + "; ".join(
              f"{n.split(':')[0]} p = {v['bootstrap_p']:.4f} → {'robust' if v['robust_after_holm'] else 'not robust'}" for n, v in res["holm"].items()) + ".", "",
          "## 1. Checks (§7)", ""]
    pre = res["precheck"]
    dc, tf = pre["data"], pre["transparency_fit"]
    L += [f"- FINAL.md code pin: {dc['final_code_pin']['passed']} ({dc['final_code_pin']['files']} files).",
          f"- Fold builder with both teams = standard fold (all quarters): {all(dc['transparency'].values())}; transparency fit (2020-Q4, seed 0) vs "
          f"cached T-14: predictions identical {tf['predictions_identical']} (max diff {tf['max_abs_prediction_diff']:.3g}), fields identical "
          f"{all(tf['fields_identical'].values())}.",
          f"- Team-fold invariants (8 folds): {all(c['passed'] for c in dc['folds'].values())}.",
          f"- Answer grids (X-e): integer scales identical for both teams and grids = standard fold grids: {dc['grids_ok']}. sleep_duration ranges "
          "(Team A / Team B / standard): " + "; ".join(f"{q} {g['targets']['sleep_duration']['TeamA_range']} / {g['targets']['sleep_duration']['TeamB_range']} / "
                                                        f"{g['targets']['sleep_duration']['standard_range']}" for q, g in dc["grids"].items()) + ".", "",
          "| Fold | train windows (athletes) | scored windows (athletes) |", "|---|---:|---:|"]
    L += [f"| {k} | {res['folds'][k]['n_train']} ({res['folds'][k]['train_athletes']}) | {res['folds'][k]['n_eval']} ({res['folds'][k]['eval_athletes']}) |" for k in FOLDS]
    L += ["", "## 2. Scores (mean over the 8 folds; per direction)", "",
          "| Arm | primary | per seed | A→B | B→A | MAE unrounded | secondary | A→B | B→A |", "|---|---:|---|---:|---:|---:|---:|---:|---:|"]
    for arm in ARMS:
        m = res["mean_over_folds"][arm]
        L.append(f"| {LABEL[arm]} | **{f6(m['primary'])}** | {', '.join(f6(x) for x in m['primary_per_seed'])} | {f6(m['primary_A->B'])} | "
                 f"{f6(m['primary_B->A'])} | {f6(m['mae_unrounded'])} | {f6(m['secondary'])} | {f6(m['secondary_A->B'])} | {f6(m['secondary_B->A'])} |")
    L += ["", "Per fold, primary (secondary):", "", "| Arm | " + " | ".join(FOLDS) + " |", "|---|" + "---:|" * 8]
    for arm in ARMS:
        L.append(f"| {LABEL[arm]} | " + " | ".join(f"{res['folds'][k]['arms'][arm]['primary']:.4f} ({res['folds'][k]['arms'][arm]['secondary']:.4f})" for k in FOLDS) + " |")
    L += ["", "## 3. Contrasts (Δ = first − second; negative favours the first)", "",
          "| Contrast | metric | A→B mean Δ [CI] | B→A mean Δ [CI] | pooled Δ | pooled 95% CI | folds < 0 | label |", "|---|---|---|---|---:|---|---:|---|"]
    for key, c in P.items():
        n, m = key.rsplit(" [", 1)
        m = m[:-1] + (" (median not RMSE-optimal)" if m.startswith("secondary") and n.endswith("median") else "")
        dd = [f"{c['direction_mean_delta'][d]:+.4f} {ci_s(c['direction_ci'][d])}" for d in DIRS]
        L.append(f"| {n} | {m} | {dd[0]} | {dd[1]} | {c['mean_delta']:+.4f} | {ci_s(c['combined_ci'])} | {c['folds_favouring_first']}/8 | {c['label']} |")
    L += ["", "Per-fold Δ (primary):", "", "| Contrast | " + " | ".join(FOLDS) + " |", "|---|" + "---|" * 8]
    for key, c in P.items():
        if key.endswith("[primary]"):
            L.append(f"| {key[:-10]} | " + " | ".join(f"{c['per_fold'][k]['delta']:+.4f}" for k in FOLDS) + " |")
    L += ["", "Representation-level (pooled CI excludes 0 in the same direction on both metrics):", ""]
    L += [f"- {n}: {v}" for n, v in res["representation_level"].items()]
    L += ["", "## 4. Transfer cost (descriptive)", "",
          "Cross-team fit minus the standard (both-teams) stage-T fit of the same quarter, on the same scored-team windows, same grids and SDs "
          "(positive = cost of not having seen the scored team). See the `transfer:` rows above.", "",
          "| Arm | cross-team primary | standard-fit primary | cross-team secondary | standard-fit secondary |", "|---|---:|---:|---:|---:|"]
    for arm in ("V2INC", "V1F"):
        L.append(f"| {LABEL[arm]} | {np.mean([res['folds'][k]['arms'][arm]['primary'] for k in FOLDS]):.4f} | "
                 f"{np.mean([res['folds'][k]['arms'][arm]['standard_fit_primary'] for k in FOLDS]):.4f} | "
                 f"{np.mean([res['folds'][k]['arms'][arm]['secondary'] for k in FOLDS]):.4f} | "
                 f"{np.mean([res['folds'][k]['arms'][arm]['standard_fit_secondary'] for k in FOLDS]):.4f} |")
    L += ["", "## 5. Grid sensitivity (X-e, descriptive)", "",
          "Sleep_duration predictions that would round differently under the training team's own grid, and the primary-score change "
          "(training-team grid − standard grid).", "", "| Arm | predictions rounding differently (sum over folds, seed mean) | of scored windows | Δ primary (mean over folds) |", "|---|---:|---:|---:|"]
    for arm in ARMS:
        g = res["mean_over_folds"][arm]["grid_sensitivity"]
        L.append(f"| {LABEL[arm]} | {g['sleep_predictions_rounding_differently_total_per_seed_mean']:.1f} | {g['sleep_predictions_total']} | {g['primary_change_mean_over_folds']:+.6f} |")
    for key, title in (("primary_per_variable", "Per-target primary (rounded MAE / SD)"), ("secondary_per_variable", "Per-target secondary (RMSE / SD)"),
                       ("within_athlete_sd_ratio", "Within-athlete SD ratio, prediction / truth (unrounded)")):
        L += ["", f"## {title}, mean over folds", "", "| Arm | " + " | ".join(T) + " |", "|---|" + "---:|" * 7]
        for arm in ARMS:
            L.append(f"| {LABEL[arm]} | " + " | ".join(f"{x:.4f}" for x in res["mean_over_folds"][arm][key]) + " |")
    L += ["", "## Athlete-bias share of MSE (unrounded)", "", "| Arm | bias share |", "|---|---:|"]
    L += [f"| {LABEL[a]} | {100 * res['mean_over_folds'][a]['bias_share_unrounded']:.2f}% |" for a in ARMS]
    L += ["", "## Swing vs stable (rounded predictions; mean over folds)", ""]
    desc = {"sd_rule": "Rule 1: |y − 7-day mean| ≥ 1 training SD", "tercile_rule": "Rule 2: per-target terciles, training-side thresholds",
            "v1_window_rule": "Rule 3: V1 diagnostic, window mean over targets, evaluation terciles"}
    for rule, bins in RULES.items():
        L += [f"**{desc[rule]}**", "", "| Arm | " + " | ".join(f"{n} MAE | {n} share" for n in bins) + " |", "|---|" + "---:|---:|" * len(bins)]
        for arm in ARMS:
            v = res["swing_mean_over_folds"][rule][arm]
            L.append(f"| {LABEL[arm]} | " + " | ".join(f"{v[n]['mae']:.4f} | {100 * v[n]['share_of_error']:.1f}%" for n in bins) + " |")
        L.append("")
    L += ["## Selection record per fold (training team's inner slice)", "", "| Arm | Fold | best epoch per seed | readout stop | blend weights (seed 0) |", "|---|---|---|---|---|"]
    for arm in FIT_ARMS:
        for k in FOLDS:
            fs = res["folds"][k]["fits"][arm]
            L.append(f"| {arm} | {k} | {', '.join(str(f['encoder_best_epoch']) for f in fs)} | {', '.join(str(f['readout_stop_epoch']) for f in fs)} | {fs[0]['blend_weights']} |")
    return "\n".join(L) + "\n"


def precheck_worker():
    return data_checks()


def main():
    phase = sys.argv[1]
    if phase == "smoke":
        out = Path(sys.argv[2])
        denied = run_tasks(out, True, [("2020-Q4", d, a, 0) for a in TASK_ORDER for d in DIRS])
        for a in TASK_ORDER:
            for d in DIRS:
                m = json.loads(fit_paths(out, "2020-Q4", d, a, 0)[0].read_text())
                log(f"smoke {d} {a}: H {m['history']}, n_train {m['n_train']}, n_eval {m['n_eval']}, inner {m['inner_score']:.5f}, seconds {m['seconds']}")
        log(f"smoke done; guard denials {denied}")
        return
    if phase != "run":
        raise SystemExit("phase: run | smoke DIR")
    WORK.mkdir(parents=True, exist_ok=True)
    RES.mkdir(parents=True, exist_ok=True)
    with mp.get_context("spawn").Pool(1) as pool:      # the write guard is installed in the worker only
        dc = pool.apply(precheck_worker)
    pre = {"data": dc}
    log(f"data checks: code pin {dc['final_code_pin']['passed']}; transparency {all(dc['transparency'].values())}; "
        f"fold invariants {all(c['passed'] for c in dc['folds'].values())}; grids (X-e) {dc['grids_ok']}; guard denials {dc['guard_denied']}")
    if not dc["passed"]:
        (RES / "precheck.json").write_text(json.dumps(pre, indent=1), encoding="utf-8")
        log("STOP: data checks failed")
        return
    denied = run_tasks(WORK, False, [("2020-Q4", "both", "V2INC", 0)])
    pre["transparency_fit"] = transparency_fit_check()
    pre["passed"] = dc["passed"] and pre["transparency_fit"]["passed"] and not denied
    (RES / "precheck.json").write_text(json.dumps(pre, indent=1), encoding="utf-8")
    log(f"transparency fit: passed {pre['transparency_fit']['passed']}")
    if not pre["passed"]:
        log("STOP: checks failed" if not denied else "STOP: guard denials")
        return
    tasks = [(q, d, a, s) for a in TASK_ORDER for q in reversed(QUARTERS) for d in DIRS for s in SEEDS]
    denied = max(denied, run_tasks(WORK, False, tasks))
    if denied:
        log("STOP: guard denials")
        return
    res = analyse(denied, pre)
    (RES / "results.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    (RES / "REPORT.md").write_text(report(res), encoding="utf-8")
    log("done: " + "; ".join(f"{n}: {res['pooled'][n + ' [primary]']['label']}" for n, _, _ in CONFIRM))


if __name__ == "__main__":
    main()
