"""Stage T: history length 7 / 14 / 28 with the V1 final recipe (protocol v2/protocols/T.md, amendments A1-A4).

Phase 1 trains T-7 (4 quarters x 3 seeds) and checks the fidelity gate against R0 V1 final (|delta quarter mean| <=
0.002 on every quarter). Only if it passes, phase 2 trains T-14 and T-28. Then the analysis (§5-§7, A1-A4).
Fit caches (per-window predictions, window ids) go to v2/_work/t/ (git-ignored); only aggregates go to v2/results/t/.
V1 imports: devdata, confirmation.metric, confirmation.bootstrap only. R0 comparator fits are read from v2/_work/r0/.

Usage:  .venv-v2/bin/python -B -m v2.stage_t.run_t run        (resumable)
        .venv-v2/bin/python -B -m v2.stage_t.run_t smoke DIR  (mechanics only: 3 encoder epochs, 2020-Q4, seed 0)
"""
import hashlib
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import numpy as np

import v2  # noqa: F401  (paths)

ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT / "v2" / "_work" / "t"
R0 = ROOT / "v2" / "_work" / "r0" / "fits"
R0_RESULTS = ROOT / "v2" / "results" / "r0" / "results.json"
RES = ROOT / "v2" / "results" / "t"
PROTOCOL = ROOT / "v2" / "protocols" / "T.md"
QUARTERS = ("2020-Q4", "2021-Q1", "2021-Q2", "2021-Q3")
SEEDS = (0, 1, 2)
HS = (7, 14, 28)
GATE = 0.002
DENY_READ_PARTS = ("final_test", "predictions_validation", "validation_predictions", "representations_", "predictions_test")
T0 = time.time()
_STATE = {}


def log(*a):
    print(f"[{time.time() - T0:8.1f}s]", *a, flush=True)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def code_hashes():
    files = [*sorted((ROOT / "v2" / "stage_t").glob("*.py")), *sorted((ROOT / "v2" / "models").glob("*.py")),
             *sorted((ROOT / "v2" / "data").glob("*.py"))]
    return {str(f.relative_to(ROOT)): sha(f) for f in files}


# ---------------------------------------------------------------- per-process setup
def install_guard(out):
    """Audit hook: inside the repository, writes only under `out`; no raw-data or forbidden-name reads."""
    root, out = ROOT.resolve(), Path(out).resolve()
    raw = (ROOT / "data").resolve()
    counters = {"denied": 0}

    def hook(event, args):
        if event != "open" or not isinstance(args[0], (str, bytes, os.PathLike)):
            return
        try:
            p = Path(os.fsdecode(args[0])).resolve()
        except Exception:
            return
        if not p.is_relative_to(root):
            return
        mode, flags = args[1], args[2]
        writing = (isinstance(mode, str) and any(c in mode for c in "wax+")) or bool(
            (flags or 0) & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND))
        if writing and not p.is_relative_to(out):
            counters["denied"] += 1
            raise PermissionError(f"stage-T guard: write outside {out} refused: {p}")
        if any(part in str(p).lower() for part in DENY_READ_PARTS) or p.is_relative_to(raw):
            counters["denied"] += 1
            raise PermissionError(f"stage-T guard: forbidden read: {p}")

    sys.addaudithook(hook)
    return counters


def setup(out):
    from v2.models import recipe
    recipe.set_determinism()
    if "guard" not in _STATE:
        _STATE["guard"] = install_guard(out)
    return _STATE["guard"]


def fold_data(q):
    key = ("fold", q)
    if key not in _STATE:
        from v2 import data as D
        if "day" not in _STATE:
            _STATE["day"] = D.load()
        _STATE[key] = D.load_fold(_STATE["day"], D.fold(q), history=28)
    return _STATE[key]


def window_ids(ws):
    return np.array([f"{a}|{d}" for a, d in zip(ws.athlete_id, ws.target_date.astype(str))])


def fit_paths(out, q, h, s):
    base = Path(out) / "fits" / q / f"T{h}_seed{s}"
    return base.with_suffix(".json"), base.with_suffix(".npz")


# ---------------------------------------------------------------- fitting
def fit_task(task):
    q, h, seed, out, smoke = task
    guard = setup(out)
    from confirmation import metric
    from v2.models import recipe
    jpath, npath = fit_paths(out, q, h, seed)
    if jpath.exists() and npath.exists():
        return q, h, seed, "cached", guard["denied"]
    t = time.time()
    fd = fold_data(q)
    plog = lambda *a: log(f"[{q} T{h} s{seed}]", *a)  # noqa: E731
    p, meta = recipe.fit_v1_final(fd, h, seed, max_epochs=3 if smoke else recipe.MAX_EPOCHS, log=plog, in_sample=True)
    if p.shape != (len(fd.eval), 7) or not np.isfinite(p).all():
        raise RuntimeError("bad predictions")
    sd = np.asarray(fd.scaler.wellness_scale, float)
    score = float(metric.score(fd.eval.y_raw, p, fd.eval.athlete_id.astype(str), sd))
    meta = {"quarter": q, "history": h, "seed": seed, "eval_score": score, "seconds": round(time.time() - t, 1),
            "smoke": smoke, "protocol_sha256": sha(PROTOCOL), **meta}
    jpath.parent.mkdir(parents=True, exist_ok=True)
    np.savez(npath, prediction=p, window_id=window_ids(fd.eval))
    jpath.write_text(json.dumps(meta, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)), encoding="utf-8")
    plog(f"done in {meta['seconds']}s (best epoch {meta['encoder_best_epoch']}, inner {meta['inner_score']:.5f})")
    return q, h, seed, "fitted", guard["denied"]


def run_tasks(out, smoke, tasks):
    ctx = mp.get_context("spawn")
    denied = 0
    log(f"{len(tasks)} tasks")
    with ctx.Pool(4, maxtasksperchild=None) as pool:
        for q, h, seed, status, den in pool.imap_unordered(fit_task, [(*t, str(out), smoke) for t in tasks]):
            denied = max(denied, den)
            log(f"{q} T{h} s{seed}: {status}")
    return denied


def tasks_for(hs):
    # longest histories first within a phase (better packing on 4 workers)
    return [(q, h, s) for h in sorted(hs, reverse=True) for q in QUARTERS for s in SEEDS]


# ---------------------------------------------------------------- loading fits
def load_arm(q, arm, fd):
    """arm in T7/T14/T28 (stage T), v1_final / concat_blend (R0), r7. Returns (preds list, metas list)."""
    ids = window_ids(fd.eval)
    if arm == "r7":
        return [np.asarray(fd.eval.baseline_raw, float)], [{}]
    preds, metas = [], []
    for s in SEEDS:
        if arm.startswith("T"):
            jp, npz = fit_paths(WORK, q, int(arm[1:]), s)
            strip = lambda w: w  # noqa: E731
        else:
            name = {"v1_final": "aux_0.3", "concat_blend": "concat_blend"}[arm]
            jp, npz = R0 / q / f"{name}_seed{s}.json", R0 / q / f"{name}_seed{s}.npz"
            strip = lambda w: np.array([x.rsplit("|", 1)[0] for x in w])  # noqa: E731  ('|H7' suffix)
        with np.load(npz, allow_pickle=False) as z:
            if not np.array_equal(strip(z["window_id"]), ids):
                raise RuntimeError(f"STOP: {q} {arm} s{s}: evaluation keys differ from the stage-T keys")
            preds.append(z["prediction"])
        metas.append(json.loads(jp.read_text()))
    return preds, metas


# ---------------------------------------------------------------- fidelity gate
SEL_KEYS = ("encoder_best_epoch", "readout_stop_epoch", "blend_weights")


def gate():
    from confirmation import metric
    out = {"tolerance": GATE, "quarters": {}, "passed": True}
    for q in QUARTERS:
        fd = fold_data(q)
        y, ids, sd = fd.eval.y_raw, fd.eval.athlete_id.astype(str), np.asarray(fd.scaler.wellness_scale, float)
        pt, mt = load_arm(q, "T7", fd)
        pr, mr = load_arm(q, "v1_final", fd)
        st = [float(metric.score(y, p, ids, sd)) for p in pt]
        sr = [float(metric.score(y, p, ids, sd)) for p in pr]
        d = float(np.mean(st) - np.mean(sr))
        out["quarters"][q] = {
            "t7_score": float(np.mean(st)), "v1_final_score": float(np.mean(sr)), "delta_quarter_mean": d,
            "per_seed_delta": [a - b for a, b in zip(st, sr)],
            "max_abs_prediction_diff_raw_units": float(max(np.abs(a - b).max() for a, b in zip(pt, pr))),
            "selection_identical": [all(a[k] == b[k] for k in SEL_KEYS) for a, b in zip(mt, mr)],
            "inner_score_diff": [a["inner_score"] - b["inner_score"] for a, b in zip(mt, mr)],
            "passed": abs(d) <= GATE}
        out["passed"] &= abs(d) <= GATE
    return out


# ---------------------------------------------------------------- analysis
ARMS = ("T7", "T14", "T28", "v1_final", "concat_blend", "r7")
CONTRASTS = [("T7 - V1 final (fidelity)", "T7", "v1_final"),
             ("T14 - V1 final", "T14", "v1_final"), ("T28 - V1 final", "T28", "v1_final"), ("T28 - T14", "T28", "T14"),
             ("T14 - concat+blend", "T14", "concat_blend"), ("T28 - concat+blend", "T28", "concat_blend"),
             ("T14 - 7-day mean", "T14", "r7"), ("T28 - 7-day mean", "T28", "r7")]
RULES = {"sd_rule": ("stable", "swing"), "tercile_rule": ("stable", "middle", "big swing"),
         "v1_window_rule": ("stable", "middle", "big swing")}


def nys_counts(fd):
    out = {}
    for h in HS:
        nys = np.concatenate([fd.train.last(h).not_yet_seen, fd.eval.last(h).not_yet_seen])
        out[str(h)] = {"share_windows_with_nys": float(nys.any(1).mean()), "mean_nys_days": float(nys.sum(1).mean())}
    return out


def fit_summary(m):
    hist = m.get("encoder_history", [])
    return {"encoder_best_epoch": m["encoder_best_epoch"], "encoder_epochs_run": m["encoder_epochs_run"],
            "encoder_inner_probe": m["encoder_inner_probe"], "readout_stop_epoch": m["readout_stop_epoch"],
            "blend_weights": m["blend_weights"], "inner_score": m["inner_score"], "inner_fit_score": m.get("inner_fit_score"),
            "train_score": m.get("train_score"), "train_inner_gap": m.get("train_inner_gap"), "seconds": m.get("seconds"),
            "learning_curve": {"train_loss": [r["train_loss"] for r in hist],
                               "inner_probe": {str(r["epoch"]): r["inner_probe"] for r in hist if "inner_probe" in r}}}


def analyse(denied, gate_res):
    from confirmation import metric
    from v2.models import v1_front
    from v2.stage_t import stats as S
    r0 = json.loads(R0_RESULTS.read_text())
    out = {"protocol_sha256": sha(PROTOCOL), "code_sha256": code_hashes(), "guard_denied": denied, "gate": gate_res,
           "parameter_counts": v1_front.parameter_counts("final"), "configurations_scored": 3, "quarters": {}}
    per_q_contrasts = {name: {} for name, _, _ in CONTRASTS}
    inner = {h: [] for h in HS}
    for q in QUARTERS:
        fd = fold_data(q)
        y, ids, sd = fd.eval.y_raw, fd.eval.athlete_id.astype(str), np.asarray(fd.scaler.wellness_scale, float)
        base = np.asarray(fd.eval.baseline_raw, float)
        athletes = np.unique(ids)
        mult = S.multiplicities(len(athletes))
        u, c = np.unique(ids, return_counts=True)
        qo = {"counts": {"train_windows": len(fd.train), "inner_fit": int(fd.inner_fit.sum()), "inner_slice": int(fd.inner_slice.sum()),
                         "eval_windows": len(ids), "eval_athletes": len(athletes), "athletes_ge14": int((c >= 14).sum()),
                         "eval_targets": [str(fd.eval.target_date.min()), str(fd.eval.target_date.max())]},
              "nys": nys_counts(fd), "arms": {}, "contrasts": {}, "swing": {}, "fits": {}}
        thr = S.tercile_thresholds(fd.train.y_raw, fd.train.baseline_raw, sd)
        labels = {"sd_rule": S.sd_rule(y, base, sd), "tercile_rule": S.tercile_rule(y, base, sd, thr)}
        labels["v1_window_rule"], v1q = S.v1_window_rule(y, base, sd)
        qo["swing_thresholds"] = {"sd_rule": 1.0, "tercile_rule": thr.tolist(), "v1_window_rule": v1q.tolist()}
        comp = {}
        for arm in ARMS:
            preds, metas = load_arm(q, arm, fd)
            per_seed = [float(metric.score(y, p, ids, sd)) for p in preds]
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
            if arm.startswith("T"):
                qo["fits"][arm] = [fit_summary(m) for m in metas]
                inner[int(arm[1:])].append(float(np.mean([m["inner_score"] for m in metas])))
            elif arm in ("v1_final", "concat_blend"):
                qo["fits"][arm] = [{k: m.get(k) for k in ("inner_score", "blend_weights", "encoder_best_epoch", "readout_stop_epoch",
                                                           "concat_best_epoch")} for m in metas]
                ref = r0["quarters"][q]["arms"]["aux_0.3" if arm == "v1_final" else "concat_blend"]["per_seed"]
                if max(abs(a - b) for a, b in zip(per_seed, ref)) > 1e-12:
                    raise RuntimeError(f"STOP: {q} {arm}: R0 comparator scores do not reproduce")
            else:
                if abs(per_seed[0] - r0["quarters"][q]["arms"]["r7"]["score"]) > 1e-12:
                    raise RuntimeError(f"STOP: {q}: 7-day mean does not reproduce R0")
        for name, a, b in CONTRASTS:
            diff = comp[a] - comp[b]
            entry = {"athletes": athletes.tolist(), "athlete_delta": diff.tolist(),
                     "delta": qo["arms"][a]["score"] - qo["arms"][b]["score"], "ci": S.ci(diff, mult)}
            per_q_contrasts[name][q] = entry
            qo["contrasts"][name] = {"delta": entry["delta"], "ci": entry["ci"]}
        out["quarters"][q] = qo
    # A1: choice of H* on the inner slice
    inner_mean = {h: float(np.mean(v)) for h, v in inner.items()}
    h_star, steps = S.choose_history(inner_mean)
    out["selection"] = {"inner_per_quarter": {str(h): v for h, v in inner.items()}, "inner_mean": {str(h): v for h, v in inner_mean.items()},
                        "margin": S.MARGIN, "steps": steps, "h_star": h_star,
                        "outcome": "null (H* = 7): no evaluation contrast tested" if h_star == 7 else f"H* = {h_star}: T{h_star} - V1 final is confirmatory"}
    confirmatory = None if h_star == 7 else f"T{h_star} - V1 final"
    out["combined"] = {name: S.combined(per_q_contrasts[name], confirmatory=(name == confirmatory)) for name, _, _ in CONTRASTS}
    out["confirmatory_contrast"] = confirmatory
    out["promoted"] = bool(confirmatory and out["combined"][confirmatory]["label"] == "robust")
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
TARGETS = ("readiness", "fatigue", "sleep_duration", "sleep_quality", "stress", "soreness", "mood")
LABEL = {"T7": "T-7", "T14": "T-14", "T28": "T-28", "v1_final": "V1 final (R0)", "concat_blend": "concat + blend (R0)", "r7": "7-day mean"}


def f6(v):
    return f"{v:.6f}"


def ci_s(c):
    return f"[{c[0]:+.4f}, {c[1]:+.4f}]"


def gate_lines(g):
    L = ["| Quarter | T-7 | V1 final (R0) | Δ quarter mean | per-seed Δ | max prediction diff | selection identical | pass |",
         "|---|---:|---:|---:|---|---:|---|---|"]
    for q, v in g["quarters"].items():
        L.append(f"| {q} | {f6(v['t7_score'])} | {f6(v['v1_final_score'])} | {v['delta_quarter_mean']:.3g} | "
                 f"{', '.join(f'{x:.3g}' for x in v['per_seed_delta'])} | {v['max_abs_prediction_diff_raw_units']:.3g} | "
                 f"{all(v['selection_identical'])} | {v['passed']} |")
    return L


def report(out):
    g = out["gate"]
    sel = out["selection"]
    L = ["# Stage T: history length 7 / 14 / 28 days (V1 final recipe)", "",
         f"Protocol `v2/protocols/T.md` with amendments A1–A4 (sha256 `{out['protocol_sha256'][:16]}…`). Development data only "
         f"(≤ 2021-09-30). Guard denials: {out['guard_denied']}. Equal-athlete standardized MAE, primary population, seeds 0/1/2 "
         "scored separately and averaged. Configurations scored: 3 (T-7, T-14, T-28); nothing chosen on evaluation data.", "",
         "## Outcome", ""]
    if out["confirmatory_contrast"] is None:
        L.append(f"- **H\\* = 7 → stage T is null.** No evaluation contrast is tested; all contrasts below are descriptive.")
    else:
        c = out["combined"][out["confirmatory_contrast"]]
        L.append(f"- **H\\* = {sel['h_star']}.** Confirmatory contrast {out['confirmatory_contrast']}: mean Δ {c['mean_delta']:+.4f}, "
                 f"combined CI {ci_s(c['combined_ci'])}, quarters favouring T-{sel['h_star']}: {c['quarters_favouring_first']}/4 → "
                 f"**{c['label']}**; {'promoted' if out['promoted'] else 'not promoted (H = 7 kept)'}.")
    L += [f"- Fidelity gate (T-7 vs R0 V1 final, |Δ quarter mean| ≤ {g['tolerance']}): **{'passed' if g['passed'] else 'FAILED'}**.", "",
          "## 1. Fidelity gate", ""] + gate_lines(g)
    L += ["", "## 2. History-length choice on the inner slice (A1)", "",
          "Inner score = equal-athlete standardized MAE of the selection chain on the inner slice; seed mean per quarter, "
          f"then mean over quarters. A longer H replaces the current choice only if lower by ≥ {sel['margin']}.", "",
          "| H | " + " | ".join(QUARTERS) + " | mean |", "|---|" + "---:|" * 5]
    for h in HS:
        v = sel["inner_per_quarter"][str(h)]
        L.append(f"| {h} | " + " | ".join(f6(x) for x in v) + f" | {f6(sel['inner_mean'][str(h)])} |")
    for s in sel["steps"]:
        L.append(f"- T-{s['candidate']} vs current T-{s['against']}: inner gain {s['inner_gain']:+.5f} → {'accepted' if s['accepted'] else 'rejected'}")
    L += [f"- **H\\* = {sel['h_star']}**: {sel['outcome']}.", "",
          "## 3. Evaluation scores", "", "| Arm | " + " | ".join(QUARTERS) + " | mean | per seed (mean over quarters) |",
          "|---|" + "---:|" * 5 + "---|"]
    for arm in ARMS:
        m = out["mean_over_quarters"][arm]
        L.append(f"| {LABEL[arm]} | " + " | ".join(f6(out['quarters'][q]['arms'][arm]['score']) for q in QUARTERS) +
                 f" | **{f6(m['score'])}** | {', '.join(f6(x) for x in m['per_seed'])} |")
    L += ["", "Per seed and quarter:", "", "| Arm | Quarter | seed 0 | seed 1 | seed 2 |", "|---|---|---:|---:|---:|"]
    for arm in ("T7", "T14", "T28", "v1_final", "concat_blend"):
        for q in QUARTERS:
            L.append(f"| {LABEL[arm]} | {q} | " + " | ".join(f6(x) for x in out["quarters"][q]["arms"][arm]["per_seed"]) + " |")
    L += ["", "## 4. Contrasts (Δ = first − second; negative favours the first)", "",
          "| Contrast | " + " | ".join(QUARTERS) + " | mean Δ | combined 95% CI | quarters < 0 | label |", "|---|" + "---|" * 4 + "---:|---|---:|---|"]
    for name, _, _ in CONTRASTS:
        c = out["combined"][name]
        cells = [f"{c['per_quarter'][q]['delta']:+.4f} {ci_s(c['per_quarter'][q]['ci'])}" for q in QUARTERS]
        lab = "fidelity" if name.startswith("T7") else c["label"]
        L.append(f"| {name} | " + " | ".join(cells) + f" | {c['mean_delta']:+.4f} | {ci_s(c['combined_ci'])} | {c['quarters_favouring_first']}/4 | {lab} |")
    L += ["", "## 5. Per-target MAE / SD (mean over quarters)", "", "| Arm | " + " | ".join(TARGETS) + " |", "|---|" + "---:|" * 7]
    for arm in ARMS:
        L.append(f"| {LABEL[arm]} | " + " | ".join(f"{x:.4f}" for x in out["mean_over_quarters"][arm]["per_variable"]) + " |")
    L += ["", "## 6. Swing vs stable (A4; mean over quarters; MAE = equal-athlete |error|/SD over the bin's cells; share = share of total error)", ""]
    desc = {"sd_rule": "Rule 1: |y − 7-day mean| ≥ 1 training SD", "tercile_rule": "Rule 2: per-target terciles, training-side thresholds",
            "v1_window_rule": "Rule 3: V1 diagnostic (window mean over targets, evaluation terciles)"}
    for rule, names in RULES.items():
        L += [f"**{desc[rule]}**", "", "| Arm | " + " | ".join(f"{n} MAE | {n} share" for n in names) + " |", "|---|" + "---:|---:|" * len(names)]
        for arm in ARMS:
            v = out["swing_mean_over_quarters"][rule][arm]
            L.append(f"| {LABEL[arm]} | " + " | ".join(f"{v[n]['mae']:.4f} | {100 * v[n]['share_of_error']:.1f}%" for n in names) + " |")
        cells = out["swing_mean_over_quarters"][rule]["T7"]
        L += ["", "Share of cells: " + ", ".join(f"{n} {100 * cells[n]['share_of_cells']:.1f}%" for n in names), ""]
    L += ["Rule-2 thresholds (s at 1/3, 2/3 per target) and rule-3 thresholds are in `results.json`.", "",
          "## 7. Train–inner gap and learning curves (seed means)", "",
          "| Arm | Quarter | inner-fit (in-sample) | inner slice | gap | training side (in-sample, final) | best epoch per seed | epochs run per seed | readout stop per seed |",
          "|---|---|---:|---:|---:|---:|---|---|---|"]
    for arm in ("T7", "T14", "T28"):
        for q in QUARTERS:
            fs = out["quarters"][q]["fits"][arm]
            mean = lambda k: np.mean([x[k] for x in fs])  # noqa: E731
            L.append(f"| {LABEL[arm]} | {q} | {mean('inner_fit_score'):.4f} | {mean('inner_score'):.4f} | {mean('train_inner_gap'):+.4f} | "
                     f"{mean('train_score'):.4f} | {', '.join(str(x['encoder_best_epoch']) for x in fs)} | "
                     f"{', '.join(str(x['encoder_epochs_run']) for x in fs)} | {', '.join(str(x['readout_stop_epoch']) for x in fs)} |")
    L += ["", "Inner-slice Ridge-probe curves (every 5 epochs, selection runs; seed mean where all seeds ran):", ""]
    for arm in ("T7", "T14", "T28"):
        for q in QUARTERS:
            curves = [x["learning_curve"]["inner_probe"] for x in out["quarters"][q]["fits"][arm]]
            common = sorted(set.intersection(*[set(c) for c in curves]), key=int)
            L.append(f"- {LABEL[arm]} {q}: " + ", ".join(f"e{e} {np.mean([c[e] for c in curves]):.4f}" for e in common))
    L += ["", "## 8. Counts", "", "| Quarter | Train windows | Inner fit | Inner slice | Eval windows | Eval athletes | "
          "NYS share / mean days, H=14 | H=28 |", "|---|---:|---:|---:|---:|---:|---|---|"]
    for q in QUARTERS:
        c, n = out["quarters"][q]["counts"], out["quarters"][q]["nys"]
        L.append(f"| {q} | {c['train_windows']} | {c['inner_fit']} | {c['inner_slice']} | {c['eval_windows']} | {c['eval_athletes']} | "
                 f"{100 * n['14']['share_windows_with_nys']:.1f}% / {n['14']['mean_nys_days']:.2f} | "
                 f"{100 * n['28']['share_windows_with_nys']:.1f}% / {n['28']['mean_nys_days']:.2f} |")
    pc = out["parameter_counts"]
    L += ["", f"Encoder parameters: {pc['online_trainable']:,} online + {pc['ema_target_stored']:,} EMA, identical for every H. "
          "H = 7 never has not-yet-seen days.", "",
          "## 9. Selection record (per fit)", ""]
    for arm in ("T7", "T14", "T28"):
        for q in QUARTERS:
            for s, x in zip(SEEDS, out["quarters"][q]["fits"][arm]):
                L.append(f"- {LABEL[arm]} {q} s{s}: encoder epoch {x['encoder_best_epoch']} (run {x['encoder_epochs_run']}), "
                         f"readout stop {x['readout_stop_epoch']}, blend {x['blend_weights']}, inner {x['inner_score']:.5f}, {x['seconds']}s")
    return "\n".join(L) + "\n"


def gate_report(g, denied):
    return "\n".join(["# Stage T: STOPPED at the fidelity gate", "",
                      f"T-7 did not reproduce R0 V1 final within {g['tolerance']} on every quarter. Per protocol §4 this is treated as an "
                      f"implementation bug; T-14 and T-28 were not trained and nothing else was scored. Guard denials: {denied}.", ""]
                     + gate_lines(g)) + "\n"


# ---------------------------------------------------------------- main
def main():
    phase = sys.argv[1]
    if phase == "smoke":
        out = Path(sys.argv[2])
        denied = run_tasks(out, True, [("2020-Q4", 28, 0), ("2020-Q4", 14, 0), ("2020-Q4", 7, 0)])
        log(f"smoke done; guard denials {denied}")
        return
    if phase != "run":
        raise SystemExit("phase: run | smoke DIR")
    WORK.mkdir(parents=True, exist_ok=True)
    RES.mkdir(parents=True, exist_ok=True)
    log("phase 1: T-7")
    denied = run_tasks(WORK, False, tasks_for((7,)))
    g = gate()
    (RES / "gate.json").write_text(json.dumps(g, indent=1), encoding="utf-8")
    for q, v in g["quarters"].items():
        log(f"gate {q}: delta {v['delta_quarter_mean']:.3g} per-seed {v['per_seed_delta']} pass {v['passed']}")
    if not g["passed"] or denied:
        (RES / "REPORT.md").write_text(gate_report(g, denied), encoding="utf-8")
        log("STOP: fidelity gate failed" if not g["passed"] else "STOP: guard denials")
        return
    log("gate passed; phase 2: T-14, T-28")
    denied = max(denied, run_tasks(WORK, False, tasks_for((14, 28))))
    if denied:
        log("STOP: guard denials")
        return
    out = analyse(denied, g)
    (RES / "results.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    (RES / "REPORT.md").write_text(report(out), encoding="utf-8")
    log(f"done: H* = {out['selection']['h_star']}, promoted = {out['promoted']}")


if __name__ == "__main__":
    main()
