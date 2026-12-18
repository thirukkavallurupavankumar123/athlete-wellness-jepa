"""V3 run (protocol v3/protocols/V3.md): comparator refits and exact-reproduction check, 12 V3 fits, analysis, report.

Phases (resumable; fit caches in v3/_work/ are git-ignored; aggregates only go to v3/results/v3/):
  .venv-v2/bin/python -B -m v3.run_v3 smoke DIR   mechanics only: V3 on 2020-Q4, seed 0, 3 epochs (nothing scored)
  .venv-v2/bin/python -B -m v3.run_v3 run         refits V2-INC (T-14 + D0) and V1 final (T-7) with the frozen V2 code,
                                                  checks them (and the 7-day median and mean) against v2/results/ri
                                                  exactly; only if that passes: the 12 V3 fits, then the analysis.
Development data only (<= 2021-09-30, devdata guard). V2 code is imported, never modified.
"""
import hashlib
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np

import v3  # noqa: F401  (paths)
import v2  # noqa: F401
from v2.stage_dc import run_dc
from v2.stage_ri import frame as F
from v2.stage_t import run_t
from v2.stage_t.run_t import QUARTERS, SEEDS, fold_data, log, window_ids

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "v3" / "_work"
RES = ROOT / "v3" / "results" / "v3"
PROTOCOL = ROOT / "v3" / "protocols" / "V3.md"
RI_RESULTS = ROOT / "v2" / "results" / "ri" / "results.json"
REF = {"V2": ("T", 14, "D0"), "V1": ("T", 7, "v1_final")}          # arm -> (stage-T engine, history, stage-RI arm name)
RI_NAME = {"V2": "D0", "V1": "v1_final", "median": "median", "r7": "r7"}
ARMS = ("V3", "V2", "V1", "median", "r7")
LABEL = {"V3": "V3 (full spec, end to end)", "V2": "V2 final (V2-INC)", "V1": "V1 final", "median": "7-day median",
         "r7": "7-day mean"}
CONTRASTS = [("V3 - V2 final", "V3", "V2"), ("V3 - V1 final", "V3", "V1"), ("V3 - 7-day median", "V3", "median")]
CONFIRM = "V3 - V2 final"
RULES = {"sd_rule": ("stable", "swing"), "tercile_rule": ("stable", "middle", "big swing"),
         "v1_window_rule": ("stable", "middle", "big swing")}
EXACT = 1e-12


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def code_hashes():
    files = [*sorted((ROOT / "v3").glob("*.py")), *sorted((ROOT / "v2" / "models").glob("*.py")),
             *sorted((ROOT / "v2" / "data").glob("*.py")), ROOT / "v2" / "stage_ri" / "frame.py",
             ROOT / "v2" / "stage_t" / "stats.py", ROOT / "v2" / "stage_t" / "run_t.py", ROOT / "v2" / "stage_dc" / "run_dc.py"]
    return {str(f.relative_to(ROOT)): sha(f) for f in files}


def v3_paths(out, q, s):
    base = Path(out) / "fits" / q / f"V3_seed{s}"
    return base.with_suffix(".json"), base.with_suffix(".npz")


# ---------------------------------------------------------------- fitting
def v3_task(task):
    q, seed, out, smoke = task
    guard = run_t.setup(out)
    from v3 import train
    train.set_determinism()
    jpath, npath = v3_paths(out, q, seed)
    if jpath.exists() and npath.exists():
        return f"{q} V3 s{seed}", "cached", guard["denied"]
    t = time.time()
    fd = fold_data(q)
    plog = lambda *a: log(f"[{q} V3 s{seed}]", *a)  # noqa: E731
    p, p_in, meta = train.fit_v3(fd, seed, max_epochs=3 if smoke else train.MAX_EPOCHS, log=plog)
    if p.shape != (len(fd.eval), 7) or not np.isfinite(p).all() or not np.isfinite(p_in).all():
        raise RuntimeError("bad predictions")
    meta = {"quarter": q, "seed": seed, "smoke": smoke, "seconds": round(time.time() - t, 1),
            "protocol_sha256": sha(PROTOCOL) if PROTOCOL.exists() else None, **meta}
    npath.parent.mkdir(parents=True, exist_ok=True)
    np.savez(npath, prediction=p, inner_prediction=p_in, window_id=window_ids(fd.eval))
    jpath.write_text(json.dumps(meta, indent=1), encoding="utf-8")
    plog(f"done in {meta['seconds']}s (best epoch {meta['best_epoch']}, inner rounded {meta['inner_rounded_mae']:.5f})")
    return f"{q} V3 s{seed}", "fitted", guard["denied"]


def any_task(task):
    if task[0] == "V3":
        return v3_task(task[1:])
    _, q, h, seed, out = task
    q_, h_, s_, status, den = run_t.fit_task((q, h, seed, out, False))
    return f"{q_} T{h_} s{s_}", status, den


def run_pool(tasks):
    ctx = mp.get_context("spawn")
    denied = 0
    log(f"{len(tasks)} tasks")
    with ctx.Pool(4) as pool:
        for name, status, den in pool.imap_unordered(any_task, tasks):
            denied = max(denied, den)
            log(f"{name}: {status}")
    return denied


# ---------------------------------------------------------------- loading
def load_arm(q, arm, fd, out=WORK):
    """(evaluation predictions per seed, metas or None)."""
    ids = window_ids(fd.eval)
    if arm == "median":
        return [run_dc.rolling_median_7d(fd.eval, fd.scaler)], None
    if arm == "r7":
        return [np.asarray(fd.eval.baseline_raw, float)], None
    preds, metas = [], []
    for s in SEEDS:
        if arm == "V3":
            jp, npz = v3_paths(out, q, s)
        else:
            jp, npz = run_t.fit_paths(out, q, REF[arm][1], s)
        with np.load(npz, allow_pickle=False) as z:
            if not np.array_equal(z["window_id"], ids):
                raise RuntimeError(f"STOP: {q} {arm} s{s}: evaluation keys differ")
            preds.append(z["prediction"])
        metas.append(json.loads(jp.read_text()))
    return preds, metas


def scores(fd, preds):
    from confirmation import metric
    y, ids, sd = fd.eval.y_raw, fd.eval.athlete_id.astype(str), np.asarray(fd.scaler.wellness_scale, float)
    g = F.answer_grids(fd.train.y_raw)
    rp = [F.round_to_answers(p, g) for p in preds]
    return ([float(metric.score(y, r, ids, sd)) for r in rp], [F.rmse_score(y, p, ids, sd) for p in preds], rp)


# ---------------------------------------------------------------- comparator check (§6)
def comparator_check(out=WORK):
    ri = json.loads(RI_RESULTS.read_text())
    res = {"tolerance": EXACT, "quarters": {}, "passed": True}
    for q in QUARTERS:
        fd = fold_data(q)
        qo = {}
        for arm in ("V2", "V1", "median", "r7"):
            preds, metas = load_arm(q, arm, fd, out)
            prim, sec, _ = scores(fd, preds)
            ref = ri["quarters"][q]["arms"][RI_NAME[arm]]
            d = max([abs(a - b) for a, b in zip(prim, ref["primary_per_seed"])] + [abs(a - b) for a, b in zip(sec, ref["secondary_per_seed"])])
            o = {"primary_per_seed": prim, "primary_committed": ref["primary_per_seed"], "secondary_per_seed": sec,
                 "secondary_committed": ref["secondary_per_seed"], "max_abs_diff": d, "passed": d <= EXACT}
            if metas:
                o["encoder_best_epoch"] = [m["encoder_best_epoch"] for m in metas]
                o["readout_stop_epoch"] = [m["readout_stop_epoch"] for m in metas]
            qo[arm] = o
            res["passed"] &= o["passed"]
        res["quarters"][q] = qo
    return res


# ---------------------------------------------------------------- analysis (§7)
def fit_summary(m):
    sel = m["selection_history"]
    return {"best_epoch": m["best_epoch"], "epochs_run": m["epochs_run"], "inner_rounded_mae": m["inner_rounded_mae"],
            "seconds": m["seconds"], "inspect": m["inspect"],
            "trajectory": {"inner_rounded_mae": [r["inner_rounded_mae"] for r in sel], "train_loss": [r["train_loss"] for r in sel],
                           **{k: [r["components"][k] for r in sel] for k in sel[0]["components"]}},
            "final_fit_last_epoch_components": m["final_history"][-1]["components"]}


def analyse(denied, check, out=WORK):
    from confirmation import metric
    from v2.stage_t import stats as S
    from v3 import model as M
    res = {"protocol_sha256": sha(PROTOCOL), "code_sha256": code_hashes(), "guard_denied": denied, "comparator_check": check,
           "parameter_counts": M.parameter_counts(), "configurations": 1, "quarters": {}}
    perq = {(n, m): {} for n, _, _ in CONTRASTS for m in ("primary", "secondary")}
    for q in QUARTERS:
        fd = fold_data(q)
        y, ids, sd = fd.eval.y_raw, fd.eval.athlete_id.astype(str), np.asarray(fd.scaler.wellness_scale, float)
        base = np.asarray(fd.eval.baseline_raw, float)
        athletes = np.unique(ids)
        mult = S.multiplicities(len(athletes))
        thr = S.tercile_thresholds(fd.train.y_raw, fd.train.baseline_raw, sd)
        labels = {"sd_rule": S.sd_rule(y, base, sd), "tercile_rule": S.tercile_rule(y, base, sd, thr)}
        labels["v1_window_rule"], _ = S.v1_window_rule(y, base, sd)
        qo = {"counts": {"train_windows": len(fd.train), "inner_fit": int(fd.inner_fit.sum()), "inner_slice": int(fd.inner_slice.sum()),
                         "eval_windows": len(ids), "eval_athletes": len(athletes)},
              "arms": {}, "contrasts": {}, "swing": {}, "v3_fits": [],
              "truth_vs_baseline_per_target": (np.abs(y - base) / sd).mean(0).tolist()}
        comp = {}
        for arm in ARMS:
            preds, metas = load_arm(q, arm, fd, out)
            prim, sec, rp = scores(fd, preds)
            cp, cs = [], []
            for p, r in zip(preds, rp):
                a, c1 = metric.athlete_composites(y, r, ids, sd)
                a2, c2 = F.rmse_composites(y, p, ids, sd)
                assert np.array_equal(np.asarray(a).astype(str), athletes) and np.array_equal(a2, athletes)
                cp.append(c1); cs.append(c2)
            comp[arm] = {"primary": np.mean(cp, 0), "secondary": np.mean(cs, 0)}
            qo["arms"][arm] = {"primary": float(np.mean(prim)), "primary_per_seed": prim, "secondary": float(np.mean(sec)),
                               "secondary_per_seed": sec,
                               "mae_unrounded": float(np.mean([metric.score(y, p, ids, sd) for p in preds])),
                               "primary_per_variable": np.mean([metric.per_variable(y, r, ids, sd) for r in rp], 0).tolist(),
                               "secondary_per_variable": np.mean([F.rmse_per_variable(y, p, ids, sd) for p in preds], 0).tolist(),
                               "bias_share_unrounded": float(np.mean([S.bias_share(y, p, ids, sd)[0] for p in preds])),
                               "within_athlete_sd_ratio": np.mean([[d["within_athlete_sd_ratio"] for d in S.dispersion(y, p, ids)] for p in preds], 0).tolist()}
            for rule, names in RULES.items():
                st = S.mean_bin_stats([S.bin_stats(y, r, ids, sd, labels[rule], len(names)) for r in rp])
                qo["swing"].setdefault(rule, {})[arm] = {n: v for n, v in zip(names, st)}
            if arm == "V3":
                qo["v3_fits"] = [fit_summary(m) for m in metas]
        for n, a, b in CONTRASTS:
            for m in ("primary", "secondary"):
                diff = comp[a][m] - comp[b][m]
                perq[(n, m)][q] = {"athletes": athletes.tolist(), "athlete_delta": diff.tolist(),
                                   "delta": qo["arms"][a][m] - qo["arms"][b][m], "ci": S.ci(diff, mult)}
                qo["contrasts"][f"{n} [{m}]"] = {"delta": perq[(n, m)][q]["delta"], "ci": perq[(n, m)][q]["ci"]}
        res["quarters"][q] = qo
    res["confirmatory_contrast"] = f"{CONFIRM} [primary]"
    res["combined"] = {f"{n} [{m}]": S.combined(perq[(n, m)], confirmatory=(n == CONFIRM and m == "primary"))
                       for n, _, _ in CONTRASTS for m in ("primary", "secondary")}
    res["representation_level"] = {}
    for n, _, _ in CONTRASTS:
        p, s = res["combined"][f"{n} [primary]"], res["combined"][f"{n} [secondary]"]
        neg = p["combined_ci"][1] < 0 and s["combined_ci"][1] < 0
        pos = p["combined_ci"][0] > 0 and s["combined_ci"][0] > 0
        res["representation_level"][n] = "yes (favours first)" if neg else ("yes (favours second)" if pos else "no")
    c, cs = res["combined"][f"{CONFIRM} [primary]"], res["combined"][f"{CONFIRM} [secondary]"]
    robust_v3 = c["label"] == "robust" and c["combined_ci"][1] < 0
    res["decision"] = {"robust_primary_in_favour_of_v3": robust_v3, "secondary_mean_delta": cs["mean_delta"],
                       "secondary_favourable": cs["mean_delta"] < 0, "v3_replaces_v2": bool(robust_v3 and cs["mean_delta"] < 0)}
    mq = lambda f: float(np.mean([f(res["quarters"][q]) for q in QUARTERS]))  # noqa: E731
    res["mean_over_quarters"] = {}
    for arm in ARMS:
        ns = len(res["quarters"][QUARTERS[0]]["arms"][arm]["primary_per_seed"])
        o = {k: mq(lambda x: x["arms"][arm][k]) for k in ("primary", "secondary", "mae_unrounded", "bias_share_unrounded")}
        o["primary_per_seed"] = [mq(lambda x: x["arms"][arm]["primary_per_seed"][i]) for i in range(ns)]
        o["secondary_per_seed"] = [mq(lambda x: x["arms"][arm]["secondary_per_seed"][i]) for i in range(ns)]
        for k in ("primary_per_variable", "secondary_per_variable", "within_athlete_sd_ratio"):
            o[k] = np.mean([res["quarters"][q]["arms"][arm][k] for q in QUARTERS], 0).tolist()
        res["mean_over_quarters"][arm] = o
    res["swing_mean_over_quarters"] = {rule: {arm: {b: {"mae": mq(lambda x: x["swing"][rule][arm][b]["mae"]),
                                                         "share_of_error": mq(lambda x: x["swing"][rule][arm][b]["share_of_error"])}
                                                     for b in names} for arm in ARMS} for rule, names in RULES.items()}
    return res


# ---------------------------------------------------------------- report
def f6(x):
    return f"{x:.6f}"


def ci_s(c):
    return f"[{c[0]:+.4f}, {c[1]:+.4f}]"


def report(res):
    from v3 import model as M
    T = F.TARGETS
    d = res["decision"]
    c = res["combined"][res["confirmatory_contrast"]]
    pc = res["parameter_counts"]
    L = ["# V3: the complete V2 spec model trained end to end, scored once against the locked V2", "",
         f"Protocol `v3/protocols/V3.md` (sha256 `{res['protocol_sha256'][:16]}…`). Development data only (≤ 2021-09-30); guard "
         f"denials {res['guard_denied']}. Four rolling quarters 2020-Q4..2021-Q3. Primary = equal-athlete standardized MAE of predictions "
         "rounded to the training-side answer grids; secondary = equal-athlete standardized RMSE of unrounded predictions. Seeds 0/1/2 "
         "scored separately and averaged. Paired whole-athlete bootstrap, 2,000 draws, seed 1729. **One V3 configuration; nothing tuned "
         "or chosen on evaluation data.**", "", "## Outcome", "",
         f"- **Confirmatory V3 − V2 final (primary):** mean Δ {c['mean_delta']:+.4f}, combined CI {ci_s(c['combined_ci'])}, quarters "
         f"favouring V3 {c['quarters_favouring_first']}/4 → **{c['label']}**.",
         f"- Secondary V3 − V2 final: mean Δ {d['secondary_mean_delta']:+.4f} → {'favourable' if d['secondary_favourable'] else 'not favourable'}.",
         f"- **V3 replaces V2: {'YES' if d['v3_replaces_v2'] else 'NO'}** (rule: robust on the primary metric in V3's favour AND "
         "secondary mean Δ < 0).", "",
         "## 1. Model and comparator checks", "",
         f"- V3 trainable parameters **{pc['online_trainable']:,}** (spec {M.SPEC_ONLINE:,}); EMA target {pc['ema_target_stored']:,} "
         f"(spec {M.SPEC_EMA:,}).",
         f"- Comparators refitted with the frozen V2 code reproduce `v2/results/ri` per-seed scores: "
         f"**{'yes' if res['comparator_check']['passed'] else 'NO'}** (max |Δ| "
         f"{max(o['max_abs_diff'] for q in res['comparator_check']['quarters'].values() for o in q.values()):.3g}, tolerance 1e-12).", "",
         "## 2. Scores (mean over quarters)", "",
         "| Arm | primary: rounded MAE | per seed | MAE unrounded | secondary: RMSE | per seed |", "|---|---:|---|---:|---:|---|"]
    for arm in ARMS:
        m = res["mean_over_quarters"][arm]
        L.append(f"| {LABEL[arm]} | **{f6(m['primary'])}** | {', '.join(f6(x) for x in m['primary_per_seed'])} | {f6(m['mae_unrounded'])} | "
                 f"{f6(m['secondary'])} | {', '.join(f6(x) for x in m['secondary_per_seed'])} |")
    for met in ("primary", "secondary"):
        L += ["", f"Per quarter, {met} (seed mean; per seed):", "", "| Arm | " + " | ".join(QUARTERS) + " |", "|---|" + "---|" * 4]
        for arm in ARMS:
            L.append(f"| {LABEL[arm]} | " + " | ".join(
                f"**{f6(res['quarters'][q]['arms'][arm][met])}**" + (f" ({', '.join(f'{x:.4f}' for x in res['quarters'][q]['arms'][arm][met + '_per_seed'])})"
                                                                     if len(res['quarters'][q]['arms'][arm][met + '_per_seed']) > 1 else "")
                for q in QUARTERS) + " |")
    L += ["", "## 3. Contrasts (Δ = first − second; negative favours the first)", "",
          "| Contrast | metric | " + " | ".join(QUARTERS) + " | mean Δ | combined 95% CI | quarters < 0 | label |", "|---|---|" + "---|" * 4 + "---:|---|---:|---|"]
    for key, cc in res["combined"].items():
        n, m = key.rsplit(" [", 1)
        cells = [f"{cc['per_quarter'][q]['delta']:+.4f} {ci_s(cc['per_quarter'][q]['ci'])}" for q in QUARTERS]
        note = " (median not RMSE-optimal)" if "median" in n and m.startswith("secondary") else ""
        L.append(f"| {n} | {m[:-1]}{note} | " + " | ".join(cells) + f" | {cc['mean_delta']:+.4f} | {ci_s(cc['combined_ci'])} | "
                 f"{cc['quarters_favouring_first']}/4 | {cc['label']} |")
    L += ["", "Representation-level (combined CI excludes 0 in the same direction on both metrics):", ""]
    for n, v in res["representation_level"].items():
        L.append(f"- {n}: {v}")
    for key, title in (("primary_per_variable", "Per-target primary (rounded MAE / SD)"), ("secondary_per_variable", "Per-target secondary (RMSE / SD)"),
                       ("within_athlete_sd_ratio", "Within-athlete prediction / truth SD ratio (unrounded)")):
        L += ["", f"## {title}, mean over quarters", "", "| Arm | " + " | ".join(T) + " |", "|---|" + "---:|" * 7]
        for arm in ARMS:
            L.append(f"| {LABEL[arm]} | " + " | ".join(f"{x:.4f}" for x in res["mean_over_quarters"][arm][key]) + " |")
    L += ["", "## Athlete-bias share of MSE (unrounded), mean over quarters", "", "| Arm | bias share |", "|---|---:|"]
    for arm in ARMS:
        L.append(f"| {LABEL[arm]} | {100 * res['mean_over_quarters'][arm]['bias_share_unrounded']:.2f}% |")
    L += ["", "## Swing vs stable (rounded), mean over quarters"]
    for rule, names in RULES.items():
        L += ["", f"**{rule}**", "", "| Arm | " + " | ".join(f"{b} MAE | {b} share" for b in names) + " |", "|---|" + "---:|---:|" * len(names)]
        for arm in ARMS:
            s = res["swing_mean_over_quarters"][rule][arm]
            L.append(f"| {LABEL[arm]} | " + " | ".join(f"{s[b]['mae']:.4f} | {100 * s[b]['share_of_error']:.1f}%" for b in names) + " |")
    L += ["", "## V3 diagnostics (final models, evaluation windows; per quarter, seed mean)", "",
          "| Quarter | best epochs | epochs run | inner rounded MAE | gate train (obs) | gate well (obs) | FiLM train |γ−1| / |β| | FiLM well |γ−1| / |β| |",
          "|---|---|---|---:|---|---|---|---|"]
    for q in QUARTERS:
        fs = res["quarters"][q]["v3_fits"]
        mi = lambda k: float(np.mean([f["inspect"][k] for f in fs]))  # noqa: E731
        L.append(f"| {q} | {', '.join(str(f['best_epoch']) for f in fs)} | {', '.join(str(f['epochs_run']) for f in fs)} | "
                 f"{np.mean([f['inner_rounded_mae'] for f in fs]):.4f} | {mi('gt_mean'):.3f} ± {mi('gt_sd'):.3f} ({mi('gt_obs_mean'):.3f}) | "
                 f"{mi('gw_mean'):.3f} ± {mi('gw_sd'):.3f} ({mi('gw_obs_mean'):.3f}) | {mi('film_t_scale_mean'):.3f} / {mi('film_t_shift_mean'):.3f} | "
                 f"{mi('film_w_scale_mean'):.3f} / {mi('film_w_shift_mean'):.3f} |")
    L += ["", "Gates are 1 + tanh(·) (1 = neutral); FiLM is identity at |γ−1| = |β| = 0.", "",
          "**Attention weight by lag** (mean over quarters, seeds and evaluation windows; uniform = 1/slice length):", "",
          "| Slice | uniform | lag 1 | lags 1–3 | lags 1–7 |", "|---|---:|---:|---:|---:|"]
    for sc in ("3", "7", "14", "28"):
        w = np.mean([f["inspect"]["attention_by_lag"][sc] for q in QUARTERS for f in res["quarters"][q]["v3_fits"]], 0)
        L.append(f"| {sc} days | {1 / int(sc):.3f} | {w[0]:.3f} | {w[:3].sum():.3f} | {w[:7].sum():.3f} |")
    corr = np.mean([f["inspect"]["decoder_correction_per_target"] for q in QUARTERS for f in res["quarters"][q]["v3_fits"]], 0)
    tvb = np.mean([res["quarters"][q]["truth_vs_baseline_per_target"] for q in QUARTERS], 0)
    L += ["", "**Decoder correction size** (mean |ŷ − b| vs mean |y − b|, training-SD units, evaluation windows):", "",
          "| | " + " | ".join(T) + " |", "|---|" + "---:|" * 7,
          "| V3 correction |ŷ − b| | " + " | ".join(f"{x:.4f}" for x in corr) + " |",
          "| truth − 7-day mean |y − b| | " + " | ".join(f"{x:.4f}" for x in tvb) + " |"]
    L += ["", "**Loss trajectories** (selection fits, seed 0; epochs 1, 5, 10, … and the last):", ""]
    for q in QUARTERS:
        tr = res["quarters"][q]["v3_fits"][0]["trajectory"]
        n = len(tr["train_loss"])
        idx = sorted(set([0] + list(range(4, n, 5)) + [n - 1]))
        L += [f"*{q}*", "", "| epoch | forecast MAE | alignment | var(pred) | var(online future) | inner rounded MAE |", "|---:|---:|---:|---:|---:|---:|"]
        for i in idx:
            L.append(f"| {i + 1} | {tr['forecast_mae'][i]:.4f} | {tr['alignment'][i]:.4f} | {tr['prediction_variance'][i]:.4f} | "
                     f"{tr['online_future_variance'][i]:.4f} | {tr['inner_rounded_mae'][i]:.4f} |")
        L.append("")
    return "\n".join(L) + "\n"


# ---------------------------------------------------------------- main
def main():
    phase = sys.argv[1] if len(sys.argv) > 1 else ""
    if phase == "smoke":
        out = Path(sys.argv[2]).resolve()
        t = time.time()
        denied = run_pool([("V3", "2020-Q4", 0, str(out), True)])
        jp, _ = v3_paths(out, "2020-Q4", 0)
        m = json.loads(jp.read_text())
        log(f"smoke done in {time.time() - t:.0f}s; denied {denied}; epochs {m['epochs_run']}; "
            f"selection epoch seconds ~{m['seconds'] / (m['epochs_run'] + m['best_epoch']):.1f}; components "
            f"{m['selection_history'][-1]['components']}")
        return
    if phase != "run":
        raise SystemExit("phase: smoke DIR | run")
    WORK.mkdir(parents=True, exist_ok=True)
    RES.mkdir(parents=True, exist_ok=True)
    denied = run_pool([("T", q, h, s, str(WORK)) for h in (14, 7) for q in QUARTERS for s in SEEDS])
    check = comparator_check()
    (RES / "comparator_check.json").write_text(json.dumps(check, indent=1), encoding="utf-8")
    log(f"comparator check passed: {check['passed']}")
    if not check["passed"] or denied:
        log("STOP: comparators do not reproduce v2/results/ri exactly" if not check["passed"] else "STOP: guard denials")
        return
    denied = max(denied, run_pool([("V3", q, s, str(WORK), False) for q in reversed(QUARTERS) for s in SEEDS]))
    if denied:
        log("STOP: guard denials")
        return
    res = analyse(denied, check)
    (RES / "results.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    (RES / "REPORT.md").write_text(report(res), encoding="utf-8")
    log(f"done: {res['confirmatory_contrast']} {res['combined'][res['confirmatory_contrast']]['label']}; "
        f"V3 replaces V2: {res['decision']['v3_replaces_v2']}")


if __name__ == "__main__":
    main()
