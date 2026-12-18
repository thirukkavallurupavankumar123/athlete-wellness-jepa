"""Stage DC: fairness controls for V2-T14-MAE (protocol v2/protocols/DC.md). Descriptive only; outside the 15 cap.

C1  V1-final encoders (rebuilt stage-T T-7 = R0 V1 final, bit-checked) + D2 readout (E1-E4, MAE).
C2  supervised concat (frozen V0 config, regenerated exactly as R0, bit-checked); its head set aside; D2 readout on the
    frozen network's 16D final GRU state.
C3  7-day median (same fallbacks as the 7-day mean).
C4  V2-T14 (D0) predictions rounded to the nearest valid response value (training-side grid).
Fit caches and latents: v2/_work/dc/ (git-ignored). Aggregates: v2/results/dc/.

Usage:  .venv-v2/bin/python -B -m v2.stage_dc.run_dc run        (resumable)
        .venv-v2/bin/python -B -m v2.stage_dc.run_dc smoke DIR  (mechanics only: 3 epochs, 2020-Q4, seed 0)
"""
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np

import v2  # noqa: F401  (paths)
from v2.stage_d import run_d
from v2.stage_t import run_t
from v2.stage_t.run_t import QUARTERS, SEEDS, ci_s, f6, fold_data, log, sha, window_ids

ROOT = run_t.ROOT
WORK = ROOT / "v2" / "_work" / "dc"
RES = ROOT / "v2" / "results" / "dc"
PROTOCOL = ROOT / "v2" / "protocols" / "DC.md"
D_RESULTS = ROOT / "v2" / "results" / "d" / "results.json"
R0 = run_t.R0


def code_hashes():
    files = [*sorted((ROOT / "v2" / "stage_dc").glob("*.py")), *sorted((ROOT / "v2" / "stage_d").glob("*.py")),
             *sorted((ROOT / "v2" / "stage_t").glob("*.py")), *sorted((ROOT / "v2" / "models").glob("*.py")),
             *sorted((ROOT / "v2" / "data").glob("*.py")), ROOT / "v2" / "r0" / "run_r0.py", ROOT / "v2" / "r0" / "adapter.py"]
    return {str(f.relative_to(ROOT)): sha(f) for f in files}


def paths(out, kind, q, name, s):
    base = Path(out) / kind / q / f"{name}_seed{s}"
    return base.with_suffix(".json"), base.with_suffix(".npz")


def latent_path(out, ctrl, q, s):
    return Path(out) / "latents" / q / f"{ctrl}_seed{s}.npz"


# ---------------------------------------------------------------- C3, C4 (pure functions)
def recovered_raw7(ws, scaler):
    """Raw wellness of the last 7 history days [N,7,7] (NaN where missing), recovered from the standardized inputs and
    snapped to the 1/12 grid on which every raw value lies (amendment F1: a few sleep_duration values are not on 0.5)."""
    w = ws.last(7)
    raw = w.well_val.astype(float) * np.asarray(scaler.wellness_scale, float) + np.asarray(scaler.wellness_mean, float)
    raw = np.round(raw * 12) / 12
    return np.where(w.well_mask.astype(bool), raw, np.nan)


def rolling_median_7d(ws, scaler):
    """C3: per target, median of observed raw values in u-7..u-1, else athlete training mean, else population mean."""
    h = recovered_raw7(ws, scaler)
    cnt = np.isfinite(h).sum(1)
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            med = np.nanmedian(h, 1)
    med = np.where(cnt > 0, med, np.nan)
    return np.where(np.isnan(med), scaler.fallback(ws.athlete_id), med)


def response_grids(y_train):
    """C4: per target, grid min..max with step = smallest positive gap between observed training-side values."""
    grids = []
    for k in range(y_train.shape[1]):
        u = np.unique(y_train[:, k])
        step = np.diff(u).min()
        grids.append(np.round(np.arange(u[0], u[-1] + step / 2, step), 9))
    return grids


def round_to_grid(p, grids):
    """Nearest grid value per target; ties go to the lower value (argmin takes the first)."""
    out = np.empty_like(np.asarray(p, float))
    for k, g in enumerate(grids):
        out[:, k] = g[np.argmin(np.abs(np.asarray(p, float)[:, k, None] - g[None, :]), 1)]
    return out


# ---------------------------------------------------------------- C1 task: rebuild T-7 (= V1 final) with capture
def c1_encoder_task(task):
    q, seed, out, smoke = task
    guard = run_t.setup(out)
    from v2.models import recipe
    jpath, npath = paths(out, "encoders", q, "C1", seed)
    lpath = latent_path(out, "C1", q, seed)
    if jpath.exists() and npath.exists() and lpath.exists():
        return q, "C1enc", seed, "cached", guard["denied"]
    t = time.time()
    fd = fold_data(q)
    sd = np.asarray(fd.scaler.wellness_scale, float)
    plog = lambda *a: log(f"[{q} T7 s{seed}]", *a)  # noqa: E731
    p, meta = recipe.fit_v1_final(fd, 7, seed, max_epochs=3 if smoke else recipe.MAX_EPOCHS, log=plog, in_sample=True,
                                  capture=lambda sel, fin: run_d.save_latents(lpath, sel, fin, sd))
    meta = {"quarter": q, "history": 7, "seed": seed, "smoke": smoke, "seconds": round(time.time() - t, 1), **meta}
    npath.parent.mkdir(parents=True, exist_ok=True)
    np.savez(npath, prediction=p, window_id=window_ids(fd.eval))
    run_d.dump(jpath, meta)
    return q, "C1enc", seed, "fitted", guard["denied"]


# ---------------------------------------------------------------- C2 task: regenerate concat exactly (R0 wrapper)
def _hidden(model, x, bs=128):
    import torch
    model.eval()
    with torch.no_grad():
        xt = torch.as_tensor(x, dtype=torch.float32)
        return torch.cat([model.final_hidden(xt[i:i + bs]) for i in range(0, len(xt), bs)]).numpy()


def c2_concat_task(task):
    q, seed, out, smoke = task
    from v2.r0 import run_r0
    run = run_r0._setup(out, smoke)       # frozen robustness_dev setup: deterministic torch, devdata, write guard on out
    denied = lambda: run._GUARD["counters"]["denied"]  # noqa: E731
    jpath, npath = paths(out, "encoders", q, "C2", seed)
    lpath = latent_path(out, "C2", q, seed)
    if jpath.exists() and npath.exists() and lpath.exists():
        return q, "C2net", seed, "cached", denied()
    from dataclasses import asdict
    from confirmation import metric
    from synth_v0.supervised_mlp import MLPTrainingConfig, predict_standardized
    t = time.time()
    frozen_cfg = json.loads((ROOT / "analysis" / "supervised_attention_h7" / "training_config.json").read_text())
    config = MLPTrainingConfig()
    if any(asdict(config)[k] != frozen_cfg[k] for k in asdict(config)):
        raise RuntimeError("MLPTrainingConfig differs from the frozen supervised_attention_h7 training_config.json")
    d = run_r0.split_dict(q)
    tr, it, iv, idtr, sc, sd = d["train"], d["it"], d["iv"], d["idtr"], d["scaler"], d["sd"]
    x, ys = d["xtr"], tr.y_standardized
    cached = json.loads((R0 / q / f"concat_seed{seed}.json").read_text())
    epochs = 3 if smoke else cached["best_epoch"]
    sel_model = run._fusion_fixed_epochs(x[it], ys[it], idtr[it], seed, epochs, config)
    p_in = predict_standardized(sel_model, x[iv], config.batch_size).astype(float) * sc.wellness_scale + sc.wellness_mean
    inner_plain = float(metric.score(tr.y_raw[iv], p_in, idtr[iv], sd))
    final = run._fusion_fixed_epochs(x, ys, idtr, seed, epochs, config)
    p = predict_standardized(final, d["xev"], config.batch_size).astype(float) * sc.wellness_scale + sc.wellness_mean
    B_tr, B_ev = d["Btr"][:, :7], d["Bev"][:, :7]
    sel = {"Z_fit": _hidden(sel_model, x[it]), "y_fit": tr.y_raw[it], "ids_fit": idtr[it], "b_fit": B_tr[it],
           "Z_eval": _hidden(sel_model, x[iv]), "y_eval": tr.y_raw[iv], "ids_eval": idtr[iv], "b_eval": B_tr[iv]}
    fin = {"Z_fit": _hidden(final, x), "y_fit": tr.y_raw, "ids_fit": idtr, "b_fit": B_tr, "Z_eval": _hidden(final, d["xev"]),
           "b_eval": B_ev}
    run_d.save_latents(lpath, sel, fin, sd)
    wid = np.array([w.rsplit("|", 1)[0] for w in d["ev"].window_id.astype(str)])
    meta = {"quarter": q, "seed": seed, "smoke": smoke, "epochs": epochs, "inner_score_plain": inner_plain,
            "seconds": round(time.time() - t, 1)}
    npath.parent.mkdir(parents=True, exist_ok=True)
    np.savez(npath, prediction=p, window_id=wid)
    run_d.dump(jpath, meta)
    log(f"[{q} concat s{seed}] regenerated in {meta['seconds']}s (epochs {epochs}, inner {inner_plain:.6f})")
    return q, "C2net", seed, "fitted", denied()


# ---------------------------------------------------------------- readout task (C1, C2): D2 readout, E1-E4, MAE
def readout_task(task):
    q, ctrl, seed, out, smoke = task
    guard = run_t.setup(out)
    from v2.models import readout
    jpath, npath = paths(out, "readouts", q, ctrl, seed)
    if jpath.exists() and npath.exists():
        return q, ctrl, seed, "cached", guard["denied"]
    t = time.time()
    sel, fin, sd = run_d.load_latents(latent_path(out, ctrl, q, seed))
    inner, hp, p = readout.gated_readout(sel, fin, sd, seed=0, loss="mae")
    if not np.isfinite(p).all():
        raise RuntimeError("non-finite predictions")
    with np.load(paths(out, "encoders", q, ctrl, seed)[1], allow_pickle=False) as z:
        wid = z["window_id"]
    meta = {"quarter": q, "control": ctrl, "seed": seed, "readout_seed": 0, "loss": "mae", "smoke": smoke, "inner_score": inner,
            "latent_dim": int(sel["Z_fit"].shape[1]), "seconds": round(time.time() - t, 1), "protocol_sha256": sha(PROTOCOL), **hp}
    npath.parent.mkdir(parents=True, exist_ok=True)
    np.savez(npath, prediction=p, window_id=wid)
    run_d.dump(jpath, meta)
    log(f"[{q} {ctrl} s{seed}] readout done in {meta['seconds']}s (stop {hp['stop_epoch']}, inner {inner:.5f})")
    return q, ctrl, seed, "fitted", guard["denied"]


def run_pool(fn, tasks, out, smoke):
    ctx = mp.get_context("spawn")
    denied = 0
    log(f"{len(tasks)} tasks ({fn.__name__})")
    with ctx.Pool(4) as pool:
        for q, arm, seed, status, den in pool.imap_unordered(fn, [(*t, str(out), smoke) for t in tasks]):
            denied = max(denied, den)
            log(f"{q} {arm} s{seed}: {status}")
    return denied


# ---------------------------------------------------------------- checks (§3)
C1_KEYS = ("encoder_best_epoch", "encoder_epochs_run", "encoder_inner_probe", "readout_stop_epoch", "blend_weights",
           "inner_score", "inner_fit_score", "train_score", "encoder_history")


def precheck(out=WORK):
    res = {"C1": {}, "C2": {}, "passed": True}
    for q in QUARTERS:
        for s in SEEDS:
            rj, rn = run_t.fit_paths(run_t.WORK, q, 7, s)
            ref = json.loads(rj.read_text())
            with np.load(rn) as z:
                t7, t7w = z["prediction"], z["window_id"]
            with np.load(R0 / q / f"aux_0.3_seed{s}.npz") as z:
                v1 = z["prediction"]
            ej, en = paths(out, "encoders", q, "C1", s)
            m = json.loads(ej.read_text())
            with np.load(en) as z:
                p, w = z["prediction"], z["window_id"]
            c = {"identical_to_T7": bool(np.array_equal(p, t7) and np.array_equal(w, t7w)), "identical_to_R0_v1_final": bool(np.array_equal(p, v1)),
                 "max_abs_diff_T7": float(np.abs(p - t7).max()), "fields_identical": {k: m[k] == ref[k] for k in C1_KEYS}}
            c["passed"] = c["identical_to_T7"] and c["identical_to_R0_v1_final"] and all(c["fields_identical"].values())
            res["C1"][f"{q} s{s}"] = c
            res["passed"] &= c["passed"]
            cj = json.loads((R0 / q / f"concat_seed{s}.json").read_text())
            with np.load(R0 / q / f"concat_seed{s}.npz") as z:
                cp = z["prediction"]
            ej, en = paths(out, "encoders", q, "C2", s)
            m = json.loads(ej.read_text())
            with np.load(en) as z:
                p, w = z["prediction"], z["window_id"]
            c = {"final_identical_to_R0_concat": bool(np.array_equal(p, cp) and np.array_equal(w, t7w)),
                 "max_abs_diff": float(np.abs(p - cp).max()), "epochs": m["epochs"], "cached_best_epoch": cj["best_epoch"],
                 "inner_identical": m["inner_score_plain"] == cj["inner_score"]}
            c["passed"] = c["final_identical_to_R0_concat"] and c["inner_identical"] and m["epochs"] == cj["best_epoch"]
            res["C2"][f"{q} s{s}"] = c
            res["passed"] &= c["passed"]
    return res


# ---------------------------------------------------------------- analysis
ARMS = ("C1", "C2", "C3", "C4", "MAE", "D0", "v1_final", "concat_blend", "r7")
LABEL = {"C1": "C1 V1-final encoders (7 d) + D2 readout", "C2": "C2 concat net + D2 readout", "C3": "C3 7-day median",
         "C4": "C4 V2-T14 rounded to valid responses", "MAE": "V2-T14-MAE (incumbent)", "D0": "V2-T14 (MSE readout + blend)",
         "v1_final": "V1 final (R0)", "concat_blend": "concat + blend (R0)", "r7": "7-day mean"}
CTRL = ("C1", "C2", "C3", "C4")
CONTRASTS = ([(f"{c} - V2-T14-MAE", c, "MAE") for c in CTRL] + [(f"{c} - V1 final", c, "v1_final") for c in CTRL] +
             [("C2 - concat + blend", "C2", "concat_blend"), ("C3 - 7-day mean", "C3", "r7"), ("C4 - V2-T14", "C4", "D0")])
DECOMP = [("MAE readout at 7 days: C1 - V1 final", "C1", "v1_final"), ("history under MAE: V2-T14-MAE - C1", "MAE", "C1"),
          ("total: V2-T14-MAE - V1 final", "MAE", "v1_final"), ("reference, history under MSE + blend: V2-T14 - V1 final", "D0", "v1_final")]
DREF = {"MAE": "D2", "D0": "D0", "v1_final": "v1_final", "r7": "r7"}


def load(q, arm, fd, d0_preds):
    ids = window_ids(fd.eval)
    if arm == "MAE":
        preds = []
        for s in SEEDS:
            with np.load(run_d.readout_paths(run_d.WORK, q, "D2", s)[1], allow_pickle=False) as z:
                if not np.array_equal(z["window_id"], ids):
                    raise RuntimeError(f"STOP: {q} D2 s{s}: evaluation keys differ")
                preds.append(z["prediction"])
        return preds, None
    if arm == "D0":
        return run_t.load_arm(q, "T14", fd)
    if arm in ("v1_final", "concat_blend", "r7"):
        return run_t.load_arm(q, arm, fd)
    if arm == "C3":
        return [rolling_median_7d(fd.eval, fd.scaler)], None
    if arm == "C4":
        g = response_grids(fd.train.y_raw)
        return [round_to_grid(p, g) for p in d0_preds], None
    preds, metas = [], []
    for s in SEEDS:
        jp, npz = paths(WORK, "readouts", q, arm, s)
        with np.load(npz, allow_pickle=False) as z:
            if not np.array_equal(z["window_id"], ids):
                raise RuntimeError(f"STOP: {q} {arm} s{s}: evaluation keys differ")
            preds.append(z["prediction"])
        metas.append(json.loads(jp.read_text()))
    return preds, metas


def analyse(denied, pre):
    from confirmation import metric
    from v2.stage_t import stats as S
    dres = json.loads(D_RESULTS.read_text())
    out = {"protocol_sha256": sha(PROTOCOL), "code_sha256": code_hashes(), "guard_denied": denied, "precheck": pre,
           "configurations": {"note": "stage DC is descriptive and not counted in the 15-configuration cap", "cumulative_v2": 10, "cap": 15},
           "quarters": {}}
    names = [n for n, _, _ in CONTRASTS] + [n for n, _, _ in DECOMP]
    pairs = {n: (a, b) for n, a, b in CONTRASTS + DECOMP}
    perq = {n: {} for n in names}
    for q in QUARTERS:
        fd = fold_data(q)
        y, ids, sd = fd.eval.y_raw, fd.eval.athlete_id.astype(str), np.asarray(fd.scaler.wellness_scale, float)
        athletes = np.unique(ids)
        mult = S.multiplicities(len(athletes))
        qo = {"arms": {}, "contrasts": {}, "fits": {}, "bias": {}, "within_athlete_sd_ratio": {}}
        if q == QUARTERS[0]:
            out["response_grids"] = {t: [float(g[0]), float(g[-1]), float(g[1] - g[0])] for t, g in zip(run_t.TARGETS, response_grids(fd.train.y_raw))}
        d0, _ = run_t.load_arm(q, "T14", fd)
        comp = {}
        for arm in ARMS:
            preds, metas = load(q, arm, fd, d0)
            per_seed = [float(metric.score(y, p, ids, sd)) for p in preds]
            if arm in DREF and per_seed != dres["quarters"][q]["arms"][DREF[arm]]["per_seed"]:
                raise RuntimeError(f"STOP: {q} {arm}: reused scores do not reproduce stage D")
            cs = []
            for p in preds:
                a, cc = metric.athlete_composites(y, p, ids, sd)
                assert np.array_equal(np.asarray(a).astype(str), athletes)
                cs.append(cc)
            comp[arm] = np.mean(cs, 0)
            qo["arms"][arm] = {"score": float(np.mean(per_seed)), "per_seed": per_seed,
                               "per_variable": np.mean([metric.per_variable(y, p, ids, sd) for p in preds], 0).tolist()}
            bs_ = [S.bias_share(y, p, ids, sd) for p in preds]
            qo["bias"][arm] = float(np.mean([b[0] for b in bs_]))
            ds = [S.dispersion(y, p, ids) for p in preds]
            qo["within_athlete_sd_ratio"][arm] = [float(np.mean([dd[i]["within_athlete_sd_ratio"] for dd in ds])) for i in range(7)]
            if arm in ("C1", "C2"):
                qo["fits"][arm] = [{k: m[k] for k in ("stop_epoch", "inner_score", "alpha_final", "latent_dim", "seconds")} for m in metas]
        for n in names:
            a, b = pairs[n]
            diff = comp[a] - comp[b]
            perq[n][q] = {"athletes": athletes.tolist(), "athlete_delta": diff.tolist(),
                          "delta": qo["arms"][a]["score"] - qo["arms"][b]["score"], "ci": S.ci(diff, mult)}
            qo["contrasts"][n] = {"delta": perq[n][q]["delta"], "ci": perq[n][q]["ci"]}
        out["quarters"][q] = qo
    out["combined"] = {n: S.combined(perq[n]) for n in names}
    dn = [n for n, _, _ in DECOMP]
    out["decomposition_adds_up"] = bool(abs(out["combined"][dn[0]]["mean_delta"] + out["combined"][dn[1]]["mean_delta"]
                                            - out["combined"][dn[2]]["mean_delta"]) < 1e-12)
    mq = lambda f: float(np.mean([f(out["quarters"][q]) for q in QUARTERS]))  # noqa: E731
    out["mean_over_quarters"] = {arm: {"score": mq(lambda o: o["arms"][arm]["score"]),
                                       "per_seed": [mq(lambda o: o["arms"][arm]["per_seed"][i]) for i in range(len(out["quarters"][QUARTERS[0]]["arms"][arm]["per_seed"]))],
                                       "per_variable": np.mean([out["quarters"][q]["arms"][arm]["per_variable"] for q in QUARTERS], 0).tolist(),
                                       "bias_share_of_mse": mq(lambda o: o["bias"][arm]),
                                       "within_athlete_sd_ratio": np.mean([out["quarters"][q]["within_athlete_sd_ratio"][arm] for q in QUARTERS], 0).tolist()}
                                 for arm in ARMS}
    return out


def report(out):
    T = run_t.TARGETS
    L = ["# Stage DC: fairness controls for V2-T14-MAE", "",
         f"Protocol `v2/protocols/DC.md` (sha256 `{out['protocol_sha256'][:16]}…`). **Descriptive only; not counted in the "
         f"15-configuration cap** (running total stays {out['configurations']['cumulative_v2']}/15). Development data only (≤ 2021-09-30). "
         f"Guard denials: {out['guard_denied']}. Equal-athlete standardized MAE, primary population; seeds 0/1/2 scored separately and "
         "averaged; readout seed 0. Every CI is a paired whole-athlete bootstrap (2,000 draws, seed 1729), combined over quarters.", "",
         "## 1. Checks (§3)", ""]
    c1 = out["precheck"]["C1"]; c2 = out["precheck"]["C2"]
    L += [f"- C1: rebuilt T-7 encoders identical to the stage-T T-7 fits and to R0 V1 final in "
          f"{sum(v['passed'] for v in c1.values())}/12 fits (max prediction difference {max(v['max_abs_diff_T7'] for v in c1.values()):.3g}; "
          "selection fields, inner score and encoder history identical).",
          f"- C2: regenerated concat networks identical to the R0 concat fits in {sum(v['passed'] for v in c2.values())}/12 fits "
          f"(max prediction difference {max(v['max_abs_diff'] for v in c2.values()):.3g}; inner score and epochs identical).",
          "", "## 2. Scores", "", "| Arm | " + " | ".join(QUARTERS) + " | mean | per seed (mean over quarters) |", "|---|" + "---:|" * 5 + "---|"]
    for arm in ARMS:
        m = out["mean_over_quarters"][arm]
        L.append(f"| {LABEL[arm]} | " + " | ".join(f6(out['quarters'][q]['arms'][arm]['score']) for q in QUARTERS) +
                 f" | **{f6(m['score'])}** | {', '.join(f6(x) for x in m['per_seed'])} |")
    hdr = ["| Contrast | " + " | ".join(QUARTERS) + " | mean Δ | combined 95% CI | quarters < 0 |", "|---|" + "---|" * 4 + "---:|---|---:|"]

    def rows(ns):
        for n in ns:
            c = out["combined"][n]
            cells = [f"{c['per_quarter'][q]['delta']:+.4f} {ci_s(c['per_quarter'][q]['ci'])}" for q in QUARTERS]
            yield f"| {n} | " + " | ".join(cells) + f" | {c['mean_delta']:+.4f} | {ci_s(c['combined_ci'])} | {c['quarters_favouring_first']}/4 |"
    L += ["", "## 3. Controls vs V2-T14-MAE and vs V1 final (Δ = first − second; negative favours the first; all descriptive)", "", *hdr,
          *rows([n for n, _, _ in CONTRASTS])]
    L += ["", "## 4. Decomposition: V1 final → C1 → V2-T14-MAE", "", *hdr, *rows([n for n, _, _ in DECOMP]), "",
          f"The two steps add up to the total exactly: {out['decomposition_adds_up']}."]
    L += ["", "## 5. Per-target MAE / SD (mean over quarters)", "", "| Arm | " + " | ".join(T) + " |", "|---|" + "---:|" * 7]
    for arm in ARMS:
        L.append(f"| {LABEL[arm]} | " + " | ".join(f"{x:.4f}" for x in out["mean_over_quarters"][arm]["per_variable"]) + " |")
    L += ["", "## 6. Athlete-bias share and within-athlete spread (mean over seeds and quarters)", "",
          "| Arm | bias share of MSE | " + " | ".join(f"SD ratio {t}" for t in T) + " |", "|---|---:|" + "---:|" * 7]
    for arm in ARMS:
        m = out["mean_over_quarters"][arm]
        L.append(f"| {LABEL[arm]} | {100 * m['bias_share_of_mse']:.2f}% | " + " | ".join(f"{x:.3f}" for x in m["within_athlete_sd_ratio"]) + " |")
    L += ["", "## 7. C1 and C2 readout records", "", "| Control | Quarter | latent dim | stop epoch per seed | inner score per seed |", "|---|---|---:|---|---|"]
    for arm in ("C1", "C2"):
        for q in QUARTERS:
            fs = out["quarters"][q]["fits"][arm]
            L.append(f"| {arm} | {q} | {fs[0]['latent_dim']} | {', '.join(str(f['stop_epoch']) for f in fs)} | "
                     f"{', '.join(format(f['inner_score'], '.5f') for f in fs)} |")
    L += ["", "Final α per target (mean over seeds and quarters):", "", "| Control | " + " | ".join(T) + " |", "|---|" + "---:|" * 7]
    for arm in ("C1", "C2"):
        a = np.mean([f["alpha_final"] for q in QUARTERS for f in out["quarters"][q]["fits"][arm]], 0)
        L.append(f"| {arm} | " + " | ".join(f"{x:.3f}" for x in a) + " |")
    g = out["response_grids"]
    L += ["", "C4 response grids (2020-Q4 training side; min, max, step): " + "; ".join(f"{t} {v[0]:g}–{v[1]:g} by {v[2]:g}" for t, v in g.items()) + "."]
    return "\n".join(L) + "\n"


def main():
    phase = sys.argv[1]
    if phase == "smoke":
        out = Path(sys.argv[2])
        denied = run_pool(c1_encoder_task, [("2020-Q4", 0)], out, True)
        denied = max(denied, run_pool(c2_concat_task, [("2020-Q4", 0)], out, True))
        denied = max(denied, run_pool(readout_task, [("2020-Q4", c, 0) for c in ("C1", "C2")], out, True))
        for c in ("C1", "C2"):
            m = json.loads(paths(out, "readouts", "2020-Q4", c, 0)[0].read_text())
            log(f"smoke {c}: latent dim {m['latent_dim']}, stop {m['stop_epoch']}, inner {m['inner_score']:.5f}")
        log(f"smoke done; guard denials {denied}")
        return
    if phase != "run":
        raise SystemExit("phase: run | smoke DIR")
    WORK.mkdir(parents=True, exist_ok=True)
    RES.mkdir(parents=True, exist_ok=True)
    tasks = [(q, s) for q in QUARTERS for s in SEEDS]
    denied = run_pool(c1_encoder_task, tasks, WORK, False)
    denied = max(denied, run_pool(c2_concat_task, tasks, WORK, False))
    pre = precheck()
    (RES / "precheck.json").write_text(json.dumps(pre, indent=1), encoding="utf-8")
    log(f"checks: C1 {sum(v['passed'] for v in pre['C1'].values())}/12, C2 {sum(v['passed'] for v in pre['C2'].values())}/12")
    if not pre["passed"] or denied:
        log("STOP: checks failed" if not pre["passed"] else "STOP: guard denials")
        return
    denied = max(denied, run_pool(readout_task, [(q, c, s) for c in ("C1", "C2") for q, s in tasks], WORK, False))
    if denied:
        log("STOP: guard denials")
        return
    out = analyse(denied, pre)
    (RES / "results.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    (RES / "REPORT.md").write_text(report(out), encoding="utf-8")
    m = out["mean_over_quarters"]
    log("done: " + ", ".join(f"{a} {m[a]['score']:.6f}" for a in ARMS))


if __name__ == "__main__":
    main()
