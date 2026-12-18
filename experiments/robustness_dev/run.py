"""Development robustness of the pre-chosen improved model on rolling-origin quarters (see PROTOCOL.md).

Development data only (<= 2021-09-30), loaded through devdata with guard_dates on every date. Arms follow
experiments/improve step for step by importing its functions unchanged (encoder selection on the inner slice ->
encoder refit on the whole training side; readout selection on the selection encoder -> readout refit on the final
encoder). Supervised concat: frozen V0 train_fusion for epoch selection on the inner slice, then a refit for that many
epochs (exactness-checked wrapper of the same loop).

Usage (from the repository root, 4 worker processes, 1 torch thread each):
  .venv/bin/python -B -m experiments.robustness_dev.run smoke  <scratch dir>   # code-path check, outside the repo
  .venv/bin/python -B -m experiments.robustness_dev.run dev                    # equivalence check 1 + references
  .venv/bin/python -B -m experiments.robustness_dev.run blocks                 # the 4 blocks (needs check 1 PASS)
Resumable: cached fits under fits/ are reused. Each finished block is committed and pushed to cloud-dev.
"""
import datetime
import hashlib
import json
import multiprocessing as mp
import os
import subprocess
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
for _p in (str(ROOT / "synth"), str(ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = ROOT / "experiments" / "robustness_dev"
OUT = HERE                       # overridden by the smoke run (scratch directory outside the repository)
SMOKE = False
SEEDS = (0, 1, 2)
ARMS = ("aux_0.3", "control", "concat")
DEV = "dev"
BLOCKS = {"2020-Q4": ("2020-10-01", "2020-12-31"), "2021-Q1": ("2021-01-01", "2021-03-31"),
          "2021-Q2": ("2021-04-01", "2021-06-30"), "2021-Q3": ("2021-07-01", "2021-09-30")}
LEAST_EXPOSED = ("2020-Q4", "2021-Q1")
# Frozen preflight presence counts (retro_prep/preflight_manifest.json), asserted on every load.
EXPECTED = {"2020-Q4": dict(train=4672, inner_fit=3362, inner_slice=1114, eval=1950, eval_athletes=35, ath14=31, eval14=1933),
            "2021-Q1": dict(train=6759, inner_fit=5824, inner_slice=759, eval=2556, eval_athletes=41, ath14=39, eval14=2545),
            "2021-Q2": dict(train=9150, inner_fit=7657, inner_slice=1278, eval=2397, eval_athletes=42, ath14=39, eval14=2372),
            "2021-Q3": dict(train=11563, inner_fit=10261, inner_slice=1110, eval=2830, eval_athletes=47, ath14=44, eval14=2802)}
IMPROVE_REF = {"aux_0.3": "aux_0.3|L4|blend|mlp", "control": "control|L4|plain|mlp"}
VARIANT = {"aux_0.3": "blend", "control": "plain"}
FROZEN_CONCAT = 0.563326
COMPARISONS = (("improved - refit control", "aux_0.3", "control"), ("improved - supervised concat", "aux_0.3", "concat"),
               ("improved - 7-day mean", "aux_0.3", "r7"))
# PROTOCOL.md section 9 (amendment 1): two blend comparison arms; the improved arm and its cached fits are unchanged.
ARMS_A1 = ("aux_0.3", "control", "concat", "concat_blend", "control_blend")
NEW_A1 = ("concat_blend", "control_blend")
COMPARISONS_A1 = (("improved - concat+blend", "aux_0.3", "concat_blend"), ("improved - control+blend", "aux_0.3", "control_blend"),
                  ("concat+blend - 7-day mean", "concat_blend", "r7"))
CONTROL_BLEND_REF = "control|L4|blend|mlp"
EQ_TOL = 1e-6
T0 = time.time()
_CACHE = {}
_GUARD = {}


def log(*a):
    print(f"[{time.time() - T0:8.1f}s]", *a, flush=True)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _setup(out, smoke):
    """Per-process setup: deterministic torch, devdata redirection, write guard confined to OUT."""
    global OUT, SMOKE
    OUT, SMOKE = Path(out), smoke
    import torch
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    import devdata
    devdata.activate()
    from confirmation import inference
    if "counters" not in _GUARD:
        _GUARD["counters"] = inference.install_guard(OUT, "dev-reproduction")
    if smoke:
        from experiments.improve import readouts as ro
        ro._mlp_select.__defaults__ = (0, 3)          # smoke only: 3 readout epochs


# ------------------------------------------------------------------ splits
def split_cfg(split):
    from confirmation import inference
    from synth_v0.calendar_pipeline import CalendarConfig
    if split == DEV:
        return inference.frozen_cfg()
    s, e = (pd.Timestamp(x) for x in BLOCKS[split])
    d = lambda t: t.strftime("%Y-%m-%d")
    after = e + pd.Timedelta(days=1)   # labels only (CalendarConfig needs a test range past its purge); never gathered
    return CalendarConfig(train_start="2020-01-01", train_end=d(s - pd.Timedelta(days=8)), val_start=d(s - pd.Timedelta(days=7)),
                          val_end=d(e), test_start=d(after), test_end=d(after + pd.Timedelta(days=30)))


def inner_masks(dates, train_end):
    d = np.asarray(dates).astype("datetime64[D]")
    te = np.datetime64(train_end)
    inner_start = te - np.timedelta64(41, "D")
    return d <= inner_start - np.timedelta64(8, "D"), d >= inner_start


def load_split(split):
    if split in _CACHE:
        return _CACHE[split]
    import devdata
    from confirmation._frozen import WELLNESS
    from synth_v0.calendar_baselines import MeanReference, history_predictions
    from synth_v0.calendar_features import DayStandardizer, gather_windows
    from synth_v0.calendar_pipeline import build_window_manifest
    from diagnostics import lib
    day, info = devdata.load_calendar()
    devdata.guard_dates(day.date, "calendar")
    cfg = split_cfg(split)
    man = build_window_manifest(day, cfg)
    tr = man[man.cohort_inclusive & man.split.eq("train")].reset_index(drop=True)
    ev = man[man.cohort_inclusive & man.split.eq("val")].reset_index(drop=True)
    scaler = DayStandardizer.fit(day, cfg)
    train, evw = gather_windows(day, tr, scaler, cfg), gather_windows(day, ev, scaler, cfg)
    td = devdata.guard_dates(train.target_date, f"{split} training targets")
    ed = devdata.guard_dates(evw.target_date, f"{split} evaluation targets")
    it, iv = inner_masks(td, cfg.train_end)
    idtr, idev = train.athlete_id.astype(str), evw.athlete_id.astype(str)
    counts = pd.Series(idev).value_counts()
    ath14 = np.array(sorted(counts.index[counts >= 14]), str)
    got = dict(train=int(len(td)), inner_fit=int(it.sum()), inner_slice=int(iv.sum()), eval=int(len(ed)),
               eval_athletes=int(len(counts)), ath14=int(len(ath14)), eval14=int(np.isin(idev, ath14).sum()))
    checks = {**info, **got, "train_targets": [str(td.min()), str(td.max())], "eval_targets": [str(ed.min()), str(ed.max())],
              "inner_fit_end": str(td[it].max()), "inner_slice": [str(td[iv].min()), str(td[iv].max())]}
    if split == DEV:
        assert str(td.max()) <= "2021-06-30" and str(ed.min()) >= "2021-07-08" and str(ed.max()) <= "2021-09-30"
        assert np.array_equal(it, lib.inner_masks(td)[0]) and np.array_equal(iv, lib.inner_masks(td)[1])
        frozen = devdata.frozen_scaler()
        checks["normalizer_equals_frozen"] = bool(all(np.array_equal(getattr(scaler, k), getattr(frozen, k))
                                                      for k in ("mean", "scale", "wellness_mean", "wellness_scale")))
        from synth_v0.calendar_features import CalendarWindows
        for name, w in (("train", train), ("validation", evw)):
            with np.load(devdata.PACKS / f"{name}_tensors.npz", allow_pickle=False) as z:
                checks[f"{name}_equals_frozen_pack"] = bool(all(
                    np.array_equal(getattr(w, k), z[k], equal_nan=np.issubdtype(z[k].dtype, np.floating))
                    for k in CalendarWindows.__dataclass_fields__))
        if not (checks["normalizer_equals_frozen"] and checks["train_equals_frozen_pack"] and checks["validation_equals_frozen_pack"]):
            raise RuntimeError(f"development split differs from the frozen packs/normalizer: {checks}")
    else:
        if got != EXPECTED[split]:
            raise RuntimeError(f"{split}: counts {got} differ from the frozen preflight {EXPECTED[split]}")
        assert str(ed.min()) >= BLOCKS[split][0] and str(ed.max()) <= BLOCKS[split][1]
    fit = MeanReference.fit(day, cfg)
    means = MeanReference(fit.athlete_means, scaler.wellness_mean.copy(), fit.fit_ids)   # population fallback as improve

    def baselines(w):
        bp, _ = history_predictions(w, means)
        return np.hstack([bp["rolling_mean_7d"], bp["persistence"], means.predict(w.athlete_id.astype(str))])
    Btr, Bev = baselines(train), baselines(evw)
    if split == DEV:
        from confirmation import inference
        table = pd.read_csv(inference.ATHLETE_MEANS).set_index("athlete_id")[WELLNESS]
        frozen_means = MeanReference(table, scaler.wellness_mean.copy(), set(table.index))
        r7_frozen, _ = history_predictions(evw, frozen_means)
        checks["r7_max_abs_diff_vs_frozen_means"] = float(np.abs(Bev[:, :7] - r7_frozen["rolling_mean_7d"]).max())
    d = dict(split=split, cfg=cfg, train=train, ev=evw, scaler=scaler, sd=np.asarray(scaler.wellness_scale, float),
             it=it, iv=iv, idtr=idtr, idev=idev, Btr=Btr, Bev=Bev, ath14=ath14, checks=checks,
             xtr=lib.inputs(train), xev=lib.inputs(evw))
    _CACHE[split] = d
    return d


# ------------------------------------------------------------------ fits
def fit_paths(split, arm, seed):
    base = OUT / "fits" / split
    return base / f"{arm}_seed{seed}.json", base / f"{arm}_seed{seed}.npz"


def encoder_fit(d, arm, seed, plog, variant=None):
    from experiments.improve import encoders as enc
    from experiments.improve import readouts as ro
    tr, it, iv, idtr, sd = d["train"], d["it"], d["iv"], d["idtr"], d["sd"]
    xtr, ytr = d["xtr"], tr.y_raw
    max_epochs = 2 if SMOKE else 100
    mon = {"x_fit": xtr[it], "x_val": xtr[iv], "y_fit": ytr[it], "y_val": ytr[iv], "ids_fit": idtr[it], "ids_val": idtr[iv], "sd": sd}
    arm_sel, info = enc.train(arm, seed, xtr[it], tr.target_wellness[it], tr.y_standardized[it], idtr[it],
                              epochs=max_epochs, monitor=mon, log=plog)
    plog(f"final encoder on all {len(xtr)} training-side windows for {info['best_epoch']} epochs")
    arm_fin, _ = enc.train(arm, seed, xtr, tr.target_wellness, tr.y_standardized, idtr, epochs=info["best_epoch"], log=plog)
    Rs_tr = enc.representations(arm_sel, xtr)["L4"]
    Rf_tr, Rf_ev = enc.representations(arm_fin, xtr)["L4"], enc.representations(arm_fin, d["xev"])["L4"]
    sel = {"Z_fit": Rs_tr[it], "Z_eval": Rs_tr[iv], "y_fit": ytr[it], "y_eval": ytr[iv], "ids_fit": idtr[it],
           "ids_eval": idtr[iv], "B_fit": d["Btr"][it], "B_eval": d["Btr"][iv]}
    fin = {"Z_fit": Rf_tr, "Z_eval": Rf_ev, "y_fit": ytr, "y_eval": d["ev"].y_raw, "ids_fit": idtr, "ids_eval": d["idev"],
           "B_fit": d["Btr"], "B_eval": d["Bev"]}
    variant = variant or VARIANT[arm]
    inner, hp, p = ro.run_variant(variant, "mlp", sel, fin, sd)
    meta = {"encoder_best_epoch": info["best_epoch"], "encoder_epochs_run": info["epochs_run"],
            "encoder_inner_probe": info["inner_probe"], "readout_variant": variant, "readout_family": "mlp",
            "readout_stop_epoch": hp["base"], "blend_weights": hp["extra"], "inner_score": inner,
            "encoder_history": info["history"]}
    return p, meta


def _fusion_fixed_epochs(x, y, ids, seed, epochs, config, fusion_kind="concat", variant="both"):
    """train_fusion's training loop (synth_v0/attention_training.py) for a fixed number of epochs, no validation;
    returns the last epoch's model. Exactness is checked by the caller against train_fusion itself."""
    import random
    import torch
    from torch import nn
    from synth_v0.calendar_baselines import athlete_weights
    from synth_v0.supervised_attention import SupervisedFusion
    from synth_v0.supervised_mlp import weighted_standardized_mse
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    model = SupervisedFusion(fusion_kind, variant).cpu()
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    x, y = torch.as_tensor(x, dtype=torch.float32), torch.as_tensor(y, dtype=torch.float32)
    weights = torch.as_tensor(athlete_weights(ids), dtype=torch.float32)
    for _ in range(epochs):
        model.train()
        order = torch.randperm(len(x), generator=generator)
        for start in range(0, len(x), config.batch_size):
            batch = order[start:start + config.batch_size]
            optimizer.zero_grad(set_to_none=True)
            loss = weighted_standardized_mse(model(x[batch]), y[batch], weights[batch])
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite training loss")
            loss.backward()
            if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()) or any(p.grad is None for p in model.gru.parameters()):
                raise ValueError("Missing or nonfinite parameter gradients")
            nn.utils.clip_grad_norm_(model.parameters(), config.gradient_clip, error_if_nonfinite=True)
            optimizer.step()
    model.eval()
    return model


def concat_fit(d, seed, plog):
    from dataclasses import asdict, replace
    from confirmation import metric
    from synth_v0.attention_training import train_fusion
    from synth_v0.supervised_mlp import MLPTrainingConfig, predict_standardized
    frozen_cfg = json.loads((ROOT / "analysis" / "supervised_attention_h7" / "training_config.json").read_text())
    config = MLPTrainingConfig()
    if any(asdict(config)[k] != frozen_cfg[k] for k in asdict(config)):
        raise RuntimeError("MLPTrainingConfig differs from the frozen supervised_attention_h7 training_config.json")
    if SMOKE:
        config = replace(config, max_epochs=3)
    tr, it, iv, idtr, sc = d["train"], d["it"], d["iv"], d["idtr"], d["scaler"]
    x, ys = d["xtr"], tr.y_standardized
    ckpt = OUT / "_tmp" / f"{d['split']}_concat_seed{seed}.pt"
    _, pred_sel, history, res = train_fusion(x[it], ys[it], idtr[it], x[iv], ys[iv], idtr[iv], ckpt, seed, "both",
                                             f"robustness_dev:{d['split']}", config, progress=plog, fusion_kind="concat")
    ckpt.unlink()
    best = res["best_epoch"]
    replay = predict_standardized(_fusion_fixed_epochs(x[it], ys[it], idtr[it], seed, best, config), x[iv], config.batch_size)
    if not np.array_equal(replay, pred_sel):
        raise RuntimeError(f"concat refit wrapper does not reproduce train_fusion (max |diff| {np.abs(replay - pred_sel).max()})")
    plog(f"concat wrapper reproduces train_fusion exactly at epoch {best}; refit on all {len(x)} training-side windows")
    final = _fusion_fixed_epochs(x, ys, idtr, seed, best, config)
    p = predict_standardized(final, d["xev"], config.batch_size).astype(float) * sc.wellness_scale + sc.wellness_mean
    inner = float(metric.score(tr.y_raw[iv], pred_sel.astype(float) * sc.wellness_scale + sc.wellness_mean, idtr[iv], d["sd"]))
    meta = {"best_epoch": best, "epochs_run": res["epochs_run"], "stop_reason": res["stop_reason"],
            "inner_primary_standardized": res["validation_primary_MAE"], "inner_score": inner, "wrapper_exact": True,
            "history": history}
    return p, meta


def control_blend_fit(d, seed, plog):
    """Amendment 1 arm 6: control encoder (retrained deterministically) + blend/mlp readout (improve's control|L4|blend|mlp)."""
    p, meta = encoder_fit(d, "control", seed, plog, variant="blend")
    cached = json.loads(fit_paths(d["split"], "control", seed)[0].read_text())
    if (meta["encoder_best_epoch"], meta["encoder_epochs_run"]) != (cached["encoder_best_epoch"], cached["encoder_epochs_run"]):
        raise RuntimeError(f"control encoder epochs differ from the cached control fit: {meta['encoder_best_epoch']} vs {cached['encoder_best_epoch']}")
    meta["encoder_matches_cached_control"] = True
    return p, meta


def concat_blend_fit(d, seed, plog):
    """Amendment 1 arm 5: blend weights chosen on the concat selection model's inner-slice predictions (regenerated by the
    exactness-checked wrapper and required to reproduce the cached inner score exactly), applied to the cached refit
    concat predictions. The blend itself runs inside experiments.improve.readouts.run_variant via an identity readout."""
    from dataclasses import replace
    from confirmation import metric
    from experiments.improve import readouts as ro
    from synth_v0.supervised_mlp import MLPTrainingConfig, predict_standardized
    jc, nc = fit_paths(d["split"], "concat", seed)
    cached = json.loads(jc.read_text())
    with np.load(nc, allow_pickle=False) as z:
        if not np.array_equal(z["window_id"], d["ev"].window_id.astype(str)):
            raise RuntimeError("cached concat window order differs")
        p_final = z["prediction"]
    config = replace(MLPTrainingConfig(), max_epochs=3) if SMOKE else MLPTrainingConfig()
    tr, it, iv, idtr, sc, sd = d["train"], d["it"], d["iv"], d["idtr"], d["scaler"], d["sd"]
    x, ys = d["xtr"], tr.y_standardized
    sel_model = _fusion_fixed_epochs(x[it], ys[it], idtr[it], seed, cached["best_epoch"], config)
    p_in = predict_standardized(sel_model, x[iv], config.batch_size).astype(float) * sc.wellness_scale + sc.wellness_mean
    inner_plain = float(metric.score(tr.y_raw[iv], p_in, idtr[iv], sd))
    if inner_plain != cached["inner_score"]:
        raise RuntimeError(f"regenerated concat inner-slice predictions differ: {inner_plain!r} vs cached {cached['inner_score']!r}")
    plog(f"concat selection model regenerated exactly (epoch {cached['best_epoch']}, inner {inner_plain:.6f})")
    ytr = tr.y_raw
    sel = {"Z_fit": ytr[it], "Z_eval": p_in, "y_fit": ytr[it], "y_eval": ytr[iv], "ids_fit": idtr[it], "ids_eval": idtr[iv],
           "B_fit": d["Btr"][it], "B_eval": d["Btr"][iv]}
    fin = {"Z_fit": ytr, "Z_eval": p_final, "y_fit": ytr, "y_eval": d["ev"].y_raw, "ids_fit": idtr, "ids_eval": d["idev"],
           "B_fit": d["Btr"], "B_eval": d["Bev"]}
    saved = ro._base_fit, ro._final
    ro._base_fit = lambda family, *a: (None, lambda Z: Z)          # identity readout: Z are concat predictions
    ro._final = lambda family, hp, *a: (lambda Z: Z)
    try:
        inner, hp, p = ro.run_variant("blend", "identity", sel, fin, sd)
    finally:
        ro._base_fit, ro._final = saved
    w = np.array(hp["extra"])
    if not np.array_equal(p, (1 - w) * p_final + w * d["Bev"][:, :7]):
        raise RuntimeError("blend application differs")
    meta = {"concat_best_epoch": cached["best_epoch"], "concat_inner_score_plain": inner_plain, "inner_score": inner,
            "blend_weights": hp["extra"], "selection_model_regenerated_exactly": True}
    return p, meta


def run_fit(task):
    split, arm, seed, out, smoke = task
    _setup(out, smoke)
    from confirmation import metric
    jpath, npath = fit_paths(split, arm, seed)
    if jpath.exists() and npath.exists():
        return split, arm, seed, "cached", None, _GUARD["counters"]["denied"]
    t = time.time()
    plog = lambda *a: log(f"[{split} {arm} s{seed}]", *a)
    d = load_split(split)
    plog("start")
    fitter = {"concat": lambda: concat_fit(d, seed, plog), "concat_blend": lambda: concat_blend_fit(d, seed, plog),
              "control_blend": lambda: control_blend_fit(d, seed, plog)}.get(arm, lambda: encoder_fit(d, arm, seed, plog))
    p, meta = fitter()
    if p.shape != (len(d["idev"]), 7) or not np.isfinite(p).all():
        raise RuntimeError("bad predictions")
    score = float(metric.score(d["ev"].y_raw, p, d["idev"], d["sd"]))
    meta = {"split": split, "arm": arm, "seed": seed, "eval_score": score, "seconds": round(time.time() - t, 1),
            "protocol_sha256": sha(HERE / "PROTOCOL.md"), "code_sha256": sha(__file__), "data_checks": d["checks"], **meta}
    jpath.parent.mkdir(parents=True, exist_ok=True)
    np.savez(npath, prediction=p, window_id=d["ev"].window_id.astype(str))
    jpath.write_text(json.dumps(meta, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)), encoding="utf-8")
    plog(f"done in {meta['seconds']}s: inner {meta['inner_score']:.6f} eval {score:.6f}")
    return split, arm, seed, "fitted", score, _GUARD["counters"]["denied"]


# ------------------------------------------------------------------ assembly and statistics
def load_fits(split, arms=ARMS):
    d = load_split(split)
    fits = {}
    for arm in arms:
        for s in SEEDS:
            jpath, npath = fit_paths(split, arm, s)
            with np.load(npath, allow_pickle=False) as z:
                if not np.array_equal(z["window_id"], d["ev"].window_id.astype(str)):
                    raise RuntimeError(f"{split} {arm} s{s}: window order differs")
                fits[(arm, s)] = {"pred": z["prediction"], "meta": json.loads(jpath.read_text())}
    return d, fits


def _ci(interval):
    return [interval["lower"], interval["upper"]]


def block_stats(split, arms=ARMS, comparisons=COMPARISONS):
    from confirmation import metric
    from diagnostics import lib
    d, fits = load_fits(split, arms)
    y, ids, sd = d["ev"].y_raw, d["idev"], d["sd"]
    preds = {arm: [fits[(arm, s)]["pred"] for s in SEEDS] for arm in arms}
    preds["r7"] = [d["Bev"][:, :7]]
    out = {"split": split, "data": d["checks"], "arms": {}, "populations": {}}
    for arm in arms:
        out["arms"][arm] = {str(s): {k: v for k, v in fits[(arm, s)]["meta"].items() if k not in ("history", "encoder_history", "data_checks")}
                            for s in SEEDS}
    pops = {"primary": np.ones(len(ids), bool)}
    if split != DEV:
        pops["sensitivity_ge14"] = np.isin(ids, d["ath14"])
    for pname, m in pops.items():
        athletes = np.unique(ids[m])
        mult = lib.multiplicities(len(athletes))
        pop = {"athletes": athletes.tolist(), "windows": int(m.sum()), "arms": {}, "comparisons": {}}
        comp = {}
        for arm, plist in preds.items():
            per_seed = [float(metric.score(y[m], p[m], ids[m], sd)) for p in plist]
            cs = []
            for p in plist:
                a, c = metric.athlete_composites(y[m], p[m], ids[m], sd)
                assert np.array_equal(a.astype(str), athletes)
                cs.append(c)
            comp[arm] = np.mean(cs, 0)
            pop["arms"][arm] = {"score": float(np.mean(per_seed)), "per_seed": per_seed,
                                "per_variable": np.mean([metric.per_variable(y[m], p[m], ids[m], sd) for p in plist], 0).tolist(),
                                "athlete_composite": comp[arm].tolist()}
        for name, first, ref in comparisons:
            diff = comp[first] - comp[ref]
            pop["comparisons"][name] = {"delta": float(pop["arms"][first]["score"] - pop["arms"][ref]["score"]),
                                        "ci": _ci(lib.ci(diff, mult)),
                                        "athlete_delta": diff.tolist()}
        out["populations"][pname] = pop
    return out


def combined(blocks, pname, comparisons=COMPARISONS):
    """Joint paired bootstrap over the union of athletes across blocks (one multiplicity matrix, 2,000 draws, seed 1729)."""
    from confirmation import bootstrap as bs
    from diagnostics import lib
    union = sorted(set().union(*[blocks[b]["populations"][pname]["athletes"] for b in blocks]))
    pos = {a: i for i, a in enumerate(union)}
    M = bs.athlete_multiplicities(len(union), lib.BOOT_DRAWS, lib.BOOT_SEED).astype(float)
    res = {}
    for name, _, _ in comparisons:
        draws, deltas = [], {}
        for b, blk in blocks.items():
            pop = blk["populations"][pname]
            idx = [pos[a] for a in pop["athletes"]]
            Mb = M[:, idx]
            tot = Mb.sum(1)
            draws.append((Mb @ np.asarray(pop["comparisons"][name]["athlete_delta"])) / np.where(tot > 0, tot, np.nan))
            deltas[b] = pop["comparisons"][name]["delta"]
        stat = np.mean(draws, 0)
        ci = _ci(bs.interval(stat))
        n_neg = sum(v < 0 for v in deltas.values())
        entry = {"per_block": {b: {"delta": deltas[b], "ci": blocks[b]["populations"][pname]["comparisons"][name]["ci"]} for b in blocks},
                 "mean_delta": float(np.mean(list(deltas.values()))), "combined_ci": ci,
                 "blocks_favouring_first": int(n_neg), "blocks_favouring_second": int(sum(v > 0 for v in deltas.values())), "n_blocks": len(deltas), "athletes_in_union": len(union),
                 "draws_with_empty_block": int((~np.isfinite(stat)).sum())}
        if pname == "primary":
            excludes = ci[1] < 0 or ci[0] > 0
            entry["label"] = "robust" if (excludes and n_neg >= 3) else "not robust"
            if ci[0] > 0:
                entry["label"] = "not robust (comparator better)"
        res[name] = entry
    return res


def git_commit(paths, message):
    """Commit and push the given paths to cloud-dev (retry the push on network errors)."""
    if SMOKE:
        return
    subprocess.run(["git", "add", "--", *[str(p) for p in paths]], cwd=ROOT, check=True)
    if subprocess.run(["git", "diff", "--cached", "--quiet"], cwd=ROOT).returncode == 0:
        log("git: nothing to commit")
        return
    msg = (message + "\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>\n"
           "Claude-Session: https://claude.ai/code/session_011hEf21h6DyXoUvJJnZHbw9\n")
    subprocess.run(["git", "commit", "-q", "-m", msg], cwd=ROOT, check=True)
    for wait in (2, 4, 8, 16, 0):
        r = subprocess.run(["git", "push", "-u", "origin", "cloud-dev"], cwd=ROOT, capture_output=True, text=True)
        if r.returncode == 0:
            log(f"git: pushed '{message}'")
            return
        log(f"git push failed ({r.stderr.strip()[-200:]}); retry in {wait}s")
        time.sleep(wait)
    raise RuntimeError("git push failed after retries")


def dump(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)), encoding="utf-8")


def run_tasks(tasks, on_split_done=None):
    """Run fits in 4 spawned worker processes, ordered as given; call on_split_done(split) when a split completes."""
    remaining = {}
    for t in tasks:
        remaining.setdefault(t[0], set()).add(t[1:3])
    denied = 0
    ctx = mp.get_context("spawn")
    with ctx.Pool(4, initializer=_setup, initargs=(str(OUT), SMOKE), maxtasksperchild=None) as pool:
        for split, arm, seed, status, score, den in pool.imap_unordered(run_fit, tasks):
            denied = max(denied, den)
            log(f"fit {split} {arm} s{seed}: {status}" + (f" eval {score:.6f}" if score is not None else ""))
            remaining[split].discard((arm, seed))
            if not remaining[split] and on_split_done is not None:
                on_split_done(split)
    return denied


def tasks_for(splits, arms=ARMS):
    return [(sp, arm, s, str(OUT), SMOKE) for sp in splits for arm in arms for s in SEEDS]


# ------------------------------------------------------------------ phases
def phase_dev():
    improve = json.loads((ROOT / "experiments" / "improve" / "results.json").read_text())
    denied = run_tasks(tasks_for([DEV]))
    blk = block_stats(DEV)
    eq = {"tolerance": EQ_TOL, "rows": [], "pass": True}
    for arm, key in IMPROVE_REF.items():
        ref = improve["summary"][key]
        for s in SEEDS:
            got = blk["populations"]["primary"]["arms"][arm]["per_seed"][s]
            want = ref["val_per_seed"][s]
            info = blk["arms"][arm][str(s)]
            row = {"configuration": key, "seed": s, "improve": want, "this_run": got, "difference": got - want,
                   "within_tolerance": abs(got - want) <= EQ_TOL,
                   "encoder_epoch": [info["encoder_best_epoch"], improve["encoders"][arm][str(s)]["best_epoch"]],
                   "readout_stop_epoch": [info["readout_stop_epoch"], ref["hp"][str(s)]["base"]],
                   "blend_weights": [info["blend_weights"], ref["hp"][str(s)]["extra"]]}
            eq["rows"].append(row)
            eq["pass"] &= row["within_tolerance"]
    pop = blk["populations"]["primary"]
    refs = {"frozen concat (V0, selected on validation)": FROZEN_CONCAT,
            "honest-selection concat": pop["arms"]["concat"]["score"],
            "honest-selection refit control": pop["arms"]["control"]["score"],
            "improved (pre-chosen)": pop["arms"]["aux_0.3"]["score"], "7-day mean": pop["arms"]["r7"]["score"]}
    res = {"phase": "dev", "finished_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
           "guard_denied": denied, "equivalence_check_1": eq, "honest_selection_references": refs, "dev_split": blk}
    dump(OUT / "dev_equivalence.json", res)
    log(f"equivalence check 1: {'PASS' if eq['pass'] else 'FAIL'}; max |diff| {max(abs(r['difference']) for r in eq['rows']):.2e}")
    for r in eq["rows"]:
        log(f"  {r['configuration']} s{r['seed']}: improve {r['improve']:.10f} this {r['this_run']:.10f} diff {r['difference']:+.2e}")
    git_commit([OUT / "dev_equivalence.json", OUT / "fits" / DEV, OUT / "run.py"],
               f"robustness_dev: equivalence check 1 {'PASS' if eq['pass'] else 'FAIL'} + honest-selection dev references")
    return 0 if eq["pass"] else 1


def phase_blocks(splits=tuple(BLOCKS)):
    if not SMOKE:
        eq = json.loads((OUT / "dev_equivalence.json").read_text())["equivalence_check_1"]
        if not eq["pass"]:
            raise SystemExit("equivalence check 1 did not pass; blocks are not run")

    def done(split):
        blk = block_stats(split)
        dump(OUT / "blocks" / f"{split}.json", blk)
        p = blk["populations"]["primary"]
        log(f"block {split}: " + ", ".join(f"{k} {v['delta']:+.4f} [{v['ci'][0]:+.4f}, {v['ci'][1]:+.4f}]" for k, v in p["comparisons"].items()))
        git_commit([OUT / "blocks" / f"{split}.json", OUT / "fits" / split], f"robustness_dev: block {split} results")
    for split in splits:                       # resume: blocks whose fits are all cached are assembled immediately
        if all(all(p.exists() for p in fit_paths(split, a, s)) for a in ARMS for s in SEEDS) and not (OUT / "blocks" / f"{split}.json").exists():
            done(split)
    todo = [t for t in tasks_for(splits) if not all(p.exists() for p in fit_paths(*t[:3]))]
    denied = run_tasks(todo, done) if todo else 0
    blocks = {b: json.loads((OUT / "blocks" / f"{b}.json").read_text()) for b in splits}
    summary = {"primary": combined(blocks, "primary")}
    if not SMOKE or all("sensitivity_ge14" in blocks[b]["populations"] for b in blocks):
        summary["sensitivity_ge14"] = combined(blocks, "sensitivity_ge14")
    least = {name: {"mean_delta": float(np.mean([blocks[b]["populations"]["primary"]["comparisons"][name]["delta"] for b in LEAST_EXPOSED if b in blocks])),
                    "signs": {b: ("-" if blocks[b]["populations"]["primary"]["comparisons"][name]["delta"] < 0 else "+") for b in LEAST_EXPOSED if b in blocks}}
             for name, _, _ in COMPARISONS}
    res = {"phase": "blocks", "finished_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(), "guard_denied": denied,
           "protocol_sha256": sha(HERE / "PROTOCOL.md"), "code_sha256": sha(__file__),
           "code_sha256_per_fit": sorted({json.loads(fit_paths(b, a, s)[0].read_text())["code_sha256"] for b in splits for a in ARMS for s in SEEDS}),
           "summary": summary, "least_exposed_descriptive": least,
           "blocks": {b: {pn: {"arms": {a: {k: v for k, v in x.items() if k != "athlete_composite"} for a, x in p["arms"].items()},
                               "comparisons": {c: {k: v for k, v in x.items() if k != "athlete_delta"} for c, x in p["comparisons"].items()},
                               "windows": p["windows"], "athletes": len(p["athletes"])}
                          for pn, p in blocks[b]["populations"].items()} for b in splits}}
    dump(OUT / "results.json", res)
    for name, e in summary["primary"].items():
        log(f"{name}: mean {e['mean_delta']:+.4f} combined [{e['combined_ci'][0]:+.4f}, {e['combined_ci'][1]:+.4f}] "
            f"{e['blocks_favouring_first']}/{e['n_blocks']} -> {e['label']}")
    return 0


def phase_amend1(blocks_to_run=tuple(BLOCKS)):
    """PROTOCOL.md section 9: dev-split check of control+blend, then the blocks; per-block commits."""
    improve = json.loads((ROOT / "experiments" / "improve" / "results.json").read_text())["summary"][CONTROL_BLEND_REF]
    run_tasks(tasks_for([DEV], NEW_A1))
    dev = block_stats(DEV, ARMS_A1, COMPARISONS_A1)
    eq = {"tolerance": EQ_TOL, "rows": [], "pass": True}
    for s in SEEDS:
        got = dev["populations"]["primary"]["arms"]["control_blend"]["per_seed"][s]
        info = dev["arms"]["control_blend"][str(s)]
        row = {"configuration": CONTROL_BLEND_REF, "seed": s, "improve": improve["val_per_seed"][s], "this_run": got,
               "difference": got - improve["val_per_seed"][s], "within_tolerance": abs(got - improve["val_per_seed"][s]) <= EQ_TOL,
               "readout_stop_epoch": [info["readout_stop_epoch"], improve["hp"][str(s)]["base"]],
               "blend_weights": [info["blend_weights"], improve["hp"][str(s)]["extra"]]}
        eq["rows"].append(row)
        eq["pass"] &= row["within_tolerance"]
    dump(OUT / "dev_amendment1.json", {"phase": "amend1-dev", "finished_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                                       "control_blend_check": eq, "dev_split": dev})
    log(f"amendment-1 control+blend check: {'PASS' if eq['pass'] else 'FAIL'}; max |diff| {max(abs(r['difference']) for r in eq['rows']):.2e}")
    for r in eq["rows"]:
        log(f"  {r['configuration']} s{r['seed']}: improve {r['improve']:.10f} this {r['this_run']:.10f} diff {r['difference']:+.2e}")
    git_commit([OUT / "dev_amendment1.json", OUT / "fits" / DEV, OUT / "run.py"],
               f"robustness_dev amendment 1: control+blend dev check {'PASS' if eq['pass'] else 'FAIL'} + dev references")
    if not eq["pass"]:
        return 1

    def done(split):
        blk = block_stats(split, ARMS_A1, COMPARISONS_A1)
        dump(OUT / "blocks_amendment1" / f"{split}.json", blk)
        pc = blk["populations"]["primary"]["comparisons"]
        log(f"amendment-1 block {split}: " + ", ".join(f"{k} {v['delta']:+.4f} [{v['ci'][0]:+.4f}, {v['ci'][1]:+.4f}]" for k, v in pc.items()))
        git_commit([OUT / "blocks_amendment1" / f"{split}.json", OUT / "fits" / split], f"robustness_dev amendment 1: block {split} results")
    for split in blocks_to_run:
        if all(fit_paths(split, a, s)[0].exists() for a in NEW_A1 for s in SEEDS) and not (OUT / "blocks_amendment1" / f"{split}.json").exists():
            done(split)
    todo = [t for t in tasks_for(blocks_to_run, NEW_A1) if not all(p.exists() for p in fit_paths(*t[:3]))]
    denied = run_tasks(todo, done) if todo else 0
    blocks = {b: json.loads((OUT / "blocks_amendment1" / f"{b}.json").read_text()) for b in blocks_to_run}
    summary = {pn: combined(blocks, pn, COMPARISONS_A1) for pn in ("primary", "sensitivity_ge14")}
    res = {"phase": "amend1-blocks", "finished_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(), "guard_denied": denied,
           "protocol_sha256": sha(HERE / "PROTOCOL.md"), "code_sha256": sha(__file__), "summary": summary,
           "blocks": {b: {pn: {"arms": {a: {k: v for k, v in x.items() if k != "athlete_composite"} for a, x in p["arms"].items()},
                               "comparisons": {c: {k: v for k, v in x.items() if k != "athlete_delta"} for c, x in p["comparisons"].items()},
                               "windows": p["windows"], "athletes": len(p["athletes"])}
                          for pn, p in blocks[b]["populations"].items()} for b in blocks_to_run},
           "blend_weights": {b: {a: {s: blocks[b]["arms"][a][s]["blend_weights"] for s in blocks[b]["arms"][a]}
                                 for a in ("aux_0.3", "concat_blend", "control_blend")} for b in blocks_to_run}}
    dump(OUT / "results_amendment1.json", res)
    for name, e in summary["primary"].items():
        log(f"{name}: mean {e['mean_delta']:+.4f} combined [{e['combined_ci'][0]:+.4f}, {e['combined_ci'][1]:+.4f}] "
            f"{e['blocks_favouring_first']}/{e['n_blocks']} -> {e['label']}")
    return 0


def main():
    global OUT, SMOKE
    phase = sys.argv[1]
    if phase in ("smoke", "smoke_amend1"):
        OUT, SMOKE = Path(sys.argv[2]).resolve(), True
        OUT.mkdir(parents=True, exist_ok=True)
    _setup(str(OUT), SMOKE)
    import torch
    log("environment", {"python": sys.version.split()[0], "torch": torch.__version__, "numpy": np.__version__, "pandas": pd.__version__,
                        "threads": torch.get_num_threads(), "deterministic": torch.are_deterministic_algorithms_enabled(),
                        "out": str(OUT), "smoke": SMOKE})
    if phase == "smoke":
        phase_dev()
        rc = phase_blocks(("2020-Q4",))
    elif phase == "smoke_amend1":
        rc = phase_amend1(("2020-Q4",))
    elif phase == "amend1":
        rc = phase_amend1()
    elif phase == "dev":
        rc = phase_dev()
    elif phase == "blocks":
        rc = phase_blocks()
    else:
        raise SystemExit(f"unknown phase {phase}")
    log(f"guard denied (main process): {_GUARD['counters']['denied']}; exit {rc}")
    return rc


if __name__ == "__main__":
    sys.exit(main())
