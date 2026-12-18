"""Synth V0 end-to-end runner.

Examples
--------
# real data, forward-time split, all models, 3 seeds
python run_v0.py --sessions sessions.csv --wellness wellness.csv --athletes athletes.csv --out runs/v0

# smoke test on synthetic data, baselines only (no PyTorch needed)
python run_v0.py --synthetic --skip-neural --out runs/smoke

# athlete-disjoint secondary experiment
python run_v0.py ... --experiment athlete_disjoint
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import replace
from typing import Dict, List

import numpy as np
import pandas as pd

from synth_v0.baselines import athlete_train_means, history_baselines, ridge_baseline
from synth_v0.config import WELLNESS_VARS, DataConfig, ModelConfig, RunConfig, TrainConfig
from synth_v0.data import (
    assign_time_split,
    athlete_disjoint_folds,
    build_athlete_day_table,
    build_windows,
    cohort_report,
    fit_scaler,
    gather_windows,
    load_athletes,
    load_sessions,
    load_wellness,
    make_day_features,
)
from synth_v0.metrics import evaluate
from synth_v0.probes import fit_linear_probe

try:
    import torch  # noqa: F401
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

W = list(WELLNESS_VARS)


class Logger:
    def __init__(self, path):
        self.f = open(path, "a")

    def __call__(self, msg: str):
        print(msg, flush=True)
        self.f.write(msg + "\n")
        self.f.flush()


def run_experiment(name: str, day: pd.DataFrame, hist, tgt, meta: pd.DataFrame, split: np.ndarray,
                   fit_mask_day: np.ndarray, use_athlete_mean: bool, rc: RunConfig, args, out: str, log) -> pd.DataFrame:
    log(f"\n===== experiment: {name} =====")
    scaler = fit_scaler(day, fit_mask_day)
    feat = make_day_features(day, scaler, rc.data)
    y_mean = np.array([scaler.stats[v][0] for v in W])
    y_scale = np.array([scaler.stats[v][1] for v in W])
    cohort = meta[f"cohort_{rc.data.cohort}"].to_numpy()

    meta = meta.copy()
    meta["split"] = split
    log(cohort_report(meta).to_string(index=False))

    sets = {}
    for s in ("train", "val", "test"):
        sel = (split == s) & cohort
        if sel.sum() == 0:
            raise RuntimeError(f"No {s} windows in cohort '{rc.data.cohort}' for experiment {name}")
        sets[s] = gather_windows(feat, hist, tgt, meta, scaler, sel)
    log(f"cohort={rc.data.cohort}  n_train={len(sets['train'])} n_val={len(sets['val'])} n_test={len(sets['test'])}")
    with open(os.path.join(out, f"{name}_scaler.json"), "w") as f:
        f.write(scaler.to_json())

    ath_means, global_mean = athlete_train_means(day, fit_mask_day)
    preds: Dict[str, Dict[str, np.ndarray]] = {"val": {}, "test": {}}
    refs: Dict[str, Dict[str, np.ndarray]] = {}
    for s in ("val", "test"):
        p, cov = history_baselines(sets[s], ath_means, global_mean, use_athlete_mean)
        log(f"[{s}] baseline coverage: {json.dumps({k: round(v, 3) for k, v in cov.items()})}")
        for k, v in p.items():
            preds[s][(k, 0)] = v
        refs[s] = {"persistence": p["persistence"],
                   "athlete_mean": p.get("athlete_mean", p.get("population_mean"))}

    rp = ridge_baseline(sets["train"], sets["val"], rc.train.probe_alphas, y_scale)
    for s in ("val", "test"):
        preds[s][("ridge", 0)] = rp.predict(sets[s].flat_features())

    diagnostics = []
    if HAS_TORCH and not args.skip_neural:
        from synth_v0.training import Tensors, embed, train_jepa, train_supervised
        for seed in args.seeds:
            tc = replace(rc.train, seed=seed)
            for fusion in args.fusions:
                mc = replace(rc.model, fusion=fusion)
                model, hist_log = train_jepa(sets["train"], sets["val"], mc, tc, y_scale, log)
                pd.DataFrame(hist_log).to_csv(os.path.join(out, f"{name}_jepa_{fusion}_s{seed}_history.csv"), index=False)
                emb = {s: embed(model, Tensors(sets[s], tc.device)) for s in ("train", "val", "test")}
                for rep in ("pred", "h"):
                    probe = fit_linear_probe(emb["train"][rep], sets["train"].y_raw, emb["val"][rep],
                                             sets["val"].y_raw, tc.probe_alphas, y_scale)
                    for s in ("val", "test"):
                        preds[s][(f"jepa_{fusion}[{rep}]", seed)] = probe.predict(emb[s][rep])
                if "attn" in emb["test"]:
                    both = sets["test"].mt & sets["test"].mw
                    a = emb["test"]["attn"][both]
                    diagnostics.append({"model": f"jepa_{fusion}", "seed": seed,
                                        "mean_attn_training": float(a[:, 0].mean()),
                                        "mean_attn_wellness": float(a[:, 1].mean())})
                last = hist_log[-1] if hist_log else {}
                diagnostics.append({"model": f"jepa_{fusion}", "seed": seed,
                                    **{k: last.get(k) for k in ("target_std_ratio", "pred_std_ratio", "target_erank", "pred_erank")}})
            for kind in args.supervised:
                mc = replace(rc.model, fusion="cross_attention")
                model, hist_log = train_supervised(kind, sets["train"], sets["val"], mc, tc, log)
                pd.DataFrame(hist_log).to_csv(os.path.join(out, f"{name}_sup_{kind}_s{seed}_history.csv"), index=False)
                for s in ("val", "test"):
                    yz = embed(model, Tensors(sets[s], tc.device))["y"]
                    preds[s][(f"supervised_{kind}", seed)] = yz * y_scale + y_mean
    elif not args.skip_neural:
        log("PyTorch not installed -> neural models skipped (use --skip-neural to silence).")

    rows = []
    for s in ("val", "test"):
        for (model_name, seed), p in preds[s].items():
            m = evaluate(sets[s].y_raw, p, sets[s].athlete_id, y_scale,
                         refs[s]["persistence"], refs[s]["athlete_mean"])
            m.insert(0, "seed", seed)
            m.insert(0, "model", model_name)
            m.insert(0, "split", s)
            m.insert(0, "experiment", name)
            rows.append(m)
    res = pd.concat(rows, ignore_index=True)
    res.to_csv(os.path.join(out, f"{name}_metrics.csv"), index=False)
    if diagnostics:
        pd.DataFrame(diagnostics).to_csv(os.path.join(out, f"{name}_diagnostics.csv"), index=False)

    cols = ["MAE_std", "skill_vs_persistence", "rmse_skill_vs_persistence", "eqA_skill_vs_persistence", "within_r2", "within_corr"]
    board = (res[(res["var"] == "ALL")].groupby(["split", "model"])[cols]
             .agg(["mean", "std"]).round(4))
    log("\nLeaderboard (mean over 7 wellness variables; mean/std over seeds):")
    log(board.to_string())
    return res


def main(argv: List[str] = None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--sessions")
    ap.add_argument("--wellness")
    ap.add_argument("--athletes")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--out", default="runs/v0")
    ap.add_argument("--experiment", choices=["time_forward", "athlete_disjoint", "both"], default="time_forward")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--fusions", nargs="+", default=["cross_attention", "concat"])
    ap.add_argument("--supervised", nargs="+", default=["gru", "backbone"])
    ap.add_argument("--skip-neural", action="store_true")
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--rest-day-max-gap", type=int)
    ap.add_argument("--cohort", choices=["train_and_wellness", "any_wellness", "all"])
    ap.add_argument("--var-reg-weight", type=float)
    ap.add_argument("--ema-momentum", type=float)
    ap.add_argument("--ema-momentum-final", type=float)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args(argv)

    rc = RunConfig()
    if args.epochs is not None:
        rc.train.epochs = args.epochs
    if args.rest_day_max_gap is not None:
        rc.data.rest_day_max_gap = args.rest_day_max_gap
    if args.cohort:
        rc.data.cohort = args.cohort
    if args.var_reg_weight is not None:
        rc.train.var_reg_weight = args.var_reg_weight
    if args.ema_momentum is not None:
        rc.train.ema_momentum = args.ema_momentum
    if args.ema_momentum_final is not None:
        rc.train.ema_momentum_final = args.ema_momentum_final
    rc.train.device = args.device

    os.makedirs(args.out, exist_ok=True)
    log = Logger(os.path.join(args.out, "log.txt"))
    with open(os.path.join(args.out, "config.json"), "w") as f:
        json.dump({**rc.to_dict(), "args": vars(args), "has_torch": HAS_TORCH}, f, indent=2, default=str)

    if args.synthetic:
        from synth_v0.synthetic import make_synthetic
        sessions, wellness, athletes = make_synthetic()
        log("Using SYNTHETIC data (smoke test only; results are meaningless scientifically).")
    else:
        if not (args.sessions and args.wellness):
            ap.error("--sessions and --wellness are required unless --synthetic")
        sessions, wellness = load_sessions(args.sessions), load_wellness(args.wellness)
        athletes = load_athletes(args.athletes)

    day, dq = build_athlete_day_table(sessions, wellness, rc.data, athletes)
    log("Data quality: " + json.dumps(dq, indent=1))
    with open(os.path.join(args.out, "data_quality.json"), "w") as f:
        json.dump(dq, f, indent=2)
    hist, tgt, meta = build_windows(day, rc.data)

    results = []
    if args.experiment in ("time_forward", "both"):
        split = assign_time_split(meta["target_date"], rc.data)
        fit_mask = (day["date"] <= pd.Timestamp(rc.data.train_end)).to_numpy()
        results.append(run_experiment("time_forward", day, hist, tgt, meta, split, fit_mask, True, rc, args, args.out, log))

    if args.experiment in ("athlete_disjoint", "both"):
        ath = athletes if athletes is not None else pd.DataFrame(
            {"athlete_id": day["athlete_id"].unique(), "team": "unknown"})
        for i, fold in enumerate(athlete_disjoint_folds(ath, args.folds, seed=0)):
            split = np.full(len(meta), "out", dtype=object)
            for s in ("train", "val", "test"):
                split[meta["athlete_id"].isin(fold[s]).to_numpy()] = s
            fit_mask = day["athlete_id"].isin(fold["train"]).to_numpy()
            # Unseen athletes have no train mean -> population mean is the identity-free reference.
            results.append(run_experiment(f"athlete_disjoint_f{i}", day, hist, tgt, meta, split,
                                          fit_mask, False, rc, args, args.out, log))

    pd.concat(results, ignore_index=True).to_csv(os.path.join(args.out, "all_metrics.csv"), index=False)
    log(f"\nWrote results to {args.out}")


if __name__ == "__main__":
    sys.exit(main())
