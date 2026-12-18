"""Independently verify saved MLP checkpoints, keys and pandas MAE scores."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
from synth_v0.mlp_data import load_development_windows
from synth_v0.soccermon import WELLNESS
from synth_v0.supervised_mlp import prepare_inputs, predict_standardized, reload_checkpoint


def verify(baselines, pipeline, output):
    output = Path(output)
    proof = json.loads((output/"verification.json").read_text())
    protocol = json.loads((output/"mlp_protocol.json").read_text())
    for name, digest in proof["artifact_sha256"].items():
        if hashlib.sha256((output/name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Output hash mismatch: {name}")
    for name, digest in protocol["code_sha256"].items():
        if hashlib.sha256((CODE/name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Run code changed: {name}")
    train, scaler, train_manifest = load_development_windows(baselines, pipeline, "train")
    validation, _, val_manifest = load_development_windows(baselines, pipeline, "validation")
    if protocol["test_evaluation_performed"] or protocol["test_keys_loaded_into_model_data"]:
        raise ValueError("MLP protocol must exclude test evaluation")
    for label, manifest in [("train", train_manifest), ("validation", val_manifest)]:
        saved = pd.read_csv(output/f"{label}_window_manifest.csv")
        if not saved.equals(manifest):
            raise ValueError("Saved MLP manifest differs from verified input manifest")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    records = pd.read_csv(output/"seed_scores.csv")
    metrics = pd.read_csv(output/"validation_metrics.csv")
    summary = pd.read_csv(output/"aggregate_seed_summary.csv")
    results, maximum_score_difference = [], 0.
    for variant in ["both", "wellness_only"]:
        x = prepare_inputs(validation, variant)
        seed_scores = []
        for seed in [0, 1, 2]:
            directory = output/variant/f"seed_{seed}"
            model, checkpoint = reload_checkpoint(directory/"best_checkpoint.pt", variant, protocol["data_fingerprint"])
            if checkpoint["seed"] != seed or sum(p.numel() for p in model.parameters()) != 3079:
                raise ValueError("Checkpoint architecture or seed mismatch")
            prediction = predict_standardized(model, x, checkpoint["config"]["batch_size"])
            saved = np.load(directory/"validation_standardized_predictions.npy", allow_pickle=False)
            if not np.array_equal(saved, prediction):
                raise ValueError("Reloaded checkpoint does not reproduce saved predictions exactly")
            raw = prediction.astype(float)*scaler.wellness_scale+scaler.wellness_mean
            frame = pd.read_csv(directory/"validation_predictions.csv")
            if list(frame.window_id) != list(validation.window_id) or not frame.seed.eq(seed).all() or not frame.variant.eq(variant).all():
                raise ValueError("Saved prediction keys, seeds or variants differ")
            if not np.allclose(frame[[f"prediction_{v}" for v in WELLNESS]], raw, rtol=0, atol=1e-12):
                raise ValueError("CSV predictions differ from the restored checkpoint")
            if not np.allclose(frame[[f"truth_{v}" for v in WELLNESS]], validation.y_raw, rtol=0, atol=1e-12):
                raise ValueError("CSV truth differs from validation target")
            hist = pd.read_csv(directory/"training_history.csv")
            record = records.loc[records.variant.eq(variant) & records.seed.eq(seed)].iloc[0]
            best = hist.loc[hist.validation_primary_MAE.idxmin()]
            if int(best.epoch) != checkpoint["epoch"] or int(record.best_epoch) != checkpoint["epoch"]:
                raise ValueError("Checkpoint is not the minimum validation MAE epoch")
            if int(hist.epoch.max()) != record.epochs_run or record.epochs_run-record.best_epoch != protocol["config"]["patience"]:
                raise ValueError("Recorded patience/early stopping differs from the fixed protocol")
            for cohort in ["inclusive", "training_present", "no_training_history"]:
                take = np.ones(len(raw), bool) if cohort == "inclusive" else validation.training_present_cohort
                if cohort == "no_training_history":
                    take = ~take
                error = np.abs(raw[take]-validation.y_raw[take])
                eq = pd.DataFrame(error).groupby(validation.athlete_id[take]).mean().mean().to_numpy()
                score = (eq/scaler.wellness_scale).mean()
                table = metrics.loc[metrics.variant.eq(variant) & metrics.seed.eq(seed) & metrics.cohort.eq(cohort)]
                reported = table.loc[table.variable.eq("ALL"), "equal_athlete_MAE_std"].item()
                difference = abs(score-reported)
                if difference > 1e-12:
                    raise ValueError("Independent pandas MAE differs from saved metric")
                maximum_score_difference = max(maximum_score_difference, difference)
                if cohort == "inclusive":
                    seed_scores.append(score)
                    if not np.isclose(score, checkpoint["validation_primary_score"], rtol=0, atol=1e-12):
                        raise ValueError("Checkpoint endpoint differs from recomputed validation MAE")
            results.append({"variant": variant, "seed": seed, "best_epoch": checkpoint["epoch"],
                            "parameter_count": 3079, "checkpoint_prediction_reload": "exact"})
        selected = summary.loc[summary.variant.eq(variant) & summary.cohort.eq("inclusive")].iloc[0]
        if not np.isclose(selected["mean"], np.mean(seed_scores), rtol=0, atol=1e-12) or not np.isclose(selected["std"], np.std(seed_scores, ddof=1), rtol=0, atol=1e-12):
            raise ValueError("Seed mean or sample standard deviation mismatch")
    result = {"checks": results, "validation_windows": len(validation.window_id), "training_windows": len(train.window_id),
              "independent_pandas_scores": "passed", "maximum_score_difference": maximum_score_difference,
              "test_evaluation_performed": False, "code_and_output_hashes": "passed",
              "verifier_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    artifact = output/"artifact_validation.json"
    artifact.write_text(json.dumps(result, indent=2) + "\n")
    proof["artifact_sha256"][artifact.name] = hashlib.sha256(artifact.read_bytes()).hexdigest()
    (output/"verification.json").write_text(json.dumps(proof, indent=2) + "\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baselines", required=True, type=Path)
    parser.add_argument("--pipeline", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(args.baselines, args.pipeline, args.out), indent=2))
