"""Run ONLY H7 supervised tabular MLPs on verified train/validation packs.

Fixed seeds 0/1/2, both modalities and strict wellness-only. No test loader,
neural architecture search, recurrent model, attention, or JEPA entry point.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from synth_v0.calendar_metrics import athlete_errors, level_metrics, paired_athlete_intervals
from synth_v0.mlp_data import check_artifact_hashes, load_development_windows
from synth_v0.soccermon import WELLNESS
from synth_v0.supervised_mlp import MLPTrainingConfig, prepare_inputs, train_mlp

SEEDS = (0, 1, 2)
VARIANTS = ("both", "wellness_only")


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def paired_seed_mean_comparison(y, model_predictions, reference_predictions, ids, scale, model_name, reference_name, cohort):
    """Average errors over seeds, then bootstrap athletes; never an ensemble.

    Seed spread is reported separately. Trajectories and paired variants share
    each draw; windows or seeds are not treated as independent subjects.
    """
    model = np.mean([athlete_errors(y, p, ids)[1] for p in model_predictions], axis=0) / scale
    reference = np.mean([athlete_errors(y, p, ids)[1] for p in reference_predictions], axis=0) / scale
    model, reference = model.mean(1), reference.mean(1)
    draws = np.random.default_rng(1729).integers(0, len(model), size=(1000, len(model)))
    m, r = model[draws].mean(1), reference[draws].mean(1)
    skill = np.divide(r-m, r, out=np.full_like(r, np.nan), where=r > 0)
    finite = np.isfinite(skill)
    point_model, point_reference = model.mean(), reference.mean()
    return {"model": model_name, "reference": reference_name, "cohort": cohort, "athletes": len(model),
            "model_seed_mean_MAE_std": point_model, "reference_seed_mean_MAE_std": point_reference,
            "difference_model_minus_reference": point_model-point_reference,
            "difference_ci_low": np.quantile(m-r, .025), "difference_ci_high": np.quantile(m-r, .975),
            "skill": 1.-point_model/point_reference if point_reference > 0 else np.nan,
            "skill_ci_low": np.quantile(skill[finite], .025) if finite.any() else np.nan,
            "skill_ci_high": np.quantile(skill[finite], .975) if finite.any() else np.nan,
            "replicates": 1000, "finite_skill_replicates": int(finite.sum()), "seed": 1729,
            "interpretation": "average of individual-seed errors, paired whole-athlete percentile interval; not ensemble"}


def run(baselines, pipeline, out):
    baselines, pipeline, out = (Path(p).resolve() for p in [baselines, pipeline, out])
    for source in [baselines, pipeline]:
        if source == out or source in out.parents or out in source.parents:
            raise ValueError("MLP results must be separate from verified input artifacts")
    baseline_verification = check_artifact_hashes(baselines)
    pipeline_verification = check_artifact_hashes(pipeline)
    train, scaler, train_manifest = load_development_windows(baselines, pipeline, "train")
    val, same_scaler, val_manifest = load_development_windows(baselines, pipeline, "validation")
    if scaler.to_dict() != same_scaler.to_dict():
        raise ValueError("Train/validation normalization mismatch")
    if set(train.window_id) & set(val.window_id):
        raise ValueError("Train/validation forecast keys overlap")
    # Persisted previous reference forecasts: exact existing validation keys.
    baseline_table = pd.read_csv(baselines / "validation_predictions.csv")
    references = {}
    for name in ["persistence", "rolling_mean_7d", "ridge_both", "ridge_wellness_only"]:
        table = baseline_table.loc[baseline_table.model.eq(name)].copy()
        if table.window_id.duplicated().any() or set(table.window_id) != set(val.window_id):
            raise ValueError(f"Baseline validation forecast keys differ: {name}")
        table = table.set_index("window_id").loc[val.window_id]
        if not np.allclose(table[[f"truth_{v}" for v in WELLNESS]].to_numpy(), val.y_raw, rtol=0, atol=1e-12):
            raise ValueError("Baseline and MLP targets differ")
        reference = table[[f"prediction_{v}" for v in WELLNESS]].to_numpy(float)
        if not np.isfinite(reference).all():
            raise ValueError("Nonfinite baseline reference")
        references[name] = reference
    config = MLPTrainingConfig()  # No tuning flags or alternate architecture.
    data_fingerprint = hashlib.sha256(json.dumps({"baseline_inputs": baseline_verification["artifact_sha256"],
        "pipeline_inputs": pipeline_verification["artifact_sha256"]}, sort_keys=True).encode()).hexdigest()
    out.mkdir(parents=True, exist_ok=True)
    code_files = [Path(__file__), *[Path(__file__).parent / f"synth_v0/{name}.py" for name in
        ["supervised_mlp", "mlp_data", "calendar_features", "calendar_baselines", "calendar_metrics", "calendar_pipeline", "soccermon"]],
        Path(__file__).parent / "tests/test_supervised_mlp.py", Path(__file__).parent / "requirements-mlp.txt"]
    protocol = {"version": "supervised-mlp-h7-v1", "architecture": ["Linear(182,16)", "GELU", "LayerNorm(16)", "Dropout(0.1)", "Linear(16,7)"],
                "day_order": "training6, wellness14, metadata6; oldest to newest", "seeds": list(SEEDS),
                "variants": list(VARIANTS), "config": asdict(config), "optimizer": "AdamW",
                "loss": "per-row seven-variable standardized MSE, multiplied by N/(A*n_athlete), batch arithmetic mean",
                "weighting": "inverse-athlete weights have mean 1; shuffle without replacement each epoch; no batch weight renormalization",
                "early_stopping": "evaluate every epoch; strictly lower equal-athlete standardized seven-variable mean MAE; patience 15; max 100; restore best checkpoint",
                "normalization": "reuse verified baseline normalization.json without refitting",
                "strict_wellness_only": "training6 and metadata slots 0/2/4 zero; no availability arrays or IDs fed to model",
                "paired_seeds": "same initialization, CPU shuffle generator seed and dropout RNG seed for the two variants",
                "parameter_count": 3079, "train_windows": len(train.window_id), "validation_windows": len(val.window_id),
                "train_athletes": len(np.unique(train.athlete_id)), "validation_athletes": len(np.unique(val.athlete_id)),
                "test_keys_loaded_into_model_data": False, "test_evaluation_performed": False,
                "prediction_clipping": False, "seed_std_ddof": 1, "device": "cpu", "torch_threads": 1,
                "deterministic_algorithms": True, "data_fingerprint": data_fingerprint,
                "runtime": {"python": platform.python_version(), "torch": str(torch.__version__), "numpy": np.__version__, "pandas": pd.__version__},
                "code_sha256": {str(p.relative_to(Path(__file__).parent)): hashlib.sha256(p.read_bytes()).hexdigest() for p in code_files},
                "uncertainty": "1000 paired athlete draws, seed 1729; conditional exploratory validation intervals, not selection-adjusted"}
    write_json(out / "mlp_protocol.json", protocol)
    write_json(out / "normalization.json", scaler.to_dict())
    train_manifest.to_csv(out / "train_window_manifest.csv", index=False, lineterminator="\n")
    val_manifest.to_csv(out / "validation_window_manifest.csv", index=False, lineterminator="\n")
    predictions, records, metrics, intervals, keyed_predictions = {}, [], [], [], []
    cohorts = {"inclusive": np.ones(len(val.y_raw), bool), "training_present": val.training_present_cohort,
               "no_training_history": ~val.training_present_cohort}
    for variant in VARIANTS:
        tx, vx = prepare_inputs(train, variant), prepare_inputs(val, variant)
        for seed in SEEDS:
            directory = out / variant / f"seed_{seed}"
            model, standardized, history, result = train_mlp(tx, train.y_standardized, train.athlete_id,
                vx, val.y_standardized, val.athlete_id, directory / "best_checkpoint.pt", seed,
                variant, data_fingerprint, config, progress=lambda message: print(message, flush=True))
            if result["parameters"] != protocol["parameter_count"]:
                raise ValueError("Model parameter count differs from frozen architecture")
            raw = standardized.astype(np.float64) * scaler.wellness_scale + scaler.wellness_mean
            predictions[(variant, seed)] = raw
            pd.DataFrame(history).to_csv(directory / "training_history.csv", index=False, lineterminator="\n")
            np.save(directory / "validation_standardized_predictions.npy", standardized, allow_pickle=False)
            frame = pd.DataFrame({"window_id": val.window_id, "athlete_id": val.athlete_id, "team": val.team,
                                  "target_date": val.target_date.astype(str), "variant": variant, "seed": seed,
                                  "training_present_cohort": val.training_present_cohort})
            for k, v in enumerate(WELLNESS):
                frame[f"truth_{v}"] = val.y_raw[:, k]
                frame[f"prediction_{v}"] = raw[:, k]
            frame.to_csv(directory / "validation_predictions.csv", index=False, lineterminator="\n")
            keyed_predictions.append(frame)
            for cohort, take in cohorts.items():
                if not take.any():
                    continue
                score = level_metrics(val.y_raw[take], raw[take], val.athlete_id[take], scaler.wellness_scale, references["persistence"][take])
                score.insert(0, "variant", variant); score.insert(1, "seed", seed); score.insert(2, "cohort", cohort)
                metrics.append(score)
                if cohort == "inclusive":
                    raw_endpoint = score.loc[score.variable.eq("ALL"), "equal_athlete_MAE_std"].item()
                    if not np.isclose(raw_endpoint, result["validation_primary_MAE"], rtol=0, atol=1e-12):
                        raise ValueError("Raw-unit and standardized validation endpoints disagree")
                for reference_name in references:
                    ci = paired_athlete_intervals(val.y_raw[take], raw[take], references[reference_name][take], val.athlete_id[take], scaler.wellness_scale)
                    ci = ci.rename(columns={"seed": "bootstrap_seed"})
                    ci.insert(0, "variant", variant); ci.insert(1, "seed", seed); ci.insert(2, "cohort", cohort); ci["reference"] = reference_name
                    intervals.append(ci)
            records.append(result)
            pd.DataFrame(records).to_csv(out / "seed_scores.csv", index=False, lineterminator="\n")
            print(f"completed {variant} seed={seed}: {result['validation_primary_MAE']:.6f}, best epoch={result['best_epoch']}", flush=True)
    metrics_table = pd.concat(metrics, ignore_index=True)
    metrics_table.to_csv(out / "validation_metrics.csv", index=False, lineterminator="\n")
    pd.concat(intervals, ignore_index=True).to_csv(out / "paired_athlete_intervals_per_seed.csv", index=False, lineterminator="\n")
    pd.concat(keyed_predictions, ignore_index=True).to_csv(out / "validation_predictions.csv", index=False, lineterminator="\n")
    raw_columns = ["equal_athlete_MAE_raw", "equal_athlete_RMSE_raw", "sample_MAE_raw", "sample_RMSE_raw"]
    raw_summary = metrics_table.loc[metrics_table.variable.ne("ALL")].groupby(["variant", "cohort", "variable"], sort=False)[raw_columns].agg(["mean", "std"])
    raw_summary.columns = [f"{a}_seed_{b}" for a, b in raw_summary.columns]
    raw_summary.reset_index().to_csv(out / "raw_unit_metrics_seed_summary.csv", index=False, lineterminator="\n")
    endpoint = metrics_table.loc[metrics_table.variable.eq("ALL")].groupby(["variant", "cohort"], sort=False).equal_athlete_MAE_std.agg(["mean", "std", "count"]).reset_index()
    endpoint.to_csv(out / "aggregate_seed_summary.csv", index=False, lineterminator="\n")
    comparisons, paired_seed_rows = [], []
    for cohort, take in cohorts.items():
        if not take.any():
            continue
        for variant in VARIANTS:
            forecasts = [predictions[(variant, s)][take] for s in SEEDS]
            for reference_name, reference in references.items():
                comparisons.append(paired_seed_mean_comparison(val.y_raw[take], forecasts, [reference[take]], val.athlete_id[take],
                    scaler.wellness_scale, variant, reference_name, cohort))
        comparisons.append(paired_seed_mean_comparison(val.y_raw[take], [predictions[("both", s)][take] for s in SEEDS],
            [predictions[("wellness_only", s)][take] for s in SEEDS], val.athlete_id[take], scaler.wellness_scale, "both", "wellness_only", cohort))
        for seed in SEEDS:
            m = level_metrics(val.y_raw[take], predictions[("both", seed)][take], val.athlete_id[take], scaler.wellness_scale, predictions[("wellness_only", seed)][take])
            row = m.loc[m.variable.eq("ALL")].iloc[0]
            paired_seed_rows.append({"seed": seed, "cohort": cohort, "training_incremental_MAE_skill": row.equal_athlete_MAE_skill})
    pd.DataFrame(comparisons).to_csv(out / "paired_seed_mean_comparisons.csv", index=False, lineterminator="\n")
    pd.DataFrame(paired_seed_rows).to_csv(out / "training_incremental_value_per_seed.csv", index=False, lineterminator="\n")
    check_artifact_hashes(baselines); check_artifact_hashes(pipeline)
    outputs = {str(p.relative_to(out)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(out.rglob("*")) if p.is_file() and p.name != "verification.json"}
    write_json(out / "verification.json", {"version": "supervised-mlp-h7-v1", "best_checkpoint_reload_exact_all_six": True,
        "validation_keys_match_existing_manifest": True, "forbidden_test_loader": True, "test_evaluation_performed": False,
        "input_hashes_checked_before_and_after": True, "data_fingerprint": data_fingerprint,
        "baseline_artifact_sha256": baseline_verification["artifact_sha256"], "pipeline_artifact_sha256": pipeline_verification["artifact_sha256"],
        "artifact_sha256": outputs})
    return pd.DataFrame(records), endpoint, pd.DataFrame(comparisons)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baselines", required=True, type=Path)
    parser.add_argument("--pipeline", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    records, endpoint, comparisons = run(args.baselines, args.pipeline, args.out)
    print(records.to_string(index=False))
    print(endpoint.to_string(index=False))
    print("Completed only the supervised tabular MLP experiment; no final test evaluated.")
