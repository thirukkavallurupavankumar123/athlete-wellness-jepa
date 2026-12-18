"""Train-only transforms and validation-only non-neural H7 baselines.

No test predictions, scores or tensor packs are produced by this entry point.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from synth_v0.calendar_pipeline import CalendarConfig, intersect_athlete_fold, validate_window_manifest
from synth_v0.calendar_features import DayStandardizer, gather_windows
from synth_v0.calendar_baselines import ALPHAS, MeanReference, fit_ridge, history_predictions
from synth_v0.calendar_metrics import (
    change_metrics, coverage_table, level_metrics, paired_athlete_intervals,
    paired_calendar_block_interval, paired_change_correlation_intervals,
)
from synth_v0.soccermon import WELLNESS


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def load_verified_pipeline(root):
    root = Path(root).resolve()
    verification = json.loads((root / "verification.json").read_text(encoding="utf-8"))
    if verification.get("serialized_manifest_checks") != "passed":
        raise ValueError("Pipeline must have passed serialized manifest validation")
    for name, digest in verification["artifact_sha256"].items():
        if Path(name).name != name:
            raise ValueError("Pipeline artifact names must be direct filenames")
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Pipeline artifact changed after verification: {name}")
    contract = json.loads((root / "pipeline_contract.json").read_text(encoding="utf-8"))
    if contract["version"] != "calendar-h7-v1":
        raise ValueError("Unsupported raw pipeline contract")
    cfg = CalendarConfig(**{k: v for k, v in contract["config"].items() if k != "effective_purge_days"})
    if cfg.history_days != 7:
        raise ValueError("This baseline stage is frozen at H7")
    day = pd.read_csv(root / "athlete_days.csv", parse_dates=["date"])
    date_columns = ["target_date", "history_start", "history_end"] + [f"history_{i:02d}_date" for i in range(1, 8)]
    windows = pd.read_csv(root / "window_manifest.csv", parse_dates=date_columns)
    validate_window_manifest(day, windows, cfg)
    folds = json.loads((root / "athlete_folds.json").read_text(encoding="utf-8"))
    for fold in folds:
        expected = intersect_athlete_fold(windows, fold)
        if not np.array_equal(windows[f"athlete_fold_{fold['fold']:02d}_split"], expected):
            raise ValueError("Athlete fold labels differ from the frozen ID/date intersection")
    return day, windows, cfg, folds, verification


def tagged(frame, model, cohort, **labels):
    result = frame.copy()
    result.insert(0, "model", model)
    result.insert(1, "cohort", cohort)
    for key, value in labels.items():
        result[key] = value
    return result


def run(pipeline, out, fold_number=None):
    pipeline, out = Path(pipeline).resolve(), Path(out).resolve()
    if out == pipeline or pipeline in out.parents or out in pipeline.parents:
        raise ValueError("Baseline output must be separate from immutable raw pipeline artifacts")
    if (out / "baseline_protocol.json").exists():
        previous = json.loads((out / "baseline_protocol.json").read_text(encoding="utf-8"))
        if previous["fold"] != fold_number:
            raise ValueError("Use a separate output directory for each temporal/athlete-fold protocol")
    day, manifest, cfg, folds, input_verification = load_verified_pipeline(pipeline)
    if fold_number is not None and (isinstance(fold_number, bool) or not isinstance(fold_number, int) or fold_number not in range(5)):
        raise ValueError("fold must be an integer from zero to four")
    fold = None if fold_number is None else folds[fold_number]
    gather_manifest = manifest
    if fold is not None:
        manifest = manifest.copy()
        manifest["split"] = intersect_athlete_fold(manifest, fold)
        # Manifest validation checks temporal labels, so keep them for gather.
    train_selection = manifest.cohort_inclusive & manifest.split.eq("train")
    val_selection = manifest.cohort_inclusive & manifest.split.eq("val")
    if not train_selection.any() or not val_selection.any():
        raise ValueError("Protocol has no inclusive training or validation windows")
    scaler = DayStandardizer.fit(day, cfg, fold)
    means = MeanReference.fit(day, cfg, fold)
    train = gather_windows(day, gather_manifest.loc[train_selection], scaler, cfg)
    val = gather_windows(day, gather_manifest.loc[val_selection], scaler, cfg)
    predictions, gaps = history_predictions(val, means)
    ridge_models, selection_rows = {}, []
    for variant in ["both", "wellness_only", "metadata_only"]:
        name = f"ridge_{variant}"
        model = fit_ridge(train.flat_features(variant), train.y_raw, train.athlete_id,
                          val.flat_features(variant), val.y_raw, val.athlete_id, scaler.wellness_scale)
        predictions[name] = model.predict(val.flat_features(variant))
        ridge_models[name] = model
        for k, variable in enumerate(WELLNESS):
            for j, alpha in enumerate(ALPHAS):
                selection_rows.append({"model": name, "variable": variable, "alpha": alpha,
                                       "validation_equal_athlete_MAE_std": model.validation_scores[j, k],
                                       "selected": alpha == model.alphas[k]})
    if not all(np.isfinite(p).all() and p.shape == val.y_raw.shape for p in predictions.values()):
        raise ValueError("Baseline predictions must be finite on identical target keys")
    cohorts = {"inclusive": np.ones(len(val.y_raw), dtype=bool),
               "training_present": val.training_present_cohort,
               "no_training_history": ~val.training_present_cohort}
    level, changes, coverage, intervals, blocks, strata, gap_rows, change_intervals = [], [], [], [], [], [], [], []
    # Validation only: all bootstrap intervals are exploratory after selection.
    for cohort, take in cohorts.items():
        if not take.any():
            continue
        y, ids, scale = val.y_raw[take], val.athlete_id[take], scaler.wellness_scale
        # A lightweight view for coverage, never another fit.
        subset = replace(val, history_raw=val.history_raw[take], athlete_id=ids)
        coverage.append(tagged(coverage_table(subset, gaps[take], means), "shared", cohort))
        for name, prediction in predictions.items():
            p, reference = prediction[take], predictions["persistence"][take]
            level.append(tagged(level_metrics(y, p, ids, scale, reference), name, cohort))
            changes.append(tagged(change_metrics(y, p, val.history_raw[take], ids), name, cohort))
            intervals.append(tagged(paired_athlete_intervals(y, p, reference, ids, scale), name, cohort, reference="persistence"))
            blocks.append({"model": name, "cohort": cohort, "reference": "persistence",
                           **paired_calendar_block_interval(y, p, reference, ids, val.target_date[take], scale)})
            if cohort == "inclusive":
                for reference_name in ["persistence", "athlete_mean"]:
                    change_intervals.append(tagged(paired_change_correlation_intervals(y, p,
                        predictions[reference_name][take], val.history_raw[take], ids), name, cohort, reference=reference_name))
        for reference_name in ["ridge_wellness_only", "rolling_mean_7d"]:
            intervals.append(tagged(paired_athlete_intervals(y, predictions["ridge_both"][take],
                predictions[reference_name][take], ids, scale), "ridge_both", cohort, reference=reference_name))
            blocks.append({"model": "ridge_both", "cohort": cohort, "reference": reference_name,
                           **paired_calendar_block_interval(y, predictions["ridge_both"][take],
                              predictions[reference_name][take], ids, val.target_date[take], scale)})
    change_intervals.append(tagged(paired_change_correlation_intervals(val.y_raw, predictions["ridge_both"],
        predictions["ridge_wellness_only"], val.history_raw, val.athlete_id), "ridge_both", "inclusive", reference="ridge_wellness_only"))
    groupings = {**{f"team:{t}": val.team == t for t in np.unique(val.team)},
                 "known_train_athlete": np.isin(val.athlete_id, list(means.fit_ids)),
                 "unseen_train_athlete": ~np.isin(val.athlete_id, list(means.fit_ids)),
                 "strict_yesterday_all_variables": np.isfinite(val.history_raw[:, -1]).all(1)}
    months = val.target_date.astype("datetime64[M]").astype(str)
    groupings.update({f"target_month:{m}": months == m for m in np.unique(months)})
    for stratum, take in groupings.items():
        if not take.any():
            continue
        for name, prediction in predictions.items():
            strata.append(tagged(level_metrics(val.y_raw[take], prediction[take], val.athlete_id[take],
                scaler.wellness_scale, predictions["persistence"][take]), name, "inclusive", stratum=stratum))
    for name, prediction in predictions.items():
        for i, variable in enumerate(WELLNESS):
            for label, take in [("1", gaps[:, i] == 1), ("2-3", (gaps[:, i] >= 2) & (gaps[:, i] <= 3)),
                                ("4-7", gaps[:, i] >= 4), ("no_in_window_reference", np.isnan(gaps[:, i]))]:
                if not take.any():
                    continue
                metrics = level_metrics(val.y_raw[take], prediction[take], val.athlete_id[take],
                                        scaler.wellness_scale, predictions["persistence"][take])
                gap_rows.append({"model": name, "cohort": "inclusive", "reference_gap_days": label,
                                 **metrics.loc[metrics.variable.eq(variable)].iloc[0].to_dict()})
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "normalization.json", scaler.to_dict())
    means.athlete_means.to_csv(out / "athlete_training_means.csv", index=True, lineterminator="\n")
    train.save(out / "train_tensors.npz")
    val.save(out / "validation_tensors.npz")
    gather_manifest.loc[train_selection].to_csv(out / "train_window_manifest.csv", index=False, date_format="%Y-%m-%d", lineterminator="\n")
    gather_manifest.loc[val_selection].to_csv(out / "validation_window_manifest.csv", index=False, date_format="%Y-%m-%d", lineterminator="\n")
    for name, model in ridge_models.items():
        model.save(out / f"{name}.npz")
    tables = {"validation_metrics.csv": pd.concat(level, ignore_index=True),
              "validation_change_metrics.csv": pd.concat(changes, ignore_index=True),
              "paired_change_correlation_intervals.csv": pd.concat(change_intervals, ignore_index=True),
              "coverage.csv": pd.concat(coverage, ignore_index=True),
              "paired_athlete_intervals.csv": pd.concat(intervals, ignore_index=True),
              "paired_calendar_block_intervals.csv": pd.DataFrame(blocks),
              "stratified_validation_metrics.csv": pd.concat(strata, ignore_index=True),
              "gap_validation_metrics.csv": pd.DataFrame(gap_rows),
              "ridge_validation_selection.csv": pd.DataFrame(selection_rows)}
    for name, frame in tables.items():
        frame.to_csv(out / name, index=False, lineterminator="\n")
    pred_rows = []
    for name, prediction in predictions.items():
        frame = pd.DataFrame({"window_id": val.window_id, "athlete_id": val.athlete_id, "team": val.team,
                              "target_date": val.target_date.astype(str), "model": name,
                              "training_present_cohort": val.training_present_cohort})
        for i, variable in enumerate(WELLNESS):
            frame[f"truth_{variable}"] = val.y_raw[:, i]
            frame[f"prediction_{variable}"] = prediction[:, i]
        pred_rows.append(frame)
    pd.concat(pred_rows, ignore_index=True).to_csv(out / "validation_predictions.csv", index=False, lineterminator="\n")
    protocol = {"version": "calendar-h7-baselines-v1", "fold": fold_number,
                "primary_endpoint": "mean over seven variables of equal-athlete MAE divided by unique-day training SD",
                "rmse_convention": "average per-athlete RMSE; aggregate is mean of per-variable train-SD-standardized values",
                "ridge_alphas": list(ALPHAS), "ridge_selection": "per-variable validation equal-athlete MAE",
                "ridge_objective": "weighted SUM squared error + alpha * squared coefficients; intercept unpenalized",
                "ridge_weights": "N/(number_of_training_athletes * athlete_window_count); sum=N",
                "ridge_input_variants": {"both": "182 inputs", "wellness_only": "training values/masks and training observed/seen/gap metadata zero",
                                         "metadata_only": "six reporting metadata fields; all physiological values and masks zero"},
                "training_cohort": "inclusive; subgroup reporting reuses these same fitted models",
                "prediction_clipping": False, "athlete_id_inputs": "only the explicit athlete-mean reference; never ridge features",
                "history_references": "last observed per variable inside H7, then train athlete mean, then train population mean",
                "test_evaluation_performed": False, "test_predictions_or_tensors_written": False,
                "test_targets_used_for_selection": False, "neural_training_performed": False,
                "change_correlation_caveat": "shared yesterday subtraction can induce correlation; compare both zero-change persistence and fixed train-athlete means",
                "bootstrap": {"replicates": 1000, "seed": 1729, "interval": "paired percentile 95%",
                              "primary_cluster": "whole athlete trajectory", "sensitivity_cluster": "shared calendar week",
                              "interpretation": "exploratory validation uncertainty; not adjusted for model/alpha selection"},
                "train_windows": len(train.y_raw), "validation_windows": len(val.y_raw),
                "train_athletes": len(np.unique(train.athlete_id)), "validation_athletes": len(np.unique(val.athlete_id)),
                "raw_pipeline_sha256": hashlib.sha256((pipeline / "verification.json").read_bytes()).hexdigest(),
                "runtime": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__}}
    write_json(out / "baseline_protocol.json", protocol)
    # Check persisted numerical packs and fitted models, not just in-memory data.
    for label, tensor in [("train", train), ("validation", val)]:
        with np.load(out / f"{label}_tensors.npz", allow_pickle=False) as saved:
            for name, value in vars(tensor).items():
                equal = np.array_equal(saved[name], value, equal_nan=True) if np.issubdtype(value.dtype, np.number) else np.array_equal(saved[name], value)
                if not equal:
                    raise ValueError(f"Tensor serialization changed {name}")
            if saved["training"].shape != (len(tensor.y_raw), 7, 6) or saved["wellness"].shape != (len(tensor.y_raw), 7, 14):
                raise ValueError("Serialized tensor shape violates the frozen contract")
    # Fail on any mid-run mutation of the reviewed source artifacts.
    for name, digest in input_verification["artifact_sha256"].items():
        if hashlib.sha256((pipeline / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Raw pipeline changed during baseline development: {name}")
    restored = DayStandardizer.from_dict(json.loads((out / "normalization.json").read_text(encoding="utf-8")))
    if not np.array_equal(restored.mean, scaler.mean) or not np.array_equal(restored.scale, scaler.scale):
        raise ValueError("Normalizer serialization changed fitted statistics")
    for name, model in ridge_models.items():
        with np.load(out / f"{name}.npz", allow_pickle=False) as saved:
            prediction = val.flat_features(name.removeprefix("ridge_")) @ saved["coefficients"] + saved["intercept"]
            if not np.allclose(prediction, predictions[name], rtol=0, atol=1e-12):
                raise ValueError("Saved ridge model does not reproduce predictions")
    code_files = [Path(__file__), *[Path(__file__).parent / f"synth_v0/{name}.py" for name in
                  ["calendar_pipeline", "soccermon", "calendar_features", "calendar_baselines", "calendar_metrics"]],
                  Path(__file__).parent / "tests/test_calendar_baselines.py"]
    write_json(out / "verification.json", {"raw_input_hashes_checked": True, "test_evaluation_performed": False,
               "serialized_tensors_and_models": "passed", "normalizer_roundtrip": "passed",
               "raw_artifact_sha256": input_verification["artifact_sha256"],
               "code_sha256": {str(p.relative_to(Path(__file__).parent)): hashlib.sha256(p.read_bytes()).hexdigest() for p in code_files},
               "artifact_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(out.iterdir()) if p.is_file() and p.name != "verification.json"}})
    return tables, protocol


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pipeline", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--fold", type=int, choices=range(5), help="Optional frozen athlete fold, intersected with temporal labels")
    args = parser.parse_args()
    tables, protocol = run(args.pipeline, args.out, args.fold)
    summary = tables["validation_metrics.csv"]
    print(summary.loc[summary.variable.eq("ALL"), ["model", "cohort", "windows", "athletes", "equal_athlete_MAE_std", "equal_athlete_MAE_skill"]].to_string(index=False))
    print(f"Validation-only artifacts: {args.out.resolve()}; test evaluation: {protocol['test_evaluation_performed']}")


if __name__ == "__main__":
    main()
