"""Fixed supervised attention and bounded encoded-concat controls; validation only."""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from run_supervised_mlp import paired_seed_mean_comparison, write_json
from synth_v0.calendar_metrics import level_metrics
from synth_v0.mlp_data import check_artifact_hashes, load_development_windows, read_json
from synth_v0.soccermon import WELLNESS
from synth_v0.attention_training import FusionTrainingConfig, train_fusion
from synth_v0.supervised_attention import prepare_inputs, parameter_counts

SEEDS = (0, 1, 2)
VARIANTS = ("attention_both", "attention_wellness_only", "concat_both", "concat_wellness_only")
COUNTS = {kind: parameter_counts(kind) for kind in ["attention", "concat"]}
MODEL_NAMES = {label: f"encoded {label.split('_', 1)[0]} " + ("training+wellness" if label.endswith("_both") else "strict wellness-only") for label in VARIANTS}
PRIMARY = "equal_athlete_MAE_std"
ENDPOINTS = [PRIMARY, "equal_athlete_RMSE_std", "sample_MAE_std", "sample_RMSE_std"]


def check_tree(root):
    """Verify nested prior neural artifacts without loading any model."""
    root = Path(root).resolve()
    proof = read_json(root/"verification.json")
    for name, digest in proof["artifact_sha256"].items():
        path = (root/name).resolve()
        if root not in path.parents or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Unverified or unsafe prior neural artifact: {name}")
    return proof


def align_forecasts(frame, windows):
    if frame.window_id.duplicated().any() or set(frame.window_id) != set(windows.window_id):
        raise ValueError("Reference forecasts differ from existing validation keys")
    frame = frame.set_index("window_id").loc[windows.window_id]
    if not np.array_equal(frame.athlete_id.to_numpy(str), windows.athlete_id) or not np.array_equal(frame.target_date.to_numpy(str), windows.target_date.astype(str)):
        raise ValueError("Reference athlete/date keys mismatch")
    if not np.allclose(frame[[f"truth_{v}" for v in WELLNESS]], windows.y_raw, rtol=0, atol=1e-12):
        raise ValueError("Reference targets differ from fusion targets")
    prediction = frame[[f"prediction_{v}" for v in WELLNESS]].to_numpy(float)
    if not np.isfinite(prediction).all():
        raise ValueError("Nonfinite reference forecasts")
    return prediction


def score_validation(windows, prediction, scale, reference, manifest):
    """Scoring wrapper forbids test keys/dates even when passed arbitrary arrays."""
    dates = windows.target_date.astype("datetime64[D]")
    if not np.all((dates >= np.datetime64("2021-07-08")) & (dates <= np.datetime64("2021-09-30"))):
        raise ValueError("Only validation forecast keys can be scored; final test prohibited")
    if not manifest.split.eq("val").all() or not np.array_equal(windows.window_id, manifest.window_id.to_numpy(str)):
        raise ValueError("Scoring requires matching validation manifest keys")
    if not np.array_equal(windows.athlete_id, manifest.athlete_id.to_numpy(str)) or not np.array_equal(dates, pd.to_datetime(manifest.target_date).to_numpy(dtype="datetime64[D]")):
        raise ValueError("Scoring athlete/date keys differ from validation manifest")
    return level_metrics(windows.y_raw, prediction, windows.athlete_id, scale, reference)


def subset_windows(windows, take):
    return replace(windows, **{name: value[take] for name, value in vars(windows).items()})


def run(baselines, pipeline, mlp, gru, out):
    baselines, pipeline, mlp, gru, out = (Path(p).resolve() for p in [baselines, pipeline, mlp, gru, out])
    for source in [baselines, pipeline, mlp, gru]:
        if source == out or source in out.parents or out in source.parents:
            raise ValueError("Fusion output must be separate from verified input artifacts")
    baseline_proof, pipeline_proof, mlp_proof = check_artifact_hashes(baselines), check_artifact_hashes(pipeline), check_tree(mlp)
    gru_proof = check_tree(gru)
    gru_protocol = read_json(gru/"protocol.json")
    if gru_protocol["version"] != "supervised-gru-h7-v1" or gru_protocol["test_evaluation_performed"]:
        raise ValueError("Only verified validation-only GRU references are supported")
    previous_protocol = read_json(mlp/"mlp_protocol.json")
    if previous_protocol["version"] != "supervised-mlp-h7-v1" or previous_protocol["test_evaluation_performed"]:
        raise ValueError("Only the verified validation-only MLP references are supported")
    train, scaler, train_manifest = load_development_windows(baselines, pipeline, "train")
    val, same_scaler, val_manifest = load_development_windows(baselines, pipeline, "validation")
    if scaler.to_dict() != same_scaler.to_dict() or (mlp/"normalization.json").read_bytes() != (baselines/"normalization.json").read_bytes():
        raise ValueError("Fusion must reuse exactly the MLP/baseline scaler")
    for label, manifest in [("train", train_manifest), ("validation", val_manifest)]:
        if not pd.read_csv(mlp/f"{label}_window_manifest.csv").equals(manifest):
            raise ValueError("Fusion/MLP forecast manifests differ")
    references = {}
    old = pd.read_csv(baselines/"validation_predictions.csv")
    for name in ["persistence", "rolling_mean_7d", "ridge_both", "ridge_wellness_only"]:
        references[name] = [align_forecasts(old.loc[old.model.eq(name)], val)]
    old_mlp = pd.read_csv(mlp/"validation_predictions.csv")
    for variant in ("both", "wellness_only"):
        references[f"mlp_{variant}"] = [align_forecasts(old_mlp.loc[old_mlp.variant.eq(variant) & old_mlp.seed.eq(s)], val) for s in SEEDS]
    old_gru = pd.read_csv(gru/"predictions_validation.csv")
    for variant in ("both", "wellness_only"):
        references[f"gru_{variant}"] = [align_forecasts(old_gru.loc[old_gru.variant.eq(variant) & old_gru.seed.eq(s)], val) for s in SEEDS]
    if (gru/"normalization.json").read_bytes() != (baselines/"normalization.json").read_bytes():
        raise ValueError("GRU and fusion scalers differ")
    for label, manifest in [("train", train_manifest), ("validation", val_manifest)]:
        if not pd.read_csv(gru/f"{label}_window_manifest.csv").equals(manifest):
            raise ValueError("GRU and fusion manifest keys differ")
    config = FusionTrainingConfig()
    if asdict(config) != previous_protocol["config"] or asdict(config) != gru_protocol["config"]:
        raise ValueError("Fusion training must match the verified MLP/GRU protocol")
    fingerprint = hashlib.sha256(json.dumps({"baseline": baseline_proof["artifact_sha256"],
        "pipeline": pipeline_proof["artifact_sha256"], "mlp": mlp_proof["artifact_sha256"], "gru": gru_proof["artifact_sha256"]}, sort_keys=True).encode()).hexdigest()
    out.mkdir(parents=True, exist_ok=True)
    code_files = [Path(__file__), Path(__file__).parent/"run_supervised_mlp.py",
        *[Path(__file__).parent/f"synth_v0/{name}.py" for name in
          ["supervised_attention", "attention_training", "supervised_gru", "supervised_mlp", "mlp_data", "calendar_features", "calendar_baselines", "calendar_metrics", "calendar_pipeline", "soccermon"]],
        Path(__file__).parent/"tests/test_supervised_attention.py", Path(__file__).parent/"tools/verify_attention_artifacts.py"]
    protocol = {"version": "supervised-attention-h7-v1", "seeds": list(SEEDS), "variants": list(VARIANTS), "model_names": MODEL_NAMES,
                "history_days": 7, "input": "[B,7,26], named tokens [B,7,K,16], fused [B,7,16]; calendar order unchanged",
                "fusion_kinds": ["attention", "concat"], "registry": "named encoders, stable learned identity per name, sorted canonical order",
                "attention": "learned common query; pre-LN MHA(16,2), residual, pre-LN FFN(16,32,16), residual, final LN; dropout0.1",
                "concat": "masked tokens + presence + metadata -> Linear(40,16), GELU, LN, dropout0.1, Linear(16,16)",
                "empty_day": "skip fusion on all-absent days; learned empty16 + metadata projection, daily LN", "hidden_state_carryover": False,
                "config": asdict(config), "parameter_counts": COUNTS, "optimizer": "AdamW",
                "primary_endpoint": "mean of seven equal-athlete standardized validation MAEs", "validation_check": "every epoch",
                "loss": "standardized MSE; same mean-one inverse-athlete N/(A*n_i) weights and uniform shuffled windows as MLP",
                "selection": "strictly lower primary MAE; patience15, max100; restore best checkpoint",
                "normalizer_refitted": False, "normalization_sha256": hashlib.sha256((baselines/"normalization.json").read_bytes()).hexdigest(),
                "strict_wellness_only": "training6 and per-day indices20/22/24 zero; training token absent; model also enforces isolation; no ID/team consumed",
                "prediction_clipping": False, "seed_std_ddof": 1, "paired_seeds": "same initialization and row-shuffle seeds within fusion variants; mask patterns can change dropout draws",
                "train_windows": len(train.window_id), "validation_windows": len(val.window_id),
                "train_athletes": len(np.unique(train.athlete_id)), "validation_athletes": len(np.unique(val.athlete_id)),
                "known_athlete_definition": "membership in training-period normalizer/mean-reference fit IDs, matching the prior strata",
                "test_model_data_loaded": False, "test_evaluation_performed": False, "data_fingerprint": fingerprint,
                "uncertainty": "1000 paired whole-athlete percentile95% draws, seed1729; average individual-seed errors, not ensemble; conditional on selection",
                "runtime": {"python": platform.python_version(), "torch": str(torch.__version__), "numpy": np.__version__, "pandas": pd.__version__},
                "device": "cpu", "torch_threads": 1, "deterministic_algorithms": True,
                "code_sha256": {str(p.relative_to(Path(__file__).parent)): hashlib.sha256(p.read_bytes()).hexdigest() for p in code_files}}
    write_json(out/"protocol.json", protocol)
    write_json(out/"training_config.json", {**asdict(config), "optimizer": "AdamW", "seeds": list(SEEDS), "evaluation_every_epochs": 1})
    write_json(out/"parameter_counts.json", COUNTS)
    write_json(out/"model_summary.json", {"width":16,"attention_heads":2,"registry_modalities":["training","wellness"],
        "encoders":"Linear(input,16), GELU, LayerNorm16, Dropout0.1, Linear(16,16)",
        "metadata":"Linear(6,16); additive on every day, then daily LayerNorm16",
        "temporal":"GRU(16,16,1,batch_first=True); no cached hidden state",
        "head":"Linear(16,16), GELU, LayerNorm16, Dropout0.1, Linear(16,7)",
        "input_shape":["B",7,26],"fused_shape":["B",7,16],"output_shape":["B",7],"parameters":COUNTS})
    (out/"normalization.json").write_bytes((baselines/"normalization.json").read_bytes())
    train_manifest.to_csv(out/"train_window_manifest.csv", index=False, lineterminator="\n")
    val_manifest.to_csv(out/"validation_window_manifest.csv", index=False, lineterminator="\n")
    # Coverage is identical because the target keys and history are unchanged.
    (out/"coverage.csv").write_bytes((baselines/"coverage.csv").read_bytes())
    cohorts = {"inclusive": np.ones(len(val.window_id), bool), "training_present": val.training_present_cohort,
               "no_training_history": ~val.training_present_cohort}
    known = np.isin(val.athlete_id, scaler.provenance["fit_athlete_ids"])
    strata = {"known_training_athlete": known, "newly_appearing_athlete": ~known}
    predictions, records, metric_rows, stratified_rows, saved_forecasts, checkpoint_records = {}, [], [], [], [], []
    for variant in VARIANTS:
        kind, input_variant = variant.split("_", 1)
        tx, vx = prepare_inputs(train, input_variant), prepare_inputs(val, input_variant)
        for seed in SEEDS:
            directory = out/variant/f"seed_{seed}"
            _, standardized, history, result = train_fusion(tx, train.y_standardized, train.athlete_id,
                vx, val.y_standardized, val.athlete_id, directory/"best_checkpoint.pt", seed, input_variant, fingerprint, config,
                progress=lambda message: print(message, flush=True), fusion_kind=kind)
            result["input_variant"] = input_variant
            result["variant"] = variant
            if result["parameters"] != COUNTS[kind]["total"]:
                raise ValueError("Fusion parameter count changed")
            raw = standardized.astype(float)*scaler.wellness_scale+scaler.wellness_mean
            predictions[(variant, seed)] = raw
            pd.DataFrame(history).to_csv(directory/"training_history.csv", index=False, lineterminator="\n")
            np.save(directory/"predictions_standardized_validation.npy", standardized, allow_pickle=False)
            frame = pd.DataFrame({"window_id": val.window_id, "athlete_id": val.athlete_id, "team": val.team,
                "target_date": val.target_date.astype(str), "seed": seed, "variant": variant, "model_name": MODEL_NAMES[variant],
                "training_present_cohort": val.training_present_cohort, "known_training_athlete": known})
            for k, name in enumerate(WELLNESS):
                frame[f"truth_{name}"] = val.y_raw[:, k]; frame[f"prediction_{name}"] = raw[:, k]
            frame.to_csv(directory/"predictions_validation.csv", index=False, lineterminator="\n")
            saved_forecasts.append(frame)
            for cohort, take in cohorts.items():
                if not take.any():
                    continue
                table = score_validation(subset_windows(val, take), raw[take], scaler.wellness_scale, references["persistence"][0][take], val_manifest.loc[take])
                table.insert(0,"model_name",MODEL_NAMES[variant]); table.insert(1,"variant",variant); table.insert(2,"seed",seed); table.insert(3,"cohort",cohort)
                metric_rows.append(table)
                if cohort == "inclusive" and not np.isclose(table.loc[table.variable.eq("ALL"),PRIMARY].item(), result["validation_primary_MAE"], rtol=0, atol=1e-12):
                    raise ValueError("Raw and standardized fusion endpoint mismatch")
            for stratum, take in strata.items():
                if not take.any():
                    continue
                table = score_validation(subset_windows(val,take),raw[take],scaler.wellness_scale,references["persistence"][0][take],val_manifest.loc[take])
                table.insert(0,"variant",variant); table.insert(1,"seed",seed); table["stratum"] = stratum
                stratified_rows.append(table)
            records.append(result)
            checkpoint_records.append({**result, "path": str((directory/"best_checkpoint.pt").relative_to(out)),
                "sha256": hashlib.sha256((directory/"best_checkpoint.pt").read_bytes()).hexdigest()})
            pd.DataFrame(records).to_csv(out/"seed_scores.csv",index=False,lineterminator="\n")
            print(f"completed {variant} seed={seed}: {result['validation_primary_MAE']:.6f}, best={result['best_epoch']}",flush=True)
    all_metrics = pd.concat(metric_rows,ignore_index=True)
    endpoint_metrics = all_metrics.loc[all_metrics.variable.eq("ALL")]
    endpoint_metrics.to_csv(out/"validation_metrics.csv",index=False,lineterminator="\n")
    all_metrics.loc[all_metrics.variable.ne("ALL")].to_csv(out/"per_variable_metrics.csv",index=False,lineterminator="\n")
    summary = endpoint_metrics.groupby(["variant","cohort"],sort=False)[ENDPOINTS].agg(["mean","std"])
    summary.columns = [f"{a}_seed_{b}" for a,b in summary.columns]
    summary.reset_index().to_csv(out/"seed_summary.csv",index=False,lineterminator="\n")
    raw_columns = ["equal_athlete_MAE_raw","equal_athlete_RMSE_raw","sample_MAE_raw","sample_RMSE_raw"]
    raw_summary = all_metrics.loc[all_metrics.variable.ne("ALL")].groupby(["variant","cohort","variable"],sort=False)[raw_columns].agg(["mean","std"])
    raw_summary.columns = [f"{a}_seed_{b}" for a,b in raw_summary.columns]
    raw_summary.reset_index().to_csv(out/"raw_unit_seed_summary.csv",index=False,lineterminator="\n")
    pd.concat(saved_forecasts,ignore_index=True).to_csv(out/"predictions_validation.csv",index=False,lineterminator="\n")
    stratified = pd.concat(stratified_rows,ignore_index=True)
    stratified.to_csv(out/"known_unseen_metrics.csv",index=False,lineterminator="\n")
    s_summary = stratified.loc[stratified.variable.eq("ALL")].groupby(["variant","stratum"],sort=False)[["windows","athletes",*ENDPOINTS]].agg(["mean","std"])
    s_summary.columns = [f"{a}_seed_{b}" for a,b in s_summary.columns]
    s_summary.reset_index().to_csv(out/"known_unseen_seed_summary.csv",index=False,lineterminator="\n")
    for variant in VARIANTS:
        references[variant] = [predictions[(variant,s)] for s in SEEDS]
    comparisons, seed_comparisons = [], []
    for cohort,take in cohorts.items():
        if not take.any():
            continue
        for variant in VARIANTS:
            forecasts = [predictions[(variant,s)][take] for s in SEEDS]
            for reference_name,refs in references.items():
                comparisons.append(paired_seed_mean_comparison(val.y_raw[take],forecasts,[r[take] for r in refs],val.athlete_id[take],
                    scaler.wellness_scale,variant,reference_name,cohort))
                for seed in SEEDS:
                    ref = refs[seed] if len(refs)==3 else refs[0]
                    row = score_validation(subset_windows(val,take),predictions[(variant,seed)][take],scaler.wellness_scale,ref[take],val_manifest.loc[take])
                    point = row.loc[row.variable.eq("ALL")].iloc[0]
                    seed_comparisons.append({"variant":variant,"seed":seed,"cohort":cohort,"reference":reference_name,
                        "primary_MAE_std":point[PRIMARY],"MAE_skill":point.equal_athlete_MAE_skill})
    pd.DataFrame(comparisons).to_csv(out/"paired_seed_mean_comparisons.csv",index=False,lineterminator="\n")
    pd.DataFrame(seed_comparisons).to_csv(out/"comparisons_per_seed.csv",index=False,lineterminator="\n")
    write_json(out/"checkpoint_manifest.json",checkpoint_records)
    check_artifact_hashes(baselines);check_artifact_hashes(pipeline);check_tree(mlp);check_tree(gru)
    write_json(out/"verification.json",{"version":"supervised-attention-h7-v1","best_checkpoint_reload_exact_all_twelve":True,
        "validation_keys_match_existing_manifest":True,"test_model_data_loaded":False,"test_evaluation_performed":False,
        "input_hashes_checked_before_and_after":True,"data_fingerprint":fingerprint,
        "baseline_artifact_sha256":baseline_proof["artifact_sha256"],"pipeline_artifact_sha256":pipeline_proof["artifact_sha256"],
        "mlp_artifact_sha256":mlp_proof["artifact_sha256"],"gru_artifact_sha256":gru_proof["artifact_sha256"],
        "artifact_sha256":{str(p.relative_to(out)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(out.rglob("*")) if p.is_file() and p.name!="verification.json"}})
    return pd.DataFrame(records),summary.reset_index(),pd.DataFrame(comparisons)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baselines",required=True,type=Path)
    parser.add_argument("--pipeline",required=True,type=Path)
    parser.add_argument("--mlp",required=True,type=Path)
    parser.add_argument("--gru",required=True,type=Path)
    parser.add_argument("--out",required=True,type=Path)
    args=parser.parse_args()
    records,summary,comparisons=run(args.baselines,args.pipeline,args.mlp,args.gru,args.out)
    print(records.to_string(index=False))
    print(summary.loc[summary.cohort.eq("inclusive")].to_string(index=False))
    print("Completed only supervised attention/concat controls. No JEPA. No final test scored.")
