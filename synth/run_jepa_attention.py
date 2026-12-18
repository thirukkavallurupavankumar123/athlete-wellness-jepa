"""Run only fixed16D attention JEPA and strict wellness-only; no final test."""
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

from run_supervised_attention import check_tree, align_forecasts, score_validation, subset_windows, ENDPOINTS
from run_supervised_mlp import write_json, paired_seed_mean_comparison
from synth_v0.jepa_attention import parameter_counts, latent_diagnostics
from synth_v0.jepa_training import JEPATrainingConfig, train_jepa
from synth_v0.jepa_probes import fit_probe, train_mean_offsets
from synth_v0.mlp_data import check_artifact_hashes, load_development_windows, read_json
from synth_v0.soccermon import WELLNESS

SEEDS = (0, 1, 2)
VARIANTS = ("both", "wellness_only")


def save_representations(path, representations, windows):
    np.savez_compressed(path, **representations, window_id=windows.window_id,
                        athlete_id=windows.athlete_id, team=windows.team,
                        target_date=windows.target_date, truth=windows.y_raw)


def run(baselines, pipeline, mlp, gru, attention, out):
    roots = {name: Path(value).resolve() for name, value in
             [("baselines", baselines), ("pipeline", pipeline), ("mlp", mlp), ("gru", gru), ("attention", attention)]}
    baselines, pipeline, mlp, gru, attention = (roots[name] for name in ["baselines", "pipeline", "mlp", "gru", "attention"])
    out = Path(out).resolve()
    if any(source == out or source in out.parents or out in source.parents for source in roots.values()):
        raise ValueError("JEPA outputs must be separate from immutable references")
    proofs = {name: (check_artifact_hashes(path) if name in ["baselines", "pipeline"] else check_tree(path)) for name, path in roots.items()}
    train, scaler, train_manifest = load_development_windows(baselines, pipeline, "train")
    val, other_scaler, val_manifest = load_development_windows(baselines, pipeline, "validation")
    if scaler.to_dict() != other_scaler.to_dict():
        raise ValueError("JEPA scaler mismatch")
    previous = read_json(attention/"protocol.json")
    if previous["version"] != "supervised-attention-h7-v1" or previous["test_evaluation_performed"]:
        raise ValueError("JEPA requires the verified supervised attention protocol")
    for path in [mlp, gru, attention]:
        if (path/"normalization.json").read_bytes() != (baselines/"normalization.json").read_bytes():
            raise ValueError("JEPA must reuse the exact existing target/data scaler")
        for label, manifest in [("train", train_manifest), ("validation", val_manifest)]:
            if not pd.read_csv(path/f"{label}_window_manifest.csv").equals(manifest):
                raise ValueError("JEPA must reuse existing forecast keys")
    # Check the supervised code snapshot, not only its saved results.
    for name, digest in previous["code_sha256"].items():
        if hashlib.sha256((Path(__file__).parent/name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Previously validated attention implementation changed: {name}")
    config = JEPATrainingConfig()
    for name in ["learning_rate", "weight_decay", "gradient_clip", "batch_size", "max_epochs"]:
        if getattr(config, name) != previous["config"][name]:
            raise ValueError("JEPA must retain the frozen optimization parameters")
    references = {}
    old = pd.read_csv(baselines/"validation_predictions.csv")
    for name in ["persistence", "rolling_mean_7d", "ridge_both"]:
        references[name] = [align_forecasts(old.loc[old.model.eq(name)], val)]
    for prefix, path, filename, variants in [
        ("mlp", mlp, "validation_predictions.csv", VARIANTS),
        ("gru", gru, "predictions_validation.csv", VARIANTS),
        ("supervised", attention, "predictions_validation.csv", ("attention_both", "attention_wellness_only", "concat_both"))]:
        frame = pd.read_csv(path/filename)
        for variant in variants:
            references[f"{prefix}_{variant}"] = [align_forecasts(frame.loc[frame.variant.eq(variant) & frame.seed.eq(seed)], val) for seed in SEEDS]
    offsets = {"train": train_mean_offsets(baselines, train, scaler.wellness_mean),
               "validation": train_mean_offsets(baselines, val, scaler.wellness_mean)}
    fingerprint = hashlib.sha256(json.dumps({name: proof["artifact_sha256"] for name, proof in proofs.items()}, sort_keys=True).encode()).hexdigest()
    out.mkdir(parents=True, exist_ok=True)
    code_names = ["run_jepa_attention.py", "run_supervised_attention.py", "run_supervised_mlp.py",
                  "tests/test_jepa_attention.py", "tools/verify_jepa_artifacts.py",
                  *[f"synth_v0/{name}.py" for name in ["jepa_attention", "jepa_probes", "jepa_training",
                    "supervised_attention", "supervised_gru", "supervised_mlp", "mlp_data", "calendar_features",
                    "calendar_baselines", "calendar_metrics", "calendar_pipeline", "soccermon"]]]
    protocol = {"version": "jepa-attention-h7-v1", "seeds": list(SEEDS), "variants": list(VARIANTS),
                "config": asdict(config), "history_days": 7, "width": 16, "attention_heads": 2,
                "unchanged_backbone": "SupervisedFusion attention registry/fusion/metadata/GRU; only supervised head removed",
                "predictor": "Linear(16,16),GELU,LayerNorm16,Dropout0.1,Linear(16,16)",
                "target": "EMA copy of online Wellness Encoder14->16->16; complete future14 contract",
                "ema_momentum": 0.99, "ema_timing": "after every optimizer step", "ema_buffers": "copy named buffers exactly; current encoder has none",
                "target_stop_gradient": True, "target_optimizer_excluded": True, "target_always_eval": True,
                "loss": "inverse-athlete weighted mean cosine alignment + unweighted normalized prediction variance + unweighted online future-wellness variance",
                "loss_coefficients": [1., 1., 1.], "variance_gamma": 0.125, "variance_epsilon": 1e-4, "variance_correction": 0,
                "future_regularizer": "training future observations only; never forecasting context; target branch always stop-gradient",
                "selection": "every5 epochs; predicted-future latent ridge probe primary validation MAE; patience6 evaluations; restore best",
                "probe_alphas": [0.01, 0.1, 1., 10., 100., 1000.],
                "probe_fit": "train-only latent weighted mean/SD, mean-one inverse-athlete ridge with unpenalized intercept; per-variable alpha selected on validation",
                "probe_latent_scale_floor": 1e-6, "primary_probe": "prediction", "secondary_probes": ["context", "prediction_train_mean_demeaned"],
                "demeaning": "separate residual-target probe fitted against existing train-calendar athlete means; population fallback for new IDs; add offsets for level reporting",
                "constant_effective_rank": 0, "effective_rank_definition": "exp entropy of centered normalized covariance eigenvalue masses; trace<=1e-12 yields0",
                "strict_wellness_only": "same existing feature/mask/metadata neutralization and training-token exclusion; target keys identical",
                "train_windows": len(train.window_id), "validation_windows": len(val.window_id),
                "normalization_sha256": hashlib.sha256((baselines/"normalization.json").read_bytes()).hexdigest(),
                "test_model_data_loaded": False, "test_evaluation_performed": False, "normalizer_refitted": False,
                "device": "cpu", "torch_threads": 1, "deterministic_algorithms": True, "data_fingerprint": fingerprint,
                "runtime": {"python": platform.python_version(), "torch": str(torch.__version__), "numpy": np.__version__, "pandas": pd.__version__},
                "uncertainty": "1000 paired whole-athlete draws seed1729; average individual-seed errors, not ensemble; conditional on checkpoint/alpha selection",
                "code_sha256": {name: hashlib.sha256((Path(__file__).parent/name).read_bytes()).hexdigest() for name in code_names}}
    write_json(out/"protocol.json", protocol); write_json(out/"training_config.json", asdict(config))
    counts = parameter_counts(); write_json(out/"parameter_counts.json", counts)
    write_json(out/"model_summary.json", {**counts, "online_context": previous["model_names"]["attention_both"] + " without supervised head",
        "history_shape": ["B",7,26], "context_shape": ["B",16], "prediction_shape": ["B",16],
        "future_target_shape": ["B",14], "target_latent_shape": ["B",16], "predictor": protocol["predictor"], "EMA": protocol["target"]})
    (out/"normalization.json").write_bytes((baselines/"normalization.json").read_bytes())
    (out/"coverage.csv").write_bytes((baselines/"coverage.csv").read_bytes())
    train_manifest.to_csv(out/"train_window_manifest.csv", index=False, lineterminator="\n")
    val_manifest.to_csv(out/"validation_window_manifest.csv", index=False, lineterminator="\n")
    np.savez_compressed(out/"train_mean_offsets.npz", train=offsets["train"], validation=offsets["validation"])
    cohorts = {"inclusive": np.ones(len(val.window_id), bool), "training_present": val.training_present_cohort,
               "no_training_history": ~val.training_present_cohort}
    known = np.isin(val.athlete_id, scaler.provenance["fit_athlete_ids"])
    strata = {"known_training_athlete": known, "newly_appearing_athlete": ~known}
    records, checkpoints, metric_tables, diagnostic_rows, forecasts, probe_rows, stratum_tables = [], [], [], [], [], [], []
    predictions, saved_reps = {}, {"train": [], "validation": []}
    for variant in VARIANTS:
        for seed in SEEDS:
            directory = out/variant/f"seed_{seed}"
            _, reps, selected_probe, history, diagnostic, record = train_jepa(train, val, train_manifest, val_manifest,
                scaler.wellness_scale, directory/"best_checkpoint.pt", seed, variant, fingerprint, config,
                progress=lambda message: print(message, flush=True))
            for split, windows in [("train", train), ("validation", val)]:
                save_representations(directory/f"representations_{split}.npz", reps[split], windows)
                saved_reps[split].append(reps[split])
            pd.DataFrame(history).to_csv(directory/"training_history.csv", index=False, lineterminator="\n")
            for row in diagnostic:
                row.update(variant=variant, seed=seed, selected_checkpoint=row["epoch"] == record["best_epoch"])
                diagnostic_rows.append(row)
            # Secondary probes are diagnostics at the primary-selected checkpoint.
            probes = {"prediction": selected_probe,
                      "context": fit_probe(reps["train"]["context"], train, train_manifest, reps["validation"]["context"], val, val_manifest, scaler.wellness_scale),
                      "prediction_train_mean_demeaned": fit_probe(reps["train"]["prediction"], train, train_manifest,
                          reps["validation"]["prediction"], val, val_manifest, scaler.wellness_scale,
                          offsets["train"], offsets["validation"])}
            for probe_name, probe in probes.items():
                latent = "context" if probe_name == "context" else "prediction"
                probe.save(directory/f"probe_{probe_name}.npz")
                raw = probe.predict(reps["validation"][latent])
                if probe_name.endswith("demeaned"):
                    raw += offsets["validation"]
                for cohort, take in cohorts.items():
                    if not take.any(): continue
                    table = score_validation(subset_windows(val, take), raw[take], scaler.wellness_scale,
                                             references["persistence"][0][take], val_manifest.loc[take])
                    table.insert(0,"variant",variant); table.insert(1,"seed",seed); table.insert(2,"cohort",cohort); table.insert(3,"probe",probe_name)
                    probe_rows.append(table)
                    if probe_name == "prediction": metric_tables.append(table)
                for stratum, take in strata.items():
                    if not take.any(): continue
                    table = score_validation(subset_windows(val,take),raw[take],scaler.wellness_scale,references["persistence"][0][take],val_manifest.loc[take])
                    table.insert(0,"variant",variant); table.insert(1,"seed",seed); table.insert(2,"probe",probe_name); table["stratum"] = stratum
                    stratum_tables.append(table)
                frame = pd.DataFrame({"window_id": val.window_id, "athlete_id": val.athlete_id, "team": val.team,
                    "target_date": val.target_date.astype(str), "variant": variant, "seed": seed,
                    "model_name": f"JEPA {variant} {probe_name} ridge probe", "probe": probe_name,
                    "training_present_cohort": val.training_present_cohort, "known_training_athlete": known})
                for i, name in enumerate(WELLNESS):
                    frame[f"truth_{name}"] = val.y_raw[:,i]; frame[f"prediction_{name}"] = raw[:,i]
                forecasts.append(frame)
                if probe_name == "prediction":
                    predictions[(variant,seed)] = raw
                    frame.to_csv(directory/"predictions_validation.csv",index=False,lineterminator="\n")
            records.append(record)
            checkpoints.append({**record,"path":str((directory/"best_checkpoint.pt").relative_to(out)),
                "sha256":hashlib.sha256((directory/"best_checkpoint.pt").read_bytes()).hexdigest()})
            pd.DataFrame(records).to_csv(out/"seed_scores.csv",index=False,lineterminator="\n")
            print(f"completed JEPA {variant} seed={seed}: {record['validation_primary_MAE']:.6f}, best={record['best_epoch']}",flush=True)
    full = pd.concat(metric_tables,ignore_index=True)
    full.loc[full.variable.eq("ALL")].to_csv(out/"validation_metrics.csv",index=False,lineterminator="\n")
    full.loc[full.variable.ne("ALL")].to_csv(out/"per_variable_metrics.csv",index=False,lineterminator="\n")
    summary = full.loc[full.variable.eq("ALL")].groupby(["variant","cohort"],sort=False)[ENDPOINTS].agg(["mean","std"])
    summary.columns = [f"{a}_seed_{b}" for a,b in summary.columns]
    summary.reset_index().to_csv(out/"seed_summary.csv",index=False,lineterminator="\n")
    all_probes = pd.concat(probe_rows,ignore_index=True); all_probes.to_csv(out/"probe_metrics.csv",index=False,lineterminator="\n")
    probe_summary = all_probes.loc[all_probes.variable.eq("ALL")].groupby(["variant","probe","cohort"],sort=False)[ENDPOINTS].agg(["mean","std"])
    probe_summary.columns = [f"{a}_seed_{b}" for a,b in probe_summary.columns]
    probe_summary.reset_index().to_csv(out/"probe_seed_summary.csv",index=False,lineterminator="\n")
    raw_cols = ["equal_athlete_MAE_raw","equal_athlete_RMSE_raw","sample_MAE_raw","sample_RMSE_raw"]
    raw_summary = full.loc[full.variable.ne("ALL")].groupby(["variant","cohort","variable"],sort=False)[raw_cols].agg(["mean","std"])
    raw_summary.columns = [f"{a}_seed_{b}" for a,b in raw_summary.columns]
    raw_summary.reset_index().to_csv(out/"raw_unit_seed_summary.csv",index=False,lineterminator="\n")
    pd.concat(forecasts,ignore_index=True).to_csv(out/"predictions_validation.csv",index=False,lineterminator="\n")
    diagnostic_table = pd.DataFrame(diagnostic_rows)
    for name in ["raw_coordinate_std","normalized_coordinate_std","covariance_eigenvalues","raw_covariance_eigenvalues"]:
        diagnostic_table[name] = diagnostic_table[name].apply(json.dumps)
    diagnostic_table.to_csv(out/"latent_diagnostics.csv",index=False,lineterminator="\n")
    stratified = pd.concat(stratum_tables,ignore_index=True); stratified.to_csv(out/"known_unseen_metrics.csv",index=False,lineterminator="\n")
    strat_summary = stratified.loc[stratified.variable.eq("ALL")].groupby(["variant","probe","stratum"],sort=False)[ENDPOINTS].agg(["mean","std"])
    strat_summary.columns = [f"{a}_seed_{b}" for a,b in strat_summary.columns]
    strat_summary.reset_index().to_csv(out/"known_unseen_seed_summary.csv",index=False,lineterminator="\n")
    for split, windows in [("train",train),("validation",val)]:
        np.savez_compressed(out/f"representations_{split}.npz", **{latent:np.stack([rep[latent] for rep in saved_reps[split]]) for latent in ["context","prediction","target"]},
            variant=np.repeat(VARIANTS,3),seed=np.tile(SEEDS,2),window_id=windows.window_id,athlete_id=windows.athlete_id,team=windows.team,
            target_date=windows.target_date,truth=windows.y_raw)
    references["jepa_wellness_only"] = [predictions[("wellness_only",seed)] for seed in SEEDS]
    comparisons = []
    for cohort,take in cohorts.items():
        if not take.any(): continue
        for variant in VARIANTS:
            for name, refs in references.items():
                comparisons.append(paired_seed_mean_comparison(val.y_raw[take],[predictions[(variant,s)][take] for s in SEEDS],
                    [ref[take] for ref in refs],val.athlete_id[take],scaler.wellness_scale,variant,name,cohort))
    pd.DataFrame(comparisons).to_csv(out/"paired_seed_mean_comparisons.csv",index=False,lineterminator="\n")
    write_json(out/"checkpoint_manifest.json",checkpoints)
    for name,path in roots.items():
        check_artifact_hashes(path) if name in ["baselines","pipeline"] else check_tree(path)
    write_json(out/"verification.json",{"version":"jepa-attention-h7-v1","input_hashes_checked_before_and_after":True,
        "best_checkpoint_reload_exact_all_six":True,"representations_reload_exact_all_six":True,
        "validation_keys_match_existing_manifest":True,"test_model_data_loaded":False,"test_evaluation_performed":False,
        "target_gradients_remained_none":True,"data_fingerprint":fingerprint,
        "reference_artifact_sha256":{name:proof["artifact_sha256"] for name,proof in proofs.items()},
        "artifact_sha256":{str(path.relative_to(out)):hashlib.sha256(path.read_bytes()).hexdigest() for path in sorted(out.rglob("*")) if path.is_file() and path.name!="verification.json"}})
    return pd.DataFrame(records), summary.reset_index(), pd.DataFrame(comparisons)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ["baselines","pipeline","mlp","gru","attention","out"]:
        parser.add_argument(f"--{name}",required=True,type=Path)
    args = parser.parse_args()
    records,summary,_ = run(args.baselines,args.pipeline,args.mlp,args.gru,args.attention,args.out)
    print(records.to_string(index=False)); print(summary.loc[summary.cohort.eq("inclusive")].to_string(index=False))
    print("Completed only fixed JEPA controls. No final test scored; no sensor integration.")
