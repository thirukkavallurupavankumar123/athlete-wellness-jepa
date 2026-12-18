"""Independent saved-JEPA checks: keys, frozen target, probes and representations."""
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
from run_supervised_attention import check_tree
from synth_v0.mlp_data import load_development_windows
from synth_v0.supervised_attention import prepare_inputs
from synth_v0.jepa_attention import extract_representations, latent_diagnostics, parameter_counts
from synth_v0.jepa_training import reload_checkpoint
from synth_v0.jepa_probes import FrozenProbe, fit_probe, train_mean_offsets
from synth_v0.soccermon import WELLNESS


def verify(baselines, pipeline, out):
    out = Path(out); proof = check_tree(out)
    protocol = json.loads((out/"protocol.json").read_text(encoding="utf-8"))
    for name, digest in protocol["code_sha256"].items():
        if hashlib.sha256((CODE/name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"JEPA run code changed: {name}")
    train, scaler, trm = load_development_windows(baselines, pipeline, "train")
    val, _, vam = load_development_windows(baselines, pipeline, "validation")
    if protocol["test_model_data_loaded"] or protocol["test_evaluation_performed"]:
        raise ValueError("Final test must remain excluded")
    if (out/"normalization.json").read_bytes() != (Path(baselines)/"normalization.json").read_bytes():
        raise ValueError("JEPA scaler changed")
    for split, manifest in [("train",trm),("validation",vam)]:
        if not pd.read_csv(out/f"{split}_window_manifest.csv").equals(manifest):
            raise ValueError("JEPA manifest differs")
    torch.set_num_threads(1); torch.use_deterministic_algorithms(True)
    metrics = pd.read_csv(out/"validation_metrics.csv"); scores = pd.read_csv(out/"seed_scores.csv")
    diagnostics = pd.read_csv(out/"latent_diagnostics.csv")
    if len(scores) != 6 or parameter_counts()["online_trainable"] != 5632 or parameter_counts()["frozen_target"] != 544:
        raise ValueError("Incorrect JEPA seeds or parameter counts")
    offsets = {"train":train_mean_offsets(baselines,train,scaler.wellness_mean),
               "validation":train_mean_offsets(baselines,val,scaler.wellness_mean)}
    checks = []; maximum_difference = 0.
    for variant in ["both","wellness_only"]:
        for seed in [0,1,2]:
            directory = out/variant/f"seed_{seed}"
            model, cp = reload_checkpoint(directory/"best_checkpoint.pt",variant,protocol["data_fingerprint"])
            if cp["seed"] != seed or model.target_encoder.training or any(p.requires_grad or p.grad is not None for p in model.target_encoder.parameters()):
                raise ValueError("JEPA target is not frozen or checkpoint seed differs")
            representations = {}
            for split, windows in [("train",train),("validation",val)]:
                actual = extract_representations(model,prepare_inputs(windows,variant),windows.target_wellness,cp["config"]["batch_size"])
                with np.load(directory/f"representations_{split}.npz",allow_pickle=False) as saved:
                    if not np.array_equal(saved["window_id"],windows.window_id) or not np.array_equal(saved["athlete_id"],windows.athlete_id) or not np.array_equal(saved["target_date"],windows.target_date):
                        raise ValueError("Saved representation forecast keys differ")
                    for latent, values in actual.items():
                        if not np.array_equal(saved[latent],values):
                            raise ValueError("Restored JEPA representation differs")
                        diag = latent_diagnostics(values)
                        row = diagnostics.loc[diagnostics.variant.eq(variant)&diagnostics.seed.eq(seed)&diagnostics.epoch.eq(cp["epoch"])&diagnostics.split.eq(split)&diagnostics.latent.eq(latent)].iloc[0]
                        for name in ["mean_l2_norm","normalized_mean_std_ratio","centered_effective_rank","mean_pairwise_cosine"]:
                            if not np.isclose(diag[name],row[name],rtol=0,atol=1e-12):
                                raise ValueError("Restored latent diagnostics differ")
                representations[split] = actual
            for name,latent,demeaned in [("prediction","prediction",False),("context","context",False),("prediction_train_mean_demeaned","prediction",True)]:
                probe = FrozenProbe.load(directory/f"probe_{name}.npz")
                refit = fit_probe(representations["train"][latent],train,trm,representations["validation"][latent],val,vam,
                                  scaler.wellness_scale,offsets["train"] if demeaned else None,offsets["validation"] if demeaned else None)
                if not np.array_equal(probe.coefficients,refit.coefficients) or not np.array_equal(probe.alphas,refit.alphas) or not np.array_equal(probe.feature_mean,refit.feature_mean) or not np.array_equal(probe.feature_scale,refit.feature_scale):
                    raise ValueError("Saved frozen probe does not reproduce train-only fitting")
            probe = FrozenProbe.load(directory/"probe_prediction.npz")
            prediction = probe.predict(representations["validation"]["prediction"])
            frame = pd.read_csv(directory/"predictions_validation.csv")
            if list(frame.window_id) != list(val.window_id) or not np.allclose(frame[[f"prediction_{name}" for name in WELLNESS]],prediction,rtol=0,atol=1e-12):
                raise ValueError("Saved JEPA predictions differ")
            for cohort in ["inclusive","training_present","no_training_history"]:
                take = np.ones(len(prediction),bool) if cohort=="inclusive" else val.training_present_cohort
                if cohort=="no_training_history": take=~take
                errors = prediction[take]-val.y_raw[take]
                per_athlete = pd.DataFrame(np.abs(errors)).groupby(val.athlete_id[take]).mean().mean().to_numpy()
                score = float((per_athlete/scaler.wellness_scale).mean())
                row = metrics.loc[metrics.variant.eq(variant)&metrics.seed.eq(seed)&metrics.cohort.eq(cohort)].iloc[0]
                maximum_difference = max(maximum_difference,abs(score-row.equal_athlete_MAE_std))
                if not np.isclose(score,row.equal_athlete_MAE_std,rtol=0,atol=1e-12):
                    raise ValueError("Independent JEPA primary metric differs")
                if cohort=="inclusive" and not np.isclose(score,cp["validation_primary_MAE"],rtol=0,atol=1e-12):
                    raise ValueError("Checkpoint primary score differs")
            history = pd.read_csv(directory/"training_history.csv")
            minimum = history.loc[history.validation_primary_MAE.idxmin()]
            if cp["epoch"] != minimum.epoch:
                raise ValueError("JEPA selected by something other than primary probe score")
            selected = scores.loc[scores.variant.eq(variant)&scores.seed.eq(seed)].iloc[0]
            if selected.stop_reason=="validation_probe_patience" and selected.epochs_run-selected.best_epoch!=cp["config"]["patience"]*cp["config"]["evaluation_every"]:
                raise ValueError("JEPA evaluation patience mismatch")
            checks.append({"variant":variant,"seed":seed,"best_epoch":cp["epoch"],"representations":"exact", "probe_refit":"exact", "target":"frozen/eval/no gradients"})
    result = {"checks":checks,"maximum_primary_difference":maximum_difference,"hashes_keys_scaler_and_train_only_probes":"passed","test_evaluation_performed":False}
    path = out/"artifact_validation.json"; path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    proof["artifact_sha256"][path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    (out/"verification.json").write_text(json.dumps(proof,indent=2)+"\n",encoding="utf-8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ["baselines","pipeline","out"]: parser.add_argument(f"--{name}",required=True,type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(args.baselines,args.pipeline,args.out),indent=2))
