"""Independent saved-fusion checks: exact reloads, keys, scaling, pandas errors."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

CODE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(CODE))
from run_supervised_attention import check_tree,VARIANTS
from synth_v0.supervised_attention import prepare_inputs,parameter_counts
from synth_v0.mlp_data import load_development_windows
from synth_v0.soccermon import WELLNESS
from synth_v0.attention_training import reload_fusion_checkpoint,predict_standardized


def verify(baselines,pipeline,mlp,gru,out):
    out=Path(out)
    proof=check_tree(out)
    protocol=json.loads((out/"protocol.json").read_text())
    for name,digest in protocol["code_sha256"].items():
        if hashlib.sha256((CODE/name).read_bytes()).hexdigest()!=digest:
            raise ValueError(f"Run code changed: {name}")
    train,scaler,trmanifest=load_development_windows(baselines,pipeline,"train")
    val,_,vmanifest=load_development_windows(baselines,pipeline,"validation")
    if protocol["test_evaluation_performed"] or protocol["test_model_data_loaded"]:
        raise ValueError("Final test must remain excluded")
    if (out/"normalization.json").read_bytes()!=(Path(baselines)/"normalization.json").read_bytes() or (out/"normalization.json").read_bytes()!=(Path(mlp)/"normalization.json").read_bytes():
        raise ValueError("Saved scaler differs from the verified baseline/MLP scaler")
    for label,manifest in [("train",trmanifest),("validation",vmanifest)]:
        if not pd.read_csv(out/f"{label}_window_manifest.csv").equals(manifest):
            raise ValueError("Saved manifest target keys or history differ")
    if (out/"normalization.json").read_bytes()!=(Path(gru)/"normalization.json").read_bytes():
        raise ValueError("fusion scaler differs")
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    records=pd.read_csv(out/"seed_scores.csv")
    metrics=pd.read_csv(out/"validation_metrics.csv")
    variables=pd.read_csv(out/"per_variable_metrics.csv")
    summary=pd.read_csv(out/"seed_summary.csv")
    checkpoints=json.loads((out/"checkpoint_manifest.json").read_text())
    if len(checkpoints)!=12 or len(records)!=12:
        raise ValueError("Need twelve saved fusion checkpoints")
    results,maximum_difference=[],0.
    for variant in VARIANTS:
        kind,input_variant=variant.split("_",1)
        x=prepare_inputs(val,input_variant)
        if x.shape!=(2607,7,26):
            raise ValueError("fusion must retain the calendar sequence shape")
        seed_scores=[]
        for seed in [0,1,2]:
            directory=out/variant/f"seed_{seed}"
            model,cp=reload_fusion_checkpoint(directory/"best_checkpoint.pt",input_variant,protocol["data_fingerprint"],kind)
            if cp["seed"]!=seed or sum(p.numel() for p in model.parameters())!=parameter_counts(kind)["total"]:
                raise ValueError("Architecture or checkpoint seed mismatch")
            prediction=predict_standardized(model,x,cp["config"]["batch_size"])
            if not np.array_equal(prediction,np.load(directory/"predictions_standardized_validation.npy",allow_pickle=False)):
                raise ValueError("fusion reload prediction is not exact")
            raw=prediction.astype(float)*scaler.wellness_scale+scaler.wellness_mean
            frame=pd.read_csv(directory/"predictions_validation.csv")
            if list(frame.window_id)!=list(val.window_id) or not frame.seed.eq(seed).all() or not frame.variant.eq(variant).all():
                raise ValueError("Saved fusion prediction keys differ")
            for prefix,expected in [("prediction",raw),("truth",val.y_raw)]:
                if not np.allclose(frame[[f"{prefix}_{v}" for v in WELLNESS]],expected,rtol=0,atol=1e-12):
                    raise ValueError("fusion prediction CSV differs from restored model/targets")
            hist=pd.read_csv(directory/"training_history.csv")
            best=hist.loc[hist.validation_primary_MAE.idxmin()]
            record=records.loc[records.variant.eq(variant)&records.seed.eq(seed)].iloc[0]
            if best.epoch!=cp["epoch"] or record.best_epoch!=cp["epoch"] or len(hist)!=record.epochs_run:
                raise ValueError("Saved checkpoint is not the primary-MAE minimum")
            if record.stop_reason=="validation_patience" and record.epochs_run-record.best_epoch!=protocol["config"]["patience"]:
                raise ValueError("Early stopping patience mismatch")
            for cohort in ["inclusive","training_present","no_training_history"]:
                take=np.ones(len(raw),bool) if cohort=="inclusive" else val.training_present_cohort
                if cohort=="no_training_history":take=~take
                error=raw[take]-val.y_raw[take]
                eq_mae=pd.DataFrame(np.abs(error)).groupby(val.athlete_id[take]).mean().mean().to_numpy()
                eq_rmse=np.sqrt(pd.DataFrame(error**2).groupby(val.athlete_id[take]).mean()).mean().to_numpy()
                score=(eq_mae/scaler.wellness_scale).mean()
                selected=metrics.loc[metrics.variant.eq(variant)&metrics.seed.eq(seed)&metrics.cohort.eq(cohort)].iloc[0]
                endpoints={"equal_athlete_MAE_std":score,"equal_athlete_RMSE_std":(eq_rmse/scaler.wellness_scale).mean(),
                    "sample_MAE_std":(np.abs(error).mean(0)/scaler.wellness_scale).mean()}
                for name,value in endpoints.items():
                    diff=abs(value-selected[name]);maximum_difference=max(maximum_difference,diff)
                    if diff>1e-12:raise ValueError("Independent endpoint mismatch")
                rows=variables.loc[variables.variant.eq(variant)&variables.seed.eq(seed)&variables.cohort.eq(cohort)].set_index("variable").loc[WELLNESS]
                if not np.allclose(rows.equal_athlete_MAE_raw,eq_mae,rtol=0,atol=1e-12) or not np.allclose(rows.equal_athlete_RMSE_raw,eq_rmse,rtol=0,atol=1e-12):
                    raise ValueError("Independent per-variable raw error mismatch")
                if cohort=="inclusive":
                    seed_scores.append(score)
                    if not np.isclose(score,cp["validation_primary_score"],rtol=0,atol=1e-12):raise ValueError("Checkpoint score mismatch")
            results.append({"variant":variant,"seed":seed,"best_epoch":cp["epoch"],"parameter_count":parameter_counts(kind)["total"],"checkpoint_reload":"exact"})
        row=summary.loc[summary.variant.eq(variant)&summary.cohort.eq("inclusive")].iloc[0]
        if not np.isclose(row.equal_athlete_MAE_std_seed_mean,np.mean(seed_scores),rtol=0,atol=1e-12) or not np.isclose(row.equal_athlete_MAE_std_seed_std,np.std(seed_scores,ddof=1),rtol=0,atol=1e-12):
            raise ValueError("Seed mean/sample SD mismatch")
    result={"checks":results,"training_windows":len(train.window_id),"validation_windows":len(val.window_id),
        "hashes_keys_scaler_and_independent_errors":"passed","maximum_endpoint_difference":maximum_difference,
        "test_evaluation_performed":False,"verifier_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    path=out/"artifact_validation.json"
    path.write_text(json.dumps(result,indent=2)+"\n")
    proof["artifact_sha256"][path.name]=hashlib.sha256(path.read_bytes()).hexdigest()
    (out/"verification.json").write_text(json.dumps(proof,indent=2)+"\n")
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ["baselines","pipeline","mlp","gru","out"]:parser.add_argument(f"--{name}",required=True,type=Path)
    args=parser.parse_args()
    print(json.dumps(verify(args.baselines,args.pipeline,args.mlp,args.gru,args.out),indent=2))
