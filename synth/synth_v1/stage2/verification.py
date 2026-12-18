"""Independent saved-result reconstruction; no neural training or test access."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from synth_v0.jepa_training import reload_checkpoint as reload_v0
from synth_v0.supervised_attention import prepare_inputs
from .training import reload_checkpoint
from .losses import extract_representations,latent_diagnostics
from .probes import FrozenProbe,fit_probe,CapacityMLP,predict_probe
from .data import load_development
from .artifacts import (require,sha256,write_json,validate_output,verify_identities,check_identities,install_access_guard)
from .config import VARIABLES,JEPA_ROOT,STAGE1_ROOT
from .evaluation import historical_references,align_forecasts,group_key,promotion_rule,write_report


def independent_errors(truth,prediction,ids,metric):
    error=prediction-truth
    frame=pd.DataFrame(np.abs(error) if metric=='MAE' else error**2)
    values=frame.groupby(np.asarray(ids,str),sort=True).mean().to_numpy()
    return values if metric=='MAE' else np.sqrt(values)


def verify(output):
    output=validate_output(output,new=False)
    provenance=json.loads((output/'provenance.json').read_text())
    registry,old_config=verify_identities();check_identities(provenance['sources'])
    access=install_access_guard(registry,provenance['sources'],output)
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    data,scaler=load_development();train,tm=data['train'];val,vm=data['validation']
    records=json.loads((output/'checkpoint_manifest.json').read_text())
    require(len(records)==12 and {(r['dimension'],r['variant'],r['seed']) for r in records}==
        {(d,v,s) for d in (16,64) for v in ('both','wellness_only') for s in (0,1,2)},'JEPA matrix incomplete')
    scores=pd.read_csv(output/'fit_scores.csv',float_precision='round_trip')
    require(len(scores)==48 and not scores.duplicated(['dimension','variant','encoder_seed','probe','probe_seed']).any(),'Fit matrix mismatch')
    fits=[];checks=[]
    for record in records:
        d,v,s=record['dimension'],record['variant'],record['seed']
        expected=Path(f'd{d}')/v/f'encoder_seed_{s}'
        require(Path(record['directory'])==expected,'Unexpected encoder path')
        directory=output/expected
        require(sha256(directory/'best_checkpoint.pt')==record['checkpoint_sha256'],'Checkpoint hash changed')
        loader=reload_v0 if d==16 else reload_checkpoint
        model,checkpoint=loader(directory/'best_checkpoint.pt',v)
        require(not model.target_encoder.training and all(not p.requires_grad and p.grad is None for p in model.target_encoder.parameters()),'EMA freeze failed')
        reps={}
        for split,windows in [('train',train),('validation',val)]:
            replay=extract_representations(model,prepare_inputs(windows,v),windows.target_wellness,128)
            with np.load(directory/f'representations_{split}.npz',allow_pickle=False) as z:
                require(np.array_equal(z['window_id'],windows.window_id) and np.array_equal(z['athlete_id'],windows.athlete_id) and
                        np.array_equal(z['target_date'],windows.target_date) and np.array_equal(z['truth'],windows.y_raw),'Representation keys/labels mismatch')
                for name in ('prediction','context','target'):
                    require(np.array_equal(replay[name],z[name]),'Neural representation replay is not exact')
                    require(not latent_diagnostics(replay[name])['constant_screen'],'Collapsed representation')
            reps[split]=replay['prediction']
        if d==16:
            old=next(x for x in old_config['identity']['records'] if x['variant']==v and x['seed']==s)
            previous=torch.load(old['checkpoint_path'],weights_only=True,map_location='cpu')
            require(all(torch.equal(x,previous['model_state'][k]) for k,x in model.state_dict().items()),'Historical 16D state mismatch')
        ridge=FrozenProbe.load(directory/'selected_prediction_probe.npz')
        refit=fit_probe(reps['train'],train,tm,reps['validation'],val,vm,scaler.wellness_scale)
        for k in vars(ridge):require(np.array_equal(getattr(ridge,k),getattr(refit,k)),'Independent selected Ridge refit differs: '+k)
        frame=pd.read_csv(directory/'predictions_validation_ridge.csv',float_precision='round_trip')
        pred=align_forecasts(frame,val)
        require(np.array_equal(pred,ridge.predict(reps['validation'])),'Ridge forecast round trip differs')
        hist=pd.read_csv(directory/'training_history.csv',float_precision='round_trip')
        evaluated=hist[hist.validation_evaluated]
        selected=int(evaluated.loc[evaluated.validation_primary_MAE.idxmin(),'epoch'])
        require(selected==record['best_epoch']==checkpoint['epoch'],'Ridge-selected encoder epoch mismatch')
        require(len(hist)==record['epochs_run'] and len(hist)<=100 and
                (len(hist)==100 or len(hist)-selected==30),'JEPA stopping policy differs')
        require(record['optimizer_steps_run']==len(hist)*92 and checkpoint['optimizer_steps']==selected*92,'Optimizer steps mismatch')
        fits.append({'dimension':d,'variant':v,'encoder_seed':s,'probe':'ridge','probe_seed':-1,'prediction':pred})
        vx=(reps['validation'].astype(float)-ridge.feature_mean)/ridge.feature_scale
        for p in (0,1,2):
            sub=directory/f'probe_seed_{p}';c=torch.load(sub/'selected_mlp.pt',weights_only=True,map_location='cpu')
            require(c['encoder_epoch']==selected and c['encoder_checkpoint_sha256']==record['checkpoint_sha256'] and
                    c['dimension']==d and c['probe_seed']==p and c['frozen_after_selection'],'MLP selected encoder identity mismatch')
            for field,expected_value in [('feature_mean',ridge.feature_mean),('feature_scale',ridge.feature_scale),
                                         ('target_mean',scaler.wellness_mean),('target_scale',scaler.wellness_scale)]:
                require(np.array_equal(c[field],expected_value),'MLP scaler differs')
            mlp=CapacityMLP(d);mlp.load_state_dict(c['model_state']);mlp.requires_grad_(False)
            frame=pd.read_csv(sub/'predictions_validation.csv',float_precision='round_trip');pred=align_forecasts(frame,val)
            require(np.array_equal(pred,predict_probe(mlp,vx,scaler.wellness_mean,scaler.wellness_scale)),'MLP forecast replay differs')
            h=pd.read_csv(sub/'history.csv',float_precision='round_trip');values=h.validation_equal_athlete_standardized_mae.to_numpy()
            require(int(np.argmin(values))+1==c['epoch'] and (len(h)==100 or len(h)-c['epoch']==15),'MLP selection/stopping mismatch')
            actual=float((independent_errors(val.y_raw,pred,val.athlete_id,'MAE').mean(0)/scaler.wellness_scale).mean())
            require(abs(actual-c['validation_score'])<1e-12,'MLP checkpoint score differs')
            if d==16:
                old_frame=pd.read_csv(STAGE1_ROOT/v/f'encoder_seed_{s}'/f'probe_seed_{p}'/'predictions_validation.csv',float_precision='round_trip')
                require(np.array_equal(pred,align_forecasts(old_frame,val)),'Stage-1 MLP parity differs')
            fits.append({'dimension':d,'variant':v,'encoder_seed':s,'probe':'mlp','probe_seed':p,'prediction':pred})
        checks.append({'dimension':d,'variant':v,'encoder_seed':s,'neural_replay':'exact','ridge_refit':'exact','three_mlp_replays':'exact'})
    references=historical_references(val);groups=dict(references)
    cohorts={'inclusive':np.ones(len(val.y_raw),bool),'training_present':val.training_present_cohort,'no_training_history':~val.training_present_cohort}
    metrics=pd.read_csv(output/'metrics.csv',float_precision='round_trip')
    for fit in fits:
        groups.setdefault(group_key(fit['dimension'],fit['variant'],fit['probe']),[]).append(fit['prediction'])
        selected_scores=scores[(scores.dimension==fit['dimension'])&(scores.variant==fit['variant'])&(scores.encoder_seed==fit['encoder_seed'])&
                               (scores.probe==fit['probe'])&(scores.probe_seed==fit['probe_seed'])]
        actual=(independent_errors(val.y_raw,fit['prediction'],val.athlete_id,'MAE').mean(0)/scaler.wellness_scale).mean()
        require(len(selected_scores)==1 and abs(actual-selected_scores.primary_mae.iloc[0])<1e-12,'Independent fit score mismatch')
        subset=metrics[(metrics.dimension==fit['dimension'])&(metrics.variant==fit['variant'])&(metrics.encoder_seed==fit['encoder_seed'])&
                       (metrics.probe==fit['probe'])&(metrics.probe_seed==fit['probe_seed'])]
        for cohort,take in cohorts.items():
            rows=subset[subset.cohort==cohort].set_index('variable').loc[VARIABLES+['ALL']]
            for metric in ('MAE','RMSE'):
                raw_equal=independent_errors(val.y_raw[take],fit['prediction'][take],val.athlete_id[take],metric).mean(0)
                err=fit['prediction'][take]-val.y_raw[take]
                raw_sample=np.abs(err).mean(0) if metric=='MAE' else np.sqrt((err**2).mean(0))
                for kind,raw in [('equal_athlete',raw_equal),('sample',raw_sample)]:
                    require(np.allclose(rows[f'{kind}_{metric}_raw'].to_numpy()[:7],raw,rtol=0,atol=1e-12),'Raw metric mismatch')
                    standardized=np.r_[raw/scaler.wellness_scale,(raw/scaler.wellness_scale).mean()]
                    require(np.allclose(rows[f'{kind}_{metric}_std'],standardized,rtol=0,atol=1e-12),'Standardized metric mismatch')
    comparisons=pd.read_csv(output/'paired_comparisons.csv',float_precision='round_trip')
    for (model,reference,cohort,metric),saved in comparisons.groupby(['model','reference','cohort','metric']):
        take=cohorts[cohort]
        a=np.mean([independent_errors(val.y_raw[take],p[take],val.athlete_id[take],metric) for p in groups[model]],axis=0)
        b=np.mean([independent_errors(val.y_raw[take],p[take],val.athlete_id[take],metric) for p in groups[reference]],axis=0)
        a=np.column_stack([a,(a/scaler.wellness_scale).mean(1)]);b=np.column_stack([b,(b/scaler.wellness_scale).mean(1)])
        draws=np.random.default_rng(1729).integers(0,len(a),size=(1000,len(a)));aa,bb=a[draws].mean(1),b[draws].mean(1)
        expected={'model_error':a.mean(0),'reference_error':b.mean(0),'delta':(a-b).mean(0),
                  'relative_improvement':1-a.mean(0)/b.mean(0),'delta_ci_low':np.quantile(aa-bb,.025,axis=0),
                  'delta_ci_high':np.quantile(aa-bb,.975,axis=0),'gain_ci_low':np.quantile(1-aa/bb,.025,axis=0),
                  'gain_ci_high':np.quantile(1-aa/bb,.975,axis=0)}
        saved=saved.set_index('variable').loc[VARIABLES+['ALL']]
        for field,values in expected.items():require(np.allclose(saved[field],values,rtol=0,atol=1e-12),'Independent comparison mismatch: '+field)
    check_identities(registry);check_identities(provenance['sources'])
    report={'status':'passed','jepa_fits':12,'mlp_fits':36,'checks':checks,'input_hashes_verified_unchanged':len(registry),
        'metrics_and_intervals':'independently recomputed with pandas athlete grouping','consumed_test_accessed':False,'access_guard':access}
    return report,scores,comparisons,records


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--finalize',action='store_true');args=parser.parse_args()
    report,scores,comparisons,records=verify(args.output)
    path=args.output/('verification_report.json' if args.finalize else 'independent_checks.json')
    require(not path.exists(),'Refuse overwrite of verification evidence')
    write_json(path,report)
    if args.finalize:
        review=json.loads((args.output/'diagnostic_review.json').read_text())
        require(review['identity_parity_replay_passed'] is True,'Diagnostic review must acknowledge verification')
        promotion=promotion_rule(comparisons,scores,review)
        write_json(args.output/'promotion.json',promotion);write_report(args.output,scores,comparisons,promotion,records)
        hashes={str(p.relative_to(args.output)):sha256(p) for p in sorted(args.output.rglob('*')) if p.is_file() and p.name!='artifact_hashes.json'}
        write_json(args.output/'artifact_hashes.json',hashes)
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
