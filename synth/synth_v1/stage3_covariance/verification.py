"""Independent artifact reconstruction, then a separate no-refit finalization."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from synth_v1.stage2.data import load_development
from .config import REFERENCE,VARIABLES,read_config
from .artifacts import (verify_identities,source_hashes,check_identities,install_access_guard,validate_output,
    require,write_json,sha256)
from .replay import replay_encoder
from .evaluation import key,gates,write_report

def athlete_errors(truth,prediction,ids,metric):
    e=prediction-truth
    values=pd.DataFrame(np.abs(e) if metric=='MAE' else e**2).groupby(np.asarray(ids,str),sort=True).mean().to_numpy()
    return values if metric=='MAE' else np.sqrt(values)

def verify(out,identities,sources):
    require(not (out/'verification_report.json').exists(),'Refuse repeated verification/refits')
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    data,scaler=load_development();val,vm=data['validation'];fits=[]
    records=json.loads((out/'checkpoint_manifest.json').read_text())
    expected={(v,s) for v in ('both','wellness_only') for s in (0,1,2)}
    require(len(records)==6 and {(r['variant'],r['seed']) for r in records}==expected,'Encoder matrix differs')
    reference=[r for r in json.loads((REFERENCE/'checkpoint_manifest.json').read_text()) if r['dimension']==64]
    for condition,base,items in [('reference',REFERENCE,reference),('covariance',out,records)]:
        for record in items:
            fits.extend(replay_encoder(base,record,data,scaler,condition,refit=condition=='covariance'))
    metrics=pd.read_csv(out/'metrics.csv',float_precision='round_trip');scores=pd.read_csv(out/'fit_scores.csv',float_precision='round_trip')
    require(len(scores)==48 and not scores.duplicated(['condition','variant','encoder_seed','probe','probe_seed']).any(),'Forecast fit matrix differs')
    groups={};cohorts={'inclusive':np.ones(len(val.y_raw),bool),'training_present':val.training_present_cohort,'no_training_history':~val.training_present_cohort}
    for f in fits:
        groups.setdefault(key(f['condition'],f['variant'],f['probe']),[]).append(f['prediction'])
        take=np.ones(len(metrics),bool);score_take=np.ones(len(scores),bool)
        for field in ('condition','variant','encoder_seed','probe','probe_seed'):
            take &= metrics[field]==f[field];score_take &= scores[field]==f[field]
        require(score_take.sum()==1,'Duplicate score')
        actual=(athlete_errors(val.y_raw,f['prediction'],val.athlete_id,'MAE').mean(0)/scaler.wellness_scale).mean()
        require(abs(actual-scores[score_take].primary_mae.iloc[0])<1e-12,'Independent score differs')
        for cohort,mask in cohorts.items():
            rows=metrics[take&(metrics.cohort==cohort)].set_index('variable').loc[VARIABLES+['ALL']]
            for metric in ('MAE','RMSE'):
                equal=athlete_errors(val.y_raw[mask],f['prediction'][mask],val.athlete_id[mask],metric).mean(0)
                error=f['prediction'][mask]-val.y_raw[mask]
                sample=np.abs(error).mean(0) if metric=='MAE' else np.sqrt(np.square(error).mean(0))
                for kind,raw in [('equal_athlete',equal),('sample',sample)]:
                    require(np.allclose(rows[f'{kind}_{metric}_raw'].to_numpy()[:7],raw,rtol=0,atol=1e-12),'Independent raw metric differs')
                    std=raw/scaler.wellness_scale
                    require(np.allclose(rows[f'{kind}_{metric}_std'],np.r_[std,std.mean()],rtol=0,atol=1e-12),'Independent std metric differs')
    comparisons=pd.read_csv(out/'paired_comparisons.csv',float_precision='round_trip')
    for (model,reference,cohort,metric),saved in comparisons.groupby(['model','reference','cohort','metric']):
        mask=cohorts[cohort]
        a=np.mean([athlete_errors(val.y_raw[mask],p[mask],val.athlete_id[mask],metric) for p in groups[model]],axis=0)
        b=np.mean([athlete_errors(val.y_raw[mask],p[mask],val.athlete_id[mask],metric) for p in groups[reference]],axis=0)
        a=np.column_stack([a,(a/scaler.wellness_scale).mean(1)]);b=np.column_stack([b,(b/scaler.wellness_scale).mean(1)])
        draws=np.random.default_rng(1729).integers(0,len(a),size=(1000,len(a)));aa,bb=a[draws].mean(1),b[draws].mean(1)
        expected_values={'model_error':a.mean(0),'reference_error':b.mean(0),'delta':(a-b).mean(0),'relative_improvement':1-a.mean(0)/b.mean(0),
            'delta_ci_low':np.quantile(aa-bb,.025,axis=0),'delta_ci_high':np.quantile(aa-bb,.975,axis=0),
            'gain_ci_low':np.quantile(1-aa/bb,.025,axis=0),'gain_ci_high':np.quantile(1-aa/bb,.975,axis=0)}
        saved=saved.set_index('variable').loc[VARIABLES+['ALL']]
        for field,value in expected_values.items():require(np.allclose(saved[field],value,rtol=0,atol=1e-12),'Independent interval differs: '+field)
    # Independently derive summary from per-fit metrics, with equal probe contribution.
    summary=pd.read_csv(out/'seed_summary.csv',float_precision='round_trip')
    for _,row in summary.iterrows():
        subset=metrics[(metrics.condition==row.condition)&(metrics.variant==row.variant)&(metrics.probe==row.probe)&(metrics.cohort==row.cohort)&(metrics.variable=='ALL')]
        for endpoint in ('equal_athlete_MAE_std','equal_athlete_RMSE_std','sample_MAE_std','sample_RMSE_std'):
            values=np.array([subset[subset.encoder_seed==seed][endpoint].mean() for seed in (0,1,2)])
            require(abs(values.mean()-row[endpoint+'_mean'])<1e-12 and abs(values.std(ddof=1)-row[endpoint+'_std'])<1e-12,'Seed summary differs')
    rows=json.loads((out/'representation_diagnostics.json').read_text());require(len(rows)==72,'Representation matrix differs')
    for row in rows:
        base=REFERENCE if row['condition']=='reference' else out
        directory=(base/'d64' if row['condition']=='reference' else base)/row['variant']/f"encoder_seed_{row['encoder_seed']}"
        with np.load(directory/f"representations_{row['split']}.npz",allow_pickle=False) as saved:x=saved[row['latent']].astype(float)
        q=x/np.maximum(np.sqrt(np.square(x).sum(1,keepdims=True)),1e-12)
        normalized_cov=np.cov(q,rowvar=False,ddof=0);raw_cov=np.cov(x,rowvar=False,ddof=0)
        def spectrum_rank(c):
            spectrum=np.maximum(np.linalg.eigvalsh(c),0)[::-1];p=spectrum[spectrum>0]/spectrum.sum()
            return spectrum,float(np.exp(-np.sum(p*np.log(p))))
        spectrum,rank=spectrum_rank(normalized_cov);raw_spectrum,raw_rank=spectrum_rank(raw_cov)
        c=np.cov(8*q,rowvar=False,ddof=1);mse=np.mean([c[i,j]**2 for i in range(64) for j in range(64) if i!=j])
        expected_values={'covariance_eigenvalues':spectrum,'raw_covariance_eigenvalues':raw_spectrum,'centered_effective_rank':rank,
            'raw_centered_effective_rank':raw_rank,'effective_rank_fraction':rank/64,'covariance_mse_sample_scaled':mse,
            'covariance_rms_sample_scaled':np.sqrt(mse),'normalized_covariance_trace_population':np.trace(normalized_cov),
            'scaled_covariance_trace_sample':np.trace(c),'raw_coordinate_std':x.std(0),'normalized_coordinate_std':q.std(0),
            'mean_l2_norm':np.linalg.norm(x,axis=1).mean(),'normalized_mean_std_ratio':q.std(0).mean()*8,
            'mean_pairwise_cosine':np.clip((np.square(q.sum(0)).sum()-np.square(q).sum())/(len(q)*(len(q)-1)),-1,1)}
        for field,value in expected_values.items():require(np.allclose(row[field],value,rtol=0,atol=1e-11),'Independent representation statistic differs: '+field)
        require(rank>0 and not row['constant_screen'],'Collapsed representation')
    snapshot_records=json.loads((out/'audit_manifest.json').read_text())
    gradients=pd.read_csv(out/'gradient_diagnostics.csv',float_precision='round_trip')
    require(len(gradients)==len(snapshot_records)==sum(r['evaluations_run'] for r in records),'Gradient/audit count differs')
    require(np.isfinite(gradients[['base_gradient_norm','weighted_covariance_gradient_norm','base_loss','raw_covariance_loss','weighted_covariance_loss']]).all().all(),'Nonfinite offline gradients')
    for audit in snapshot_records:require(sha256(out/audit['path'])==audit['sha256'],'Audit state hash changed')
    jepa_steps=0;mlp_steps=0
    for record in records:
        directory=out/record['directory'];h=pd.read_csv(directory/'training_history.csv')
        jepa_steps+=record['optimizer_steps_run']
        for batches in h.actual_batch_sizes:require(json.loads(batches)==[128]*91+[127],'Minibatch contract differs')
        loss_cols=['training_alignment','training_prediction_variance','training_online_future_variance','training_covariance','training_weighted_covariance','training_total','maximum_preclip_grad_norm']
        require(np.isfinite(h[loss_cols]).all().all(),'Nonfinite training diagnostics')
        # Float32 addition precedes epoch aggregation, so this identity uses a rounding bound.
        expected_total=h.training_alignment+h.training_prediction_variance+h.training_online_future_variance+h.training_weighted_covariance
        require(np.allclose(h.training_total,expected_total,rtol=0,atol=1e-7),'Total objective components differ')
        for seed in (0,1,2):
            mh=pd.read_csv(directory/f'probe_seed_{seed}/history.csv');mlp_steps+=len(mh)*92
    require(jepa_steps<=55200 and mlp_steps<=165600,'Approved optimization budget exceeded')
    require(all(g['covariance_correction']==1 and g['covariance_scale']==8. for g in rows),'Diagnostic covariance convention differs')
    # Verify the stored gate calculation before any manual stability assessment.
    require(json.loads(json.dumps(gates(comparisons,scores,rows)))==json.loads((out/'gates.json').read_text()),'Stored numerical gates differ')
    check_identities(identities);check_identities(sources)
    evidence={str(p.relative_to(out)):sha256(p) for p in sorted(out.rglob('*')) if p.is_file()}
    return {'status':'passed','reference_neural_replays':6,'treatment_neural_replays':6,'mlp_replays':36,
        'new_selected_ridge_refits':6,'preflight_reference_ridge_refits':6,'protected_files_unchanged':len(identities),
        'independent_metrics_intervals_summaries':'passed','independent_representation_statistics':72,
        'jepa_optimizer_steps':jepa_steps,'mlp_optimizer_steps':mlp_steps,'parameters_unchanged':True,
        'consumed_test_accessed':False,'verified_artifact_hashes':evidence}

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True);parser.add_argument('--finalize',action='store_true');args=parser.parse_args()
    out=validate_output(args.output,new=False);read_config();identities=verify_identities();sources=source_hashes()
    require(sources==json.loads((out/'provenance.json').read_text())['sources'],'Stage-3A source changed')
    access=install_access_guard(identities,sources,out)
    if not args.finalize:
        report=verify(out,identities,sources);report['access_guard']=access
        write_json(out/'verification_report.json',report)
        print(json.dumps({k:v for k,v in report.items() if k!='verified_artifact_hashes'},indent=2))
    else:
        require(not (out/'artifact_hashes.json').exists(),'Refuse repeated finalization')
        report=json.loads((out/'verification_report.json').read_text());require(report['status']=='passed','Verification not passed')
        for name,digest in report['verified_artifact_hashes'].items():require(sha256(out/name)==digest,'Verified artifact changed before finalization: '+name)
        review=json.loads((out/'diagnostic_review.json').read_text())
        require(review.get('identity_replay_passed') is True and review.get('budget_and_parameters_unchanged') is True,'Review must acknowledge verified identities/budget')
        decision=gates(pd.read_csv(out/'paired_comparisons.csv',float_precision='round_trip'),pd.read_csv(out/'fit_scores.csv',float_precision='round_trip'),
            json.loads((out/'representation_diagnostics.json').read_text()),review)
        write_json(out/'gates.json',decision);write_report(out,decision)
        findings=out/'REVIEW_FINDINGS.md'
        if findings.exists():
            with (out/'STAGE3A_REPORT.md').open('a',encoding='utf8') as f:f.write('\n'+findings.read_text(encoding='utf8'))
        check_identities(identities);check_identities(sources)
        write_json(out/'artifact_hashes.json',{str(p.relative_to(out)):sha256(p) for p in sorted(out.rglob('*')) if p.is_file() and p.name!='artifact_hashes.json'})
        print(json.dumps(decision,indent=2))

if __name__=='__main__':main()
