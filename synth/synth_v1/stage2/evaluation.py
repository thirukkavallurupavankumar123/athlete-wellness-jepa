"""Prespecified matched development comparisons; errors are averaged, not forecasts."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from synth_v0.calendar_metrics import level_metrics, athlete_errors
from .config import WORKSPACE,VARIABLES,MATRIX
from .artifacts import require,write_json


def align_forecasts(frame, windows):
    require(len(frame)==len(windows.window_id) and not frame.window_id.duplicated().any(),'Comparator key count mismatch')
    frame=frame.set_index('window_id').loc[windows.window_id].reset_index()
    require(np.array_equal(frame.athlete_id.to_numpy(str),windows.athlete_id),'Comparator athlete mismatch')
    require(np.array_equal(pd.to_datetime(frame.target_date).to_numpy('datetime64[D]'),windows.target_date),'Comparator date mismatch')
    truth=frame[['truth_'+v for v in VARIABLES]].to_numpy(float)
    require(np.allclose(truth,windows.y_raw,rtol=0,atol=1e-12),'Comparator truth mismatch')
    prediction=frame[['prediction_'+v for v in VARIABLES]].to_numpy(float)
    require(np.isfinite(prediction).all(),'Nonfinite reference')
    return prediction


def historical_references(windows):
    root=WORKSPACE/'analysis'; refs={}
    baseline=pd.read_csv(root/'baselines_h7/validation_predictions.csv',float_precision='round_trip')
    for name in ('persistence','rolling_mean_7d'):
        refs[name]=[align_forecasts(baseline[baseline.model==name],windows)]
    for folder,names in [('supervised_gru_h7',['both','wellness_only']),
                         ('supervised_attention_h7',['attention_both','attention_wellness_only','concat_both','concat_wellness_only'])]:
        frame=pd.read_csv(root/folder/'predictions_validation.csv',float_precision='round_trip')
        for name in names:
            key='historical_'+('gru_'+name if folder=='supervised_gru_h7' else name)
            refs[key]=[align_forecasts(frame[(frame.variant==name)&(frame.seed==seed)],windows) for seed in (0,1,2)]
    return refs


def group_key(dimension,variant,probe):
    return f'd{dimension}_{variant}_{probe}'


def paired_comparison(truth,models,references,ids,scale,replicates=1000,seed=1729):
    require(bool(models) and bool(references),'Empty comparison')
    rows=[]
    for metric,index in [('MAE',1),('RMSE',2)]:
        m=np.mean([athlete_errors(truth,p,ids)[index] for p in models],axis=0)
        r=np.mean([athlete_errors(truth,p,ids)[index] for p in references],axis=0)
        m=np.column_stack([m,(m/scale).mean(1)]);r=np.column_stack([r,(r/scale).mean(1)])
        draws=np.random.default_rng(seed).integers(0,len(m),size=(replicates,len(m)))
        bm,br=m[draws].mean(1),r[draws].mean(1)
        delta=bm-br;gain=1-bm/br
        for i,v in enumerate(VARIABLES+['ALL']):
            rows.append({'metric':metric,'variable':v,'athletes':len(m),'model_error':float(m[:,i].mean()),
                'reference_error':float(r[:,i].mean()),'delta':float((m-r)[:,i].mean()),
                'relative_improvement':float(1-m[:,i].mean()/r[:,i].mean()),
                'delta_ci_low':float(np.quantile(delta[:,i],.025)),'delta_ci_high':float(np.quantile(delta[:,i],.975)),
                'gain_ci_low':float(np.quantile(gain[:,i],.025)),'gain_ci_high':float(np.quantile(gain[:,i],.975)),
                'model_fits':len(models),'reference_fits':len(references),'replicates':replicates,'bootstrap_seed':seed})
    return rows


def promotion_rule(comparisons,fit_scores,diagnostic_review=None):
    primary=comparisons[(comparisons.cohort=='inclusive')&(comparisons.metric=='MAE')]
    checks={};details={}
    for probe in ('ridge','mlp'):
        model,ref=group_key(64,'both',probe),group_key(16,'both',probe)
        c=primary[(primary.model==model)&(primary.reference==ref)]
        overall=c[c.variable=='ALL'].iloc[0]
        f=fit_scores[(fit_scores.variant=='both')&(fit_scores.probe==probe)]
        seed=f.groupby(['dimension','encoder_seed']).primary_mae.mean().unstack('dimension')
        checks[probe+'_absolute_improvement_at_least_0_010']=bool(-overall.delta >= .010)
        checks[probe+'_all_encoder_seeds_improve']=bool((seed[64]<seed[16]).all())
        checks[probe+'_paired_ci_below_zero']=bool(overall.delta_ci_high<0)
        checks[probe+'_no_variable_over_5_percent_worse']=bool((c[c.variable!='ALL'].relative_improvement>=-.05).all())
        details[probe]={'delta_64_minus_16':float(overall.delta),'relative_improvement':float(overall.relative_improvement),
                        'delta_ci':[float(overall.delta_ci_low),float(overall.delta_ci_high)],
                        'encoder_seed_deltas':{str(i):float(row[64]-row[16]) for i,row in seed.iterrows()}}
    f=fit_scores[(fit_scores.variant=='both')&(fit_scores.probe=='mlp')]
    p=f.groupby(['dimension','probe_seed']).primary_mae.mean().unstack('dimension')
    checks['all_mlp_probe_seed_aggregate_contrasts_improve']=bool((p[64]<p[16]).all())
    details['probe_seed_deltas']={str(i):float(row[64]-row[16]) for i,row in p.iterrows()}
    numerical=all(checks.values())
    review=diagnostic_review or {}
    checks['diagnostics_reviewed_without_unresolved_instability']=review.get('no_unresolved_instability') is True
    checks['identity_parity_and_replay_passed']=review.get('identity_parity_replay_passed') is True
    return {'primary_variant':'both','development_only':True,'checks':checks,'details':details,
            'numerical_heuristic_passed':numerical,'promotion_passed':all(checks.values()),
            'diagnostic_review_complete':bool(diagnostic_review),
            'meaning':'Development promotion heuristic only; not scientific or clinical success or held-out generalization.'}


def evaluate(output,windows,scaler,fits,references,diagnostic_review=None):
    output=Path(output);groups=dict(references);tables=[];scores=[]
    cohorts={'inclusive':np.ones(len(windows.y_raw),bool),'training_present':windows.training_present_cohort,
             'no_training_history':~windows.training_present_cohort}
    for fit in fits:
        key=group_key(fit['dimension'],fit['variant'],fit['probe'])
        groups.setdefault(key,[]).append(fit['prediction'])
        identity={k:v for k,v in fit.items() if k!='prediction'}
        for cohort,take in cohorts.items():
            table=level_metrics(windows.y_raw[take],fit['prediction'][take],windows.athlete_id[take],scaler.wellness_scale,references['persistence'][0][take])
            for name,value in identity.items():table[name]=value
            table['cohort']=cohort;tables.append(table)
            if cohort=='inclusive':
                scores.append({**identity,'primary_mae':float(table[table.variable=='ALL'].equal_athlete_MAE_std.iloc[0])})
    metrics=pd.concat(tables,ignore_index=True);score_frame=pd.DataFrame(scores)
    metrics.to_csv(output/'metrics.csv',index=False);score_frame.to_csv(output/'fit_scores.csv',index=False)
    endpoints=['equal_athlete_MAE_std','equal_athlete_RMSE_std','sample_MAE_std','sample_RMSE_std']
    encoder=metrics[metrics.variable=='ALL'].groupby(['dimension','variant','probe','cohort','encoder_seed'])[endpoints].mean()
    encoder.to_csv(output/'encoder_seed_metrics.csv')
    summary=encoder.groupby(['dimension','variant','probe','cohort']).agg(['mean','std'])
    summary.columns=['_'.join(c) for c in summary.columns];summary.reset_index().to_csv(output/'seed_summary.csv',index=False)
    pairs=[]
    for variant in ('both','wellness_only'):
        for probe in ('ridge','mlp'):pairs.append((group_key(64,variant,probe),group_key(16,variant,probe)))
        for d in (16,64):pairs.append((group_key(d,variant,'mlp'),group_key(d,variant,'ridge')))
    for d in (16,64):
        for probe in ('ridge','mlp'):pairs.append((group_key(d,'both',probe),group_key(d,'wellness_only',probe)))
    for d in (16,64):
        for variant in ('both','wellness_only'):
            for probe in ('ridge','mlp'):
                for ref in ['persistence','rolling_mean_7d','historical_gru_'+variant,'historical_concat_'+variant,'historical_attention_'+variant]:
                    pairs.append((group_key(d,variant,probe),ref))
    rows=[]
    for cohort,take in cohorts.items():
        for model,reference in pairs:
            for row in paired_comparison(windows.y_raw[take],[p[take] for p in groups[model]],
                [p[take] for p in groups[reference]],windows.athlete_id[take],scaler.wellness_scale):
                rows.append({'model':model,'reference':reference,'cohort':cohort,**row})
    comparisons=pd.DataFrame(rows);comparisons.to_csv(output/'paired_comparisons.csv',index=False)
    refrows=[]
    for name,predictions in references.items():
        values=[float((athlete_errors(windows.y_raw,p,windows.athlete_id)[1].mean(0)/scaler.wellness_scale).mean()) for p in predictions]
        refrows.append({'reference':name,'mean_mae':float(np.mean(values)),'seed_sample_sd':float(np.std(values,ddof=1)) if len(values)>1 else None,'fits':len(values)})
    write_json(output/'historical_comparators.json',refrows)
    promotion=promotion_rule(comparisons,score_frame,diagnostic_review);write_json(output/'promotion.json',promotion)
    return score_frame,comparisons,promotion


def write_report(output,score_frame,comparisons,promotion,jepa_records):
    output=Path(output)
    lines=['# SYNTH Stage-2 capacity-configuration experiment','',
        'Development-only comparison of newly trained matched 16D and 64D models. Ridge is primary; the fixed nonlinear MLP is secondary. Historical V0 and Stage 1 remain separate reference anchors.','',
        '| Variant | Probe | Matched 16D MAE | 64D MAE | Delta (64D − 16D) | Relative gain | Paired 95% delta interval |',
        '|---|---|---:|---:|---:|---:|---|']
    for variant in ('both','wellness_only'):
        for probe in ('ridge','mlp'):
            row=comparisons[(comparisons.model==group_key(64,variant,probe))&(comparisons.reference==group_key(16,variant,probe))&
                            (comparisons.cohort=='inclusive')&(comparisons.variable=='ALL')&(comparisons.metric=='MAE')].iloc[0]
            lines.append(f'| {variant} | {probe} | {row.reference_error:.6f} | {row.model_error:.6f} | {row.delta:+.6f} | {row.relative_improvement:.2%} | [{row.delta_ci_low:+.6f}, {row.delta_ci_high:+.6f}] |')
    lines+=['','## Approved development promotion heuristic','',f"**Passed: {promotion['promotion_passed']}**. Diagnostic review complete: {promotion['diagnostic_review_complete']}.",'']
    for name,value in promotion['checks'].items():lines.append(f'- {name}: {value}')
    lines+=['','The 0.010 absolute margin is a development decision heuristic, not a scientific success threshold. Continuous effects are shown even when it fails.','',
        '## Encoder selection and budget','', '| Dimension | Variant | Seed | Best / run epochs | Ridge MAE | Steps run |', '|---:|---|---:|---:|---:|---:|']
    for r in jepa_records:
        lines.append(f"| {r['dimension']} | {r['variant']} | {r['seed']} | {r['best_epoch']} / {r['epochs_run']} | {r['validation_primary_MAE']:.6f} | {r['optimizer_steps_run']} |")
    lines+=['','## Every fixed MLP fit','', '| Dimension | Variant | Encoder seed | Probe seed | Selected MLP epoch | MAE |','|---:|---|---:|---:|---:|---:|']
    for r in score_frame[score_frame.probe=='mlp'].itertuples():
        lines.append(f'| {r.dimension} | {r.variant} | {r.encoder_seed} | {r.probe_seed} | {r.selected_epoch} | {r.primary_mae:.6f} |')
    lines+=['','## Historical development comparators','', '| Comparator | Mean standardized MAE |','|---|---:|']
    for r in json.loads((output/'historical_comparators.json').read_text()):lines.append(f"| {r['reference']} | {r['mean_mae']:.6f} |")
    lines+=['','## Evidence files','',
        '- metrics.csv: per-fit, per-variable raw and standardized MAE/RMSE, including equal-athlete and sample-weighted metrics for all three cohorts.',
        '- seed_summary.csv and encoder_seed_metrics.csv: probe-averaged encoder results and mean ± sample SD across three encoder seeds.',
        '- paired_comparisons.csv: all prespecified capacity, probe, modality and historical comparisons, paired across whole athletes.',
        '- latent_diagnostics.csv: learning-time norms, raw/normalized variances, effective rank, rank/D, spectra and pairwise cosine; selected-checkpoint flags.',
        '- Per-encoder training_history.csv files: complete learning curves, loss components, validation points, selection events and optimizer steps.',
        '- preflight.json, provenance.json, verification_report.json and artifact_hashes.json: identity, parity, execution and independent verification evidence.','',
        '## Interpretation limits','',
        '- This compares a specified capacity configuration: encoders, head dimensions, attention and GRU change together. It does not isolate latent dimensionality.',
        '- 16D has 5,632 trainable plus 544 EMA parameters; 64D has 72,896 trainable plus 2,656 EMA parameters (12.94× online capacity). Secondary probes have 775 and 2,311 parameters respectively.',
        '- The same exposed validation period selects Ridge alphas, JEPA checkpoints and MLP epochs. Intervals condition on these selections and fixed fits; there is no new held-out evidence.',
        '- Whole-athlete bootstrap does not account for shared team/calendar shocks. Neural/probe seeds are not extra athlete samples.',
        '- Average individual-fit errors, never ensemble predictions or best-seed results. Historical 16D repeats are not additional independent seeds.',
        '- Both dimensions have the same 100-epoch cap and stopping policy; realized training budgets can differ. No budget extension is inferred from a weak result.',
        '- The consumed final test was not opened. Historical supervised comparators were not retrained. No Stage-3 or later architecture change was started.','',
        '## Stop for review','', 'Review the Stage-2 results before any Stage-3 work. No automatic follow-on experiment is authorized.','']
    (output/'STAGE2_REPORT.md').write_text('\n'.join(lines),encoding='utf8',newline='\n')
