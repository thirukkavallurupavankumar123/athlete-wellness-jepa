"""Frozen primary gates and paired development reporting."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from synth_v0.calendar_metrics import level_metrics
from synth_v1.stage2.evaluation import paired_comparison
from .config import VARIABLES,EXPERIMENT
from .artifacts import require,write_json

def key(condition,variant,probe):return f'{condition}/{variant}/{probe}'

def gates(comparisons,scores,representation_rows,review=None):
    cfg=EXPERIMENT['gates'];rows=pd.DataFrame(representation_rows)
    selected=rows[(rows.variant=='both')&(rows.split=='validation')&(rows.latent=='prediction')]
    a=selected[selected.condition=='covariance'].set_index('encoder_seed').sort_index()
    b=selected[selected.condition=='reference'].set_index('encoder_seed').sort_index()
    require(a.index.tolist()==b.index.tolist()==[0,1,2],'Representation gate matrix differs')
    rank=a.centered_effective_rank/b.centered_effective_rank
    cov=a.covariance_mse_sample_scaled/b.covariance_mse_sample_scaled
    trace=float(a.normalized_covariance_trace_population.mean()/b.normalized_covariance_trace_population.mean())
    representation={'mean_rank_ratio_at_least_1_20':bool(rank.mean()>=cfg['rank_ratio_min']),
        'mean_covariance_ratio_at_most_0_80':bool(cov.mean()<=cfg['covariance_ratio_max']),
        'every_seed_rank_increases':bool((rank>1).all()),'every_seed_covariance_decreases':bool((cov<1).all()),
        'ratio_of_mean_normalized_traces_at_least_0_95':bool(trace>=cfg['mean_trace_ratio_min'])}
    details={'rank_ratios':rank.to_dict(),'covariance_ratios':cov.to_dict(),'mean_rank_ratio':float(rank.mean()),
        'mean_covariance_ratio':float(cov.mean()),'ratio_of_mean_normalized_traces':trace}
    preservation={};promotion={}
    for probe in ('ridge','mlp'):
        c=comparisons[(comparisons.model==key('covariance','both',probe))&(comparisons.reference==key('reference','both',probe))&
            (comparisons.cohort=='inclusive')&(comparisons.metric=='MAE')]
        overall=c[c.variable=='ALL'].iloc[0]
        f=scores[(scores.variant=='both')&(scores.probe==probe)].groupby(['condition','encoder_seed']).primary_mae.mean().unstack('condition')
        delta=f.covariance-f.reference
        preservation[f'{probe}_ci_upper_le_0_002']=bool(overall.delta_ci_high<=cfg['preservation_margin'])
        preservation[f'{probe}_every_encoder_delta_le_0_002']=bool((delta<=cfg['preservation_margin']).all())
        preservation[f'{probe}_no_variable_over_5_percent_worse']=bool((c[c.variable!='ALL'].relative_improvement>=-cfg['max_variable_deterioration']).all())
        details[probe]={'delta':float(overall.delta),'relative_improvement':float(overall.relative_improvement),
            'ci':[float(overall.delta_ci_low),float(overall.delta_ci_high)],'encoder_seed_deltas':delta.to_dict()}
        if probe=='ridge':
            promotion.update(ridge_delta_le_minus_0_005=bool(overall.delta<=-cfg['ridge_promotion_margin']),
                ridge_interval_below_zero=bool(overall.delta_ci_high<0),every_ridge_seed_favorable=bool((delta<0).all()))
        else:promotion['mean_mlp_not_worse']=bool(overall.delta<=0)
    p=scores[(scores.variant=='both')&(scores.probe=='mlp')].groupby(['condition','probe_seed']).primary_mae.mean().unstack('condition')
    probe_delta=p.covariance-p.reference
    preservation['every_probe_seed_aggregate_le_0_002']=bool((probe_delta<=cfg['preservation_margin']).all())
    details['probe_seed_deltas']=probe_delta.to_dict()
    numerical_representation=all(representation.values())
    review=review or {}
    representation['no_nonfinite_collapse_or_unresolved_instability']=review.get('no_unresolved_instability') is True
    promotion.update(representation_gate_passed=all(representation.values()),forecast_preservation_gate_passed=all(preservation.values()),
        identity_replay_passed=review.get('identity_replay_passed') is True,budget_and_parameters_unchanged=review.get('budget_and_parameters_unchanged') is True)
    return {'development_only':True,'representation_numeric_gate_passed':numerical_representation,
        'representation_gate_passed':all(representation.values()),'forecast_preservation_gate_passed':all(preservation.values()),
        'reference_promotion_gate_passed':all(promotion.values()),'diagnostic_review_complete':bool(review),
        'representation_checks':representation,'preservation_checks':preservation,'promotion_checks':promotion,'details':details}

def evaluate(out,windows,scaler,fits):
    tables=[];scores=[];groups={}
    cohorts={'inclusive':np.ones(len(windows.y_raw),bool),'training_present':windows.training_present_cohort,'no_training_history':~windows.training_present_cohort}
    for fit in fits:
        identity={k:v for k,v in fit.items() if k!='prediction'}
        groups.setdefault(key(fit['condition'],fit['variant'],fit['probe']),[]).append(fit['prediction'])
        for cohort,take in cohorts.items():
            # The final argument only supports unused reference-skill columns.
            table=level_metrics(windows.y_raw[take],fit['prediction'][take],windows.athlete_id[take],scaler.wellness_scale,windows.y_raw[take])
            table=table[[c for c in table.columns if not c.endswith('_skill')]]
            for name,value in identity.items():table[name]=value
            table['cohort']=cohort;tables.append(table)
            if cohort=='inclusive':scores.append({**identity,'primary_mae':float(table[table.variable=='ALL'].equal_athlete_MAE_std.iloc[0])})
    metrics=pd.concat(tables,ignore_index=True);score=pd.DataFrame(scores)
    metrics.to_csv(out/'metrics.csv',index=False);score.to_csv(out/'fit_scores.csv',index=False)
    endpoints=['equal_athlete_MAE_std','equal_athlete_RMSE_std','sample_MAE_std','sample_RMSE_std']
    encoder=metrics[metrics.variable=='ALL'].groupby(['condition','variant','probe','cohort','encoder_seed'])[endpoints].mean()
    encoder.to_csv(out/'encoder_seed_metrics.csv')
    summary=encoder.groupby(['condition','variant','probe','cohort']).agg(['mean','std']);summary.columns=['_'.join(c) for c in summary.columns]
    summary.reset_index().to_csv(out/'seed_summary.csv',index=False)
    pairs=[]
    for variant in ('both','wellness_only'):
        for probe in ('ridge','mlp'):pairs.append((key('covariance',variant,probe),key('reference',variant,probe)))
        for condition in ('reference','covariance'):pairs.append((key(condition,variant,'mlp'),key(condition,variant,'ridge')))
    for condition in ('reference','covariance'):
        for probe in ('ridge','mlp'):pairs.append((key(condition,'both',probe),key(condition,'wellness_only',probe)))
    comparisons=[]
    for cohort,take in cohorts.items():
        for model,reference in pairs:
            rows=paired_comparison(windows.y_raw[take],[p[take] for p in groups[model]],[p[take] for p in groups[reference]],windows.athlete_id[take],scaler.wellness_scale)
            comparisons.extend({**r,'model':model,'reference':reference,'cohort':cohort} for r in rows)
    comparisons=pd.DataFrame(comparisons);comparisons.to_csv(out/'paired_comparisons.csv',index=False)
    representations=json.loads((out/'representation_diagnostics.json').read_text())
    decision=gates(comparisons,score,representations);write_json(out/'gates.json',decision)
    return score,comparisons,decision

def write_report(out,decision):
    comparisons=pd.read_csv(out/'paired_comparisons.csv');scores=pd.read_csv(out/'fit_scores.csv')
    summary=pd.read_csv(out/'seed_summary.csv');records=json.loads((out/'checkpoint_manifest.json').read_text())
    rows=['# SYNTH Stage-3A covariance study','',
        'Development-only loss-regularization experiment: exact frozen Stage-2 64D reference versus new models with prediction-only covariance coefficient 0.01. No architecture, data, probe-policy or training-budget change. Six new encoders and18 new MLP fits; no reference retraining.','',
        '## Approved gates','',
        f"- Representation gate passed: **{decision['representation_gate_passed']}**",
        f"- Forecast-preservation gate passed: **{decision['forecast_preservation_gate_passed']}**",
        f"- Reference-promotion gate passed: **{decision['reference_promotion_gate_passed']}**",
        f"- Diagnostic review complete: {decision['diagnostic_review_complete']}",'',
        'These are frozen development decision rules, not scientific confirmation. All individual checks and continuous quantities are in gates.json. Stage2 remains frozen; no follow-on experiment is authorized.','',
        '## Main forecasting contrasts','',
        '| Variant | Probe | Reference MAE | Covariance MAE | Delta | Paired95% interval |','|---|---|---:|---:|---:|---|']
    primary=comparisons[(comparisons.cohort=='inclusive')&(comparisons.metric=='MAE')&(comparisons.variable=='ALL')&comparisons.model.str.startswith('covariance/')&comparisons.reference.str.startswith('reference/')]
    for _,r in primary.iterrows():rows.append(f"| {r.model.split('/')[1]} | {r.model.split('/')[2]} | {r.reference_error:.6f} | {r.model_error:.6f} | {r.delta:.6f} | [{r.delta_ci_low:.6f}, {r.delta_ci_high:.6f}] |")
    rows+=['','## Every encoder selection','', '| Variant | Seed | Selected / run epochs | Ridge MAE | Steps run | Fit seconds |','|---|---:|---:|---:|---:|---:|']
    for r in records:rows.append(f"| {r['variant']} | {r['seed']} | {r['best_epoch']} / {r['epochs_run']} | {r['validation_primary_MAE']:.6f} | {r['optimizer_steps_run']} | {r['elapsed_seconds']:.2f} |")
    rows+=['','## Every forecast fit','', '| Condition | Variant | Encoder seed | Probe | Probe seed | MAE |','|---|---|---:|---|---:|---:|']
    for _,r in scores.iterrows():rows.append(f'| {r.condition} | {r.variant} | {r.encoder_seed} | {r.probe} | {r.probe_seed} | {r.primary_mae:.6f} |')
    rows+=['','## Encoder-seed mean and sample SD','', '| Condition | Variant | Probe | MAE mean ± SD | RMSE mean ± SD |','|---|---|---|---:|---:|']
    for _,r in summary[summary.cohort=='inclusive'].iterrows():rows.append(f'| {r.condition} | {r.variant} | {r.probe} | {r.equal_athlete_MAE_std_mean:.6f} ± {r.equal_athlete_MAE_std_std:.6f} | {r.equal_athlete_RMSE_std_mean:.6f} ± {r.equal_athlete_RMSE_std_std:.6f} |')
    rows+=['','## Evidence and limits','',
        '- metrics.csv contains raw/std MAE/RMSE, both athlete/sample weighting, each variable and all three cohorts. seed_summary.csv averages MLP probe errors within encoder before seed SD.',
        '- paired_comparisons.csv contains capacity-treatment, probe and modality contrasts with1000 whole-athlete paired draws, seed1729. Seeds are not athlete observations; forecasts are not ensembled.',
        '- representation_diagnostics.json/csv records full-split float64 statistics for each selected checkpoint and matched keys. The new sample-covariance statistic is sqrt64-scaled, correction1. Historical spectral diagnostics retain correction0.',
        '- latent_diagnostics.csv and per-encoder training_history.csv retain learning curves, losses, norms, spectra, epochs and steps. audit_manifest.json pins model-state-only evaluation snapshots.',
        '- gradient_diagnostics.csv is first128 training rows, isolated model, eval/dropout-disabled, no optimizer or EMA updates; not actual stochastic training-gradient decomposition.',
        '- The same already exposed validation period selects Ridge alphas, encoders and MLP epochs. Intervals condition on those selections and fixed fits; shared team/calendar dependence is not fully covered.',
        '- Redundancy was not proven to cause error. Larger effective rank is not inherently useful. Failure at0.01 does not establish failure of all covariance regularization.',
        '- No consumed final-test access, no new held-out evidence, no larger budget, no coefficient search. Fresh-data acquisition remains separate planning.',
        '', '## Stop','', 'Review these results before any further experiment. Do not automatically alter lambda, extend training or begin Stage3B.']
    (out/'STAGE3A_REPORT.md').write_text('\n'.join(rows)+'\n',encoding='utf8')
