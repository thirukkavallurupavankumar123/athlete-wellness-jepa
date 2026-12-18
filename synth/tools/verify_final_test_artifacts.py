"""Audit saved final predictions/metrics without any neural inference or fitting."""
from pathlib import Path
import argparse
import json
import sys
import numpy as np
import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from synth_v0.locked_test import ROOT_NAMES, ENDPOINTS, digest, verify_hashes, write_json
from synth_v0.soccermon import WELLNESS


def independent_errors(frame, scale):
    actual = frame[[f'actual_{v}' for v in WELLNESS]].to_numpy(float)
    predicted = frame[[f'prediction_{v}' for v in WELLNESS]].to_numpy(float)
    if not np.isfinite(actual).all() or not np.isfinite(predicted).all():
        raise ValueError('Nonfinite final forecasts or truth')
    error = predicted-actual
    mae = pd.DataFrame(np.abs(error)).groupby(frame.athlete_id.to_numpy()).mean().mean().to_numpy()
    rmse = np.sqrt(pd.DataFrame(error**2).groupby(frame.athlete_id.to_numpy()).mean()).mean().to_numpy()
    return {'equal_athlete_MAE_raw':mae,'equal_athlete_RMSE_raw':rmse,
            'sample_MAE_raw':np.abs(error).mean(0),'sample_RMSE_raw':np.sqrt((error**2).mean(0))}


def verify(analysis, out, repo):
    analysis,out,repo = Path(analysis).resolve(),Path(out).resolve(),Path(repo).resolve()
    proof = json.loads((out/'verification.json').read_text(encoding='utf-8'))
    protocol = json.loads((out/'final_protocol.json').read_text(encoding='utf-8'))
    if protocol['primary_model']!='attention_both' or protocol['training_performed'] or protocol['scalers_or_probes_refitted'] or protocol['selection_on_test']:
        raise ValueError('Frozen final protocol changed')
    verify_hashes(out,proof['artifact_sha256']); verify_hashes(repo,protocol['code_sha256'])
    if digest(analysis/'LOCKED_FINAL_TEST_H7.json')!=proof['global_run_lock_sha256']:
        raise ValueError('Global one-time marker changed')
    for name,previous in proof['prior_stage_evidence'].items():
        root = analysis/ROOT_NAMES[name]
        if digest(root/'verification.json')!=previous['verification_sha256']:
            raise ValueError('Prior verification provenance changed')
        verify_hashes(root,previous['artifact_sha256'])
    for cp in json.loads((out/'checkpoint_manifest.json').read_text(encoding='utf-8')):
        if digest(cp['path'])!=cp['sha256'] or not cp['validation_reload_reproduced']:
            raise ValueError('Selected checkpoint changed')
        if 'probe_path' in cp and digest(cp['probe_path'])!=cp['probe_sha256']:
            raise ValueError('Selected JEPA probe changed')
    manifest = pd.read_csv(out/'test_window_manifest.csv')
    original = pd.read_csv(analysis/'pipeline_h7/window_manifest.csv')
    expected = original.loc[original.split.eq('test')&original.cohort_inclusive].reset_index(drop=True)
    pd.testing.assert_frame_equal(manifest,expected)
    if len(manifest)!=1671 or not manifest.split.eq('test').all():
        raise ValueError('Locked final target count/split changed')
    day = pd.read_csv(analysis/'pipeline_h7/athlete_days.csv')
    actual = day.iloc[manifest.target_day_index.to_numpy()][WELLNESS].to_numpy(float)
    normalization = json.loads((out/'normalization.json').read_text(encoding='utf-8'))
    if digest(out/'normalization.json')!=protocol['normalization_sha256']:
        raise ValueError('Frozen scaler changed')
    scale = np.asarray([normalization['features'][v]['scale'] for v in WELLNESS])
    forecasts = pd.read_csv(out/'predictions_test.csv')
    metrics = pd.read_csv(out/'subgroup_metrics.csv')
    summary = pd.read_csv(out/'seed_test_summary.csv')
    subgroup_summary = pd.read_csv(out/'subgroup_seed_summary.csv')
    raw_summary = pd.read_csv(out/'raw_unit_seed_summary.csv')
    seed_groups = forecasts.groupby(['model_name','seed'],dropna=False,sort=False)
    train_ids = set(pd.read_csv(analysis/'baselines_h7/train_window_manifest.csv').athlete_id)
    names = {'attention_both','attention_wellness_only','concat_both','concat_wellness_only',
             'gru_both','gru_wellness_only','mlp_both','mlp_wellness_only','jepa_both','jepa_wellness_only',
             'ridge_both','ridge_wellness_only','rolling_mean_7d','rolling_mean_3d','persistence','athlete_mean','population_mean'}
    if set(forecasts.model_name)!=names or len(seed_groups)!=37 or len(forecasts)!=1671*37:
        raise ValueError('Incomplete final model/seed forecasts')
    maximum_difference = 0.; vector_count = 0
    masks = {}
    for (name,seed),frame in seed_groups:
        if list(frame.window_id)!=list(manifest.window_id) or list(frame.athlete_id)!=list(manifest.athlete_id) or list(frame.target_date)!=list(manifest.target_date):
            raise ValueError('Final model forecasts have mismatched keys/IDs/dates')
        np.testing.assert_array_equal(frame[[f'actual_{v}' for v in WELLNESS]],actual)
        np.testing.assert_array_equal(frame.training_present_cohort,manifest.cohort_training_present)
        known = manifest.athlete_id.isin(train_ids).to_numpy()
        np.testing.assert_array_equal(frame.known_training_athlete,known)
        masks = {'inclusive':np.ones(len(frame),bool),'training_present':manifest.cohort_training_present.to_numpy(),
                 'no_training_history':~manifest.cohort_training_present.to_numpy(),
                 'known_training_athlete':known,'newly_appearing_athlete':~known}
        selected = metrics.loc[metrics.model_name.eq(name)&(metrics.seed.isna() if pd.isna(seed) else metrics.seed.eq(seed))]
        for cohort,take in masks.items():
            if not take.any(): continue
            rows = selected.loc[selected.cohort.eq(cohort)].set_index('variable')
            if len(rows)!=8: raise ValueError('Missing per-variable/subgroup metric')
            for metric,vector in independent_errors(frame.loc[take],scale).items():
                saved = rows.loc[WELLNESS,metric].to_numpy()
                maximum_difference = max(maximum_difference,float(np.max(np.abs(saved-vector))))
                np.testing.assert_allclose(saved,vector,rtol=0,atol=1e-12)
                stdmetric = metric.replace('_raw','_std')
                np.testing.assert_allclose(rows.loc[WELLNESS,stdmetric],vector/scale,rtol=0,atol=1e-12)
                np.testing.assert_allclose(rows.loc['ALL',stdmetric],(vector/scale).mean(),rtol=0,atol=1e-12)
                vector_count+=1
    neural_names = names-{'ridge_both','ridge_wellness_only','rolling_mean_7d','rolling_mean_3d','persistence','athlete_mean','population_mean'}
    for name in names:
        seeds = set(forecasts.loc[forecasts.model_name.eq(name),'seed'].dropna())
        if (name in neural_names and seeds!={0.,1.,2.}) or (name not in neural_names and seeds):
            raise ValueError('Neural/non-neural seed contract differs')
    inclusive = metrics.loc[metrics.cohort.eq('inclusive')]
    pd.testing.assert_frame_equal(pd.read_csv(out/'test_metrics.csv').reset_index(drop=True),inclusive.loc[inclusive.variable.eq('ALL')].reset_index(drop=True))
    pd.testing.assert_frame_equal(pd.read_csv(out/'per_variable_test_metrics.csv').reset_index(drop=True),inclusive.loc[inclusive.variable.ne('ALL')].reset_index(drop=True))
    for data,groupcols,columns,saved in [
        (inclusive.loc[inclusive.variable.eq('ALL')],['model_name'],ENDPOINTS,summary),
        (metrics.loc[metrics.variable.eq('ALL')],['model_name','cohort'],ENDPOINTS,subgroup_summary),
        (inclusive.loc[inclusive.variable.ne('ALL')],['model_name','variable'],['equal_athlete_MAE_raw','equal_athlete_RMSE_raw','sample_MAE_raw','sample_RMSE_raw'],raw_summary)]:
        recomputed = data.groupby(groupcols,sort=False)[columns].agg(['mean','std','count'])
        recomputed.columns = [f'{a}_seed_{b}' for a,b in recomputed.columns]
        pd.testing.assert_frame_equal(saved,recomputed.reset_index(),check_exact=False,rtol=0,atol=1e-12)
    # Independent paired bootstrap of average individual-seed athlete errors.
    intervals = pd.read_csv(out/'paired_athlete_intervals.csv')
    for row in intervals.itertuples():
        take = masks[row.cohort]
        vectors = []
        for name in [row.model,row.reference]:
            per_seed = []
            for _,frame in forecasts.loc[forecasts.model_name.eq(name)].groupby('seed',dropna=False):
                frame = frame.loc[take]
                error = frame[[f'prediction_{v}' for v in WELLNESS]].to_numpy()-frame[[f'actual_{v}' for v in WELLNESS]].to_numpy()
                per_seed.append(pd.DataFrame(np.abs(error)/scale).groupby(frame.athlete_id.to_numpy()).mean().mean(axis=1).to_numpy())
            vectors.append(np.mean(per_seed,axis=0))
        model,reference = vectors
        draws = np.random.default_rng(1729).integers(0,len(model),size=(1000,len(model)))
        m,r = model[draws].mean(1),reference[draws].mean(1)
        diff = m-r; skill = (r-m)/r
        expected = {'difference_model_minus_reference':model.mean()-reference.mean(),
                    'difference_ci_low':np.quantile(diff,.025),'difference_ci_high':np.quantile(diff,.975),
                    'skill':1-model.mean()/reference.mean(),'skill_ci_low':np.quantile(skill,.025),'skill_ci_high':np.quantile(skill,.975)}
        for field,value in expected.items():
            np.testing.assert_allclose(getattr(row,field),value,rtol=0,atol=1e-12)
        if row.replicates!=1000 or row.bootstrap_seed!=1729: raise ValueError('Bootstrap protocol changed')
    result = {'status':'passed','test_windows':1671,'forecast_groups':len(seed_groups),'prediction_rows':len(forecasts),
        'independently_recomputed_raw_vectors':vector_count,'maximum_raw_metric_difference':maximum_difference,
        'paired_intervals_independently_recomputed':len(intervals),'checkpoint_source_and_output_hashes':'passed',
        'saved_prediction_truth_keys_and_summaries':'passed','additional_neural_inference_performed':False,
        'training_or_refitting_performed':False}
    path = out/'artifact_validation.json'; write_json(path,result)
    proof['artifact_sha256'][path.name] = digest(path)
    proof['independent_artifact_validation'] = result
    write_json(out/'verification.json',proof)
    return result


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--analysis',type=Path,default=Path('../analysis'))
    parser.add_argument('--out',type=Path,default=Path('../analysis/final_test_h7'))
    args = parser.parse_args()
    print(json.dumps(verify(args.analysis,args.out,Path(__file__).resolve().parents[1]),indent=2))
