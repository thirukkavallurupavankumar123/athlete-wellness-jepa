"""Render the locked review from saved results only; no inference or fitting."""
from pathlib import Path
import hashlib
import json
import shutil

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/'analysis/final_test_h7'
REPO = ROOT/'synth'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n',encoding='utf-8')


def table(headers, rows):
    return '\n'.join(['| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |',
                      *['| '+' | '.join(map(str,row))+' |' for row in rows]])+'\n'


def link(name, label=None):
    return f'[{label or name}]({(OUT/name).as_posix()})'


def main():
    protocol = json.loads((OUT/'final_protocol.json').read_text(encoding='utf-8'))
    proof = json.loads((OUT/'verification.json').read_text(encoding='utf-8'))
    audit = json.loads((OUT/'artifact_validation.json').read_text(encoding='utf-8'))
    preflight = json.loads((OUT/'preflight.json').read_text(encoding='utf-8'))
    checkpoints = json.loads((OUT/'checkpoint_manifest.json').read_text(encoding='utf-8'))
    summary = pd.read_csv(OUT/'seed_test_summary.csv').set_index('model_name')
    metrics = pd.read_csv(OUT/'test_metrics.csv')
    raw = pd.read_csv(OUT/'raw_unit_seed_summary.csv')
    groups = pd.read_csv(OUT/'subgroup_seed_summary.csv')
    subgroup_metrics = pd.read_csv(OUT/'subgroup_metrics.csv')
    intervals = pd.read_csv(OUT/'paired_athlete_intervals.csv')
    directions = pd.read_csv(OUT/'comparisons_per_seed.csv')
    scaler = json.loads((OUT/'normalization.json').read_text(encoding='utf-8'))
    environment = json.loads((OUT/'environment.json').read_text(encoding='utf-8'))
    assert preflight['status']=='passed' and audit['status']=='passed'
    assert proof['test_evaluation_performed'] and not proof['training_performed']
    assert protocol['primary_model']=='attention_both'
    names = ['attention_both','attention_wellness_only','concat_both','concat_wellness_only',
             'gru_both','gru_wellness_only','mlp_both','mlp_wellness_only','jepa_both','jepa_wellness_only',
             'rolling_mean_7d','rolling_mean_3d','persistence','ridge_both','ridge_wellness_only','athlete_mean','population_mean']
    neural = names[:10]
    endpoint = 'equal_athlete_MAE_std'
    def score(name): return summary.loc[name,endpoint+'_seed_mean']
    sections = []
    def add(text): sections.append(text.strip()+'\n')
    add('''# Synth SoccerMon V0: locked final test

**Final preflight passed. The one-time test is complete: 1,671 targets from
45 athletes, dated October 8 through December 31, 2021.** Thirty previously
selected neural checkpoints and seven frozen baselines produced 37 forecast
groups on identical keys. No model, scaler, probe or ridge component was fitted
or selected during this stage. The primary model remains supervised attention
with training + wellness.

JEPA future-latent prediction was the original Synth hypothesis. MLP, simple
GRU, supervised attention and encoded concat were added later as diagnostic
models and controls. Supervised attention is the locked scalable backbone
control; its role does not rewrite the original representation-learning goal.

The lowest **model-family mean** belongs to encoded concat, 0.585765. Attention
scores 0.589111 +/- 0.004739, versus 0.598357 for the seven-day mean. Attention's
1.55% point improvement over that baseline has an athlete interval crossing
zero. Reported training history improves attention by 1.06%, with a paired
interval excluding zero. Current JEPA forecasting remains worse than supervised
attention. No primary model or seed is changed in response to these results.''')
    add('## Preflight, identity and execution')
    add('All checks completed before test inputs or predictions were generated:\n\n'+
        '\n'.join('- '+item+'.' for item in preflight['checks']))
    add(f'''The exact H7 history is target day minus seven through minus one. Test
histories begin no earlier than October 1; October 1-7 targets are purged. There
is no overlap with train/validation window keys or athlete/date forecast keys.
All prior artifact, raw source, model source, configuration and manifest hashes
match. Each checkpoint is the already-recorded validation-best epoch; the
minimum-history check confirms that choice without performing selection again.
All 30 raw validation replays pass the predeclared standardized prediction
tolerance of 1e-6 and primary MAE tolerance of 1e-10. All 24 supervised float32
validation arrays reproduce bitwise. Maximum raw CSV replay difference is
{max(cp['validation_reproducibility']['raw_prediction_difference']['max_absolute_difference'] for cp in checkpoints):.3g}.
Tolerance is unchanged from the validation-only diagnosis.

Normalization uses the saved mean/population SD on {scaler['unique_calendar_rows']:,}
unique permitted training calendar rows from {len(scaler['fit_athlete_ids'])} athletes,
ending {scaler['last_fit_date']}. Its fit-row fingerprint was verified, without
estimating means or SDs again. All model scalers and development manifests are
byte-identical. Frozen athlete/population means, ridge coefficients and selected
alphas, and JEPA probe coefficients/alphas were loaded from prior artifacts.

Execution: Python {environment['python']}, PyTorch {environment['pytorch']},
NumPy {environment['numpy']}, pandas {environment['pandas']}; CPU float32 neural
weights/inputs, float64 inverse scaling and probes. Torch compute threads =
{environment['torch_threads']}, interop threads = {environment['torch_interop_threads']}.
Deterministic algorithms are enabled, warn-only is false. Every module is in
eval mode and all inference runs inside torch.no_grad(). Historical parameter
requires_grad flags are preserved, including frozen JEPA target parameters.
No blanket freezing is applied. There is no DataLoader: shuffle=False, zero
workers, exact saved forecast-key order and contiguous batches of 128. Seeds
0/1/2 were reset before each checkpoint reload. No recurrent state is carried
between windows; no future wellness or EMA target branch enters JEPA forecasts.

Loaded tensor-state digests and checkpoint/probe/scaler/source hashes remain
unchanged after inference. No optimizer, backward, EMA update, training, refit,
clipping, averaging of checkpoints or seed ensemble occurred. The global
one-time marker prevents a second run even with a different output directory.

The previous stopped attempt and validation-only diagnosis are preserved in
{link('reproducibility_history.md','the reproducibility history')}; the original
failure JSON remains unchanged. That earlier failure occurred before test
inference. The present run added the previously frozen strict concat, GRU and
MLP controls before any test scoring, without changing the original numerical
policy or model implementations.''')
    identity = json.loads((OUT/'input_identity.json').read_text(encoding='utf-8'))
    add(table(['Identity','SHA-256'],[
        ['Training normalization',protocol['normalization_sha256']],
        ['Exact test manifest',sha(OUT/'test_window_manifest.csv')],
        ['Final protocol',sha(OUT/'final_protocol.json')],
        ['Final environment',sha(OUT/'environment.json')],
        ['Validation-only resolution',protocol['validation_resolution_sha256']],
        ['Global one-time marker',proof['global_run_lock_sha256']],
        *[[f'{stage} protocol/config',digest] for stage,digest in protocol['source_protocol_sha256'].items()]]))
    add(f'''Git HEAD: `{environment['git_commit']}`. Neural-stage and evaluation
files are uncommitted; exact per-file hashes identify the executed versions.
Git status, backend builds and runtime details are in {link('environment.json')}.
Complete artifact/source identity maps are in {link('input_identity.json')},
{link('model_manifest.json')} and {link('checkpoint_manifest.json')}.''')
    add('## Primary and secondary standardized test metrics')
    add('''Lower is better. The primary endpoint first computes MAE per athlete
and variable, averages athletes equally, divides by the frozen training SD,
then averages the seven variables. Equal-athlete RMSE first takes each athlete's
RMSE, then averages athletes; it is not square root of pooled athlete MSE.
Sample-weighted errors use all windows equally. Each neural entry is the mean
of three individual-fit scores; +/- is sample SD with ddof=1. Seeds are repeated
fits, not independent athletes. Deterministic baselines have no seed SD.''')
    rows=[]
    for name in names:
        s=summary.loc[name]
        primary=f"{s[endpoint+'_seed_mean']:.6f}"
        if name in neural: primary+=f" +/- {s[endpoint+'_seed_std']:.6f}"
        rows.append([name,primary,*[f"{s[e+'_seed_mean']:.6f}" for e in
            ['equal_athlete_RMSE_std','sample_MAE_std','sample_RMSE_std']]])
    add(table(['Frozen configuration','Equal-athlete MAE (primary)','Equal-athlete RMSE','Sample MAE','Sample RMSE'],rows))
    add('## Seed-specific results and checkpoint identities')
    rows=[]
    for name in neural:
        selected=metrics[metrics.model_name==name].set_index('seed')
        rows.append([name,*[f'{selected.loc[seed,endpoint]:.6f}' for seed in [0,1,2]],
                     f'{score(name):.6f}',f"{summary.loc[name,endpoint+'_seed_std']:.6f}"])
    add(table(['Configuration','Seed 0','Seed 1','Seed 2','Mean','Sample SD'],rows))
    add('''All epochs below were selected on validation before this run. Strict
wellness-only retains exact target keys and removes training values, validity
masks, training tokens and training observed/seen/gap metadata. No training
information enters the strict input. JEPA uses the saved selected prediction
ridge probe; neither representation nor probe was refitted.''')
    add(table(['Configuration','Seed','Validation-selected epoch','Parameters (including frozen target)','Checkpoint SHA-256'],[
        [cp['name'],cp['seed'],cp['validation_selected_epoch'],cp['parameters'],cp['sha256']] for cp in checkpoints]))
    add('''Full absolute checkpoint paths, JEPA probe hashes/alphas, historical
parameter flags and loaded state digests are recorded in the checkpoint
manifest. The model manifest also records all baseline artifact paths/hashes
and ridge alphas. MLP has 3,079 parameters; GRU 2,231; encoded concat 4,167;
supervised attention 5,479; JEPA 6,176 including its 544 frozen target parameters.''')
    add('## Matched comparisons and athlete uncertainty')
    add('''Every comparison uses identical keys. Delta is model minus reference
in standardized MAE; a negative value favors the left model. Relative delta is
100 * delta / reference. Absolute magnitude is |delta|. Each interval uses the
fixed 1,000 paired whole-athlete draws with seed 1729; an athlete's complete
trajectory is resampled together. Individual-seed errors are averaged before
athlete bootstrapping, without ensembling predictions. Seed directions are
shown separately and are not treated as additional subjects. Intervals are
conditional on these fitted models and this period; they do not include full
model-fitting uncertainty or correct for multiple comparisons.''')
    rows=[]
    for row in intervals[intervals.cohort=='inclusive'].itertuples():
        ds=directions[(directions.cohort=='inclusive')&(directions.model==row.model)&(directions.reference==row.reference)]
        signs=', '.join(('baseline' if pd.isna(x.model_seed) else str(int(x.model_seed)))+
                        (': lower' if x.difference_model_minus_reference<0 else ': higher' if x.difference_model_minus_reference>0 else ': equal')
                        for x in ds.itertuples())
        rows.append([row.model+' vs '+row.reference,f'{row.difference_model_minus_reference:+.6f}',
                     f'{abs(row.difference_model_minus_reference):.6f}',
                     f'{-100*row.skill:+.2f}%',f'[{row.difference_ci_low:+.6f}, {row.difference_ci_high:+.6f}]',signs])
    add(table(['Comparison','Delta','Absolute magnitude','Relative delta','Paired athlete 95% interval','Seed directions'],rows))
    add('''Reported training history provides **incremental predictive information**
for attention: MAE decreases by 0.006308 (1.06%), interval [-0.011283, -0.001237],
and every seed improves. The training-present subgroup also improves over the
strict attention control by 0.007614 (1.32%), interval [-0.013042, -0.002611].
This is an association with reported training history, not a causal training
effect. The ablation jointly changes exposure values, report masks and reporting
metadata; it cannot attribute the gain solely to physiological training load.
Concat has a similar small training gain; GRU, MLP and JEPA training-gain
intervals include zero.

Attention does **not** beat concat: its family mean is 0.003346 higher (0.57%
worse), and it loses in seeds 0 and 2. The interval [-0.000111, 0.007330] crosses
zero, so it does not establish concat superiority either. Cross-attention remains
useful for scalable variable-modality architecture, but SoccerMon does not
establish predictive superiority over concat. This architectural rationale is
not an empirical sensor benefit. Attention's small mean advantage over GRU is
also uncertain; concat is lower than GRU in all seeds with a paired interval
below zero.

Attention beats the seven-day mean and persistence on the inclusive point
estimate in all seeds, but both paired intervals cross zero. MLP is worse than
the seven-day mean (0.605899 vs 0.598357), and worse than GRU and attention in
all seeds with intervals above zero. The flattened nonlinear baseline does not
show a forecasting improvement. The supervised temporal controls outperform
that MLP, without establishing a reliable gain over the strong rolling baseline.

JEPA remains worse than supervised attention in every seed. Attention minus
JEPA is -0.026101, interval [-0.037373, -0.014929]; JEPA MAE is 4.43% higher using
attention as denominator. Frozen probe forecasting is the relevant comparison.
Latent loss or absence of collapse does not reverse this result. The current
JEPA objective is not supported as the best V0 forecasting method.

Encoded concat has the lowest mean across prespecified model families. Attention
seed 1 has the lowest individual frozen-checkpoint score (0.584970); that fact
does not authorize selecting that seed or replacing the primary model. All
three seeds remain reported, and no test-driven ensemble or switch is made.''')
    add('## Raw-unit errors for the seven variables')
    add('''Entries are equal-athlete **MAE / RMSE**, averaged over individual seeds
for neural models. Sleep duration is in hours; other variables use their original
questionnaire units. Averaging raw errors across variables is avoided because
units differ. Every seed, sample-weighted raw MAE/RMSE, standardized per-variable
metrics and seed SDs remain in the linked CSV artifacts.''')
    variables=['readiness','fatigue','sleep_duration','sleep_quality','stress','soreness','mood']
    for take,title in [(names[:10],'Neural configurations'),(names[10:],'Frozen non-neural baselines')]:
        add('### '+title)
        rows=[]
        for name in take:
            selected=raw[raw.model_name==name].set_index('variable')
            rows.append([name,*[f"{selected.loc[v,'equal_athlete_MAE_raw_seed_mean']:.4f} / {selected.loc[v,'equal_athlete_RMSE_raw_seed_mean']:.4f}" for v in variables]])
        add(table(['Configuration','Readiness','Fatigue','Sleep hours','Sleep quality','Stress','Soreness','Mood'],rows))
    add('''Attention reduces MAE versus the seven-day mean for readiness, fatigue,
sleep duration, sleep quality and soreness, but has higher stress and mood MAE.
The aggregate result therefore does not imply improvement for every target.''')
    add('## Subgroup support and results')
    support=subgroup_metrics[(subgroup_metrics.model_name=='attention_both')&(subgroup_metrics.seed==0)&(subgroup_metrics.variable=='ALL')]
    add(table(['Frozen cohort','Windows','Athletes'],[[x.cohort,x.windows,x.athletes] for x in support.itertuples()]))
    add('''Subgroups keep the original definitions and weights. Eligible training
forecast windows involve 45 athletes, whereas normalization fit rows involve 46.
"Known training athlete" means an athlete contributed eligible training forecast
windows. "Newly appearing athlete" means no eligible training forecast windows;
it is not a claim of first appearance during the test period. Of its five
athletes, four first reported after the training cutoff and all four were already
present during validation. The fifth first reported in February 2020 and
contributed normalization fit rows but no eligible training forecast windows.
Thus this is not a five-athlete fully unseen or test-first-arrival cohort. The
predeclared subgroup was not redefined or rescored after observing results.

The no-training-history subgroup has only 80 windows across 18 athletes, and
the new-to-forecast-training subgroup has only five athletes. Sparse trajectories,
different athlete mixes and overlapping subgroup membership limit claims.
Subgroup means do not combine using window counts to recover the inclusive
equal-athlete metric.''')
    cohort_names=list(support.cohort)
    rows=[]
    for name in names:
        selected=groups[groups.model_name==name].set_index('cohort')
        rows.append([name,*[f"{selected.loc[c,endpoint+'_seed_mean']:.6f}" for c in cohort_names]])
    add(table(['Configuration',*cohort_names],rows))
    add('''Attention's advantage over the seven-day mean is not uniform: on
training-present histories it scores 0.571121 versus 0.562982, a 1.45% higher
MAE, with interval [-0.015868, 0.037734]. On no-training histories it scores
0.625891 versus 0.707301, but interval [-0.168152, 0.011565] includes zero.
These subgroup distributions and equal-athlete weights differ; they do not
establish a mechanism explaining the inclusive gain. Attention versus strict
attention on no-training histories also has an interval crossing zero. Distinct
fits can differ even when that subset carries no direct training observations.
All subgroup seed SDs, raw/standardized errors and paired intervals are saved;
there is no broad claim from the five-athlete subgroup.''')
    add('## Validation versus test shift')
    add('''Validation and test are separate periods and targets; their difference
is descriptive, not a paired performance test or a basis for further tuning.''')
    rows=[]
    for name in names:
        old=protocol['validation_references'][name]['mean']; new=score(name)
        rows.append([name,f'{old:.6f}',f'{new:.6f}',f'{new-old:+.6f}',f'{100*(new/old-1):+.2f}%'])
    add(table(['Configuration','Validation MAE','Test MAE','Test minus validation','Relative shift'],rows))
    add('''Every evaluated configuration has higher inclusive MAE on test. This
is consistent with a harder period or changed cohort/reporting distribution;
the experiment does not identify the cause. Validation involved 2,607 windows
and 47 athletes; test involves 1,671 windows and 45 athletes. Relative neural
rankings alone cannot establish transportability across seasons or clubs.''')
    add('## Verification, artifacts and reproducibility')
    add(f'''The {29} synthetic guard/reproducibility tests passed before the final
run, including the added historical-flag rejection test. They do not retrain
study models. The independent saved-artifact audit passed: {audit['forecast_groups']}
forecast groups, {audit['prediction_rows']:,} saved rows, {audit['independently_recomputed_raw_vectors']}
raw metric vectors and {audit['paired_intervals_independently_recomputed']} paired
athlete intervals independently reconstructed. Maximum raw metric roundoff was
{audit['maximum_raw_metric_difference']:.3g}, below the 1e-12 audit tolerance.
The audit used only saved forecasts and truth and performed no additional neural
inference or fitting. Hashes were checked before and after the locked run.''')
    add('\n'.join('- '+link(name)+'.' for name in [
        'final_protocol.json','preflight.json','environment.json','input_identity.json',
        'model_manifest.json','checkpoint_manifest.json','test_window_manifest.csv',
        'test_metrics.csv','per_variable_test_metrics.csv','seed_test_summary.csv',
        'raw_unit_seed_summary.csv','paired_athlete_intervals.csv','comparisons_per_seed.csv',
        'subgroup_metrics.csv','subgroup_seed_summary.csv','subgroup_identity_notes.json',
        'predictions_test.csv','tests.json','artifact_validation.json','verification.json']))
    add('## Limits and the final Synth V0 conclusion')
    add('''This is a small observational study with 45 test athletes, correlated
daily windows, overlapping histories and one held-out calendar period. Whole-
athlete resampling handles within-athlete dependence but does not account for
shared team/calendar shocks. The 1,000-draw percentile intervals are approximate;
multiple model/subgroup comparisons are descriptive and unadjusted. Seed SD
reflects only three fixed fits. Target completeness and past-wellness inclusion
restrict the evaluated population; missing reports remain unknown and reporting
availability can itself carry predictive information. Questionnaire targets are
ordinal/self-reported, with low-variation stress/mood variables and different
units. Numerical reproducibility does not prove scientific generalization.

No adjacent-change diagnostic was scored in this final stage. Positive adjacent-
change correlation alone does NOT prove learned dynamics. This test establishes
only level forecasting results under the frozen protocol.

The defensible V0 conclusion supports supervised direct forecasting over the
current JEPA objective with its selected frozen probe. Keep supervised attention
as the fixed scalable backbone control, with encoded concat and the seven-day
mean as mandatory comparators. Concat is the best observed family mean, but no
primary architecture or seed is changed on test. Attention-specific predictive
superiority and a reliable aggregate gain over the seven-day mean are not
established. Reported training history has a small predictive contribution for
attention; this provides no causal training-effect claim.

These data do **not** establish that sensor integration improves forecasting
or justifies a sensor deployment. A separate, preregistered sensor feasibility
study could test coverage, incremental prediction and the modular architecture,
but that is a new experiment requiring new held-out data and its own fixed
protocol. Do not automatically implement sensors, retrain, retune, choose a seed,
alter JEPA or reuse this test for model selection. This stage ends here.''')
    document='\n'.join(sections)
    root_review=ROOT/'FINAL_TEST_REVIEW.md'; repo_review=REPO/'docs/FINAL_TEST_REVIEW.md'
    for path in [root_review,repo_review,OUT/'FINAL_TEST_REVIEW.md']:
        path.write_text(document,encoding='utf-8')
    shutil.copyfile(ROOT/'analysis/final_test_checks_before_run.json',OUT/'tests.json')
    write_json(OUT/'report_generation.json',{
        'input':'immutable saved final metrics/manifests; no inference or fitting',
        'generator_path':str(Path(__file__).resolve()),'generator_sha256':sha(__file__),
        'review_sha256':sha(root_review),'review_copies_identical':sha(root_review)==sha(repo_review)==sha(OUT/'FINAL_TEST_REVIEW.md')})
    proof['review_sha256']={str(p.resolve()):sha(p) for p in [root_review,repo_review]}
    proof['artifact_sha256']={str(p.relative_to(OUT)):sha(p) for p in sorted(OUT.rglob('*')) if p.is_file() and p.name!='verification.json'}
    write_json(OUT/'verification.json',proof)
    print(root_review)


if __name__=='__main__': main()
