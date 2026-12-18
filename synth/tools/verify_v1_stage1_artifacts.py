"""Read-only independent verification of saved Stage-1 predictions and decisions.

The only optional write is a NEW verification report inside the same V1 run.
No training, V0 imports, encoder deserialization, or test-data reads.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import torch

from synth_v1.stage1_artifacts import (VARIABLES, check_identities, verify_stage1_inputs,
                                      validate_output_path, require, sha256)
from synth_v1.stage1_probe import FrozenLatentMLP, predict_probe


def verify(output):
    output = validate_output_path(output, must_be_new=False)
    config = json.loads((output/'approved_config.json').read_text())
    provenance = json.loads((output/'provenance.json').read_text())
    require(sha256(output/'approved_config.json') == provenance['config_sha256'], 'Copied protocol changed')
    check_identities(provenance['stage1_source_hashes'])
    bundles, mean, scale, _, preflight = verify_stage1_inputs(config)
    stored_preflight = json.loads((output/'preflight.json').read_text())
    require(preflight == stored_preflight, 'Stored preflight changed')
    scores = pd.read_csv(output/'fit_scores.csv', float_precision='round_trip')
    require(not scores.duplicated(['variant', 'encoder_seed', 'probe_seed']).any(), 'Duplicate fit rows')
    summary = json.loads((output/'summary.json').read_text())
    verified_fits, errors = [], {}
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    for bundle in bundles:
        record, val, ridge = bundle['record'], bundle['validation'], bundle['ridge']
        variant, encoder_seed = record['variant'], record['seed']
        for row in scores[(scores.variant == variant) & (scores.encoder_seed == encoder_seed)].itertuples():
            expected_dir = Path(variant)/f'encoder_seed_{encoder_seed}'/f'probe_seed_{row.probe_seed}'
            require(Path(row.directory) == expected_dir, 'Unexpected fit directory')
            directory = output/expected_dir
            frame = pd.read_csv(directory/'predictions_validation.csv', float_precision='round_trip')
            require(len(frame) == len(val['truth']), 'Forecast count changed')
            for key in ('window_id', 'athlete_id'):
                require(np.array_equal(frame[key].to_numpy(str), val[key]), 'Saved forecast keys changed')
            require(np.array_equal(pd.to_datetime(frame.target_date).to_numpy('datetime64[D]'), val['target_date']), 'Saved dates changed')
            truth = frame[['truth_'+v for v in VARIABLES]].to_numpy(float)
            pred = frame[['prediction_'+v for v in VARIABLES]].to_numpy(float)
            reference = frame[['ridge_'+v for v in VARIABLES]].to_numpy(float)
            require(np.array_equal(truth, val['truth']) and np.array_equal(reference, bundle['reference']), 'Saved labels/reference changed')
            require(np.isfinite(pred).all(), 'Nonfinite saved prediction')
            checkpoint = torch.load(directory/'selected_mlp.pt', weights_only=True, map_location='cpu')
            require(checkpoint['encoder_checkpoint_sha256'] == record['checkpoint_sha256'] and
                    checkpoint['encoder_epoch'] == record['epoch'] and checkpoint['probe_seed'] == row.probe_seed,
                    'MLP encoder identity or probe seed changed')
            for field, expected in [('feature_mean', ridge['feature_mean']), ('feature_scale', ridge['feature_scale']),
                                    ('target_mean', mean), ('target_scale', scale)]:
                require(np.array_equal(checkpoint[field], expected), 'Checkpoint scaling changed')
            require(checkpoint['frozen_after_selection'] and checkpoint['representation_type'] == 'prediction', 'Checkpoint semantics changed')
            model = FrozenLatentMLP()
            model.load_state_dict(checkpoint['model_state'])
            model.requires_grad_(False)
            x = (val['prediction'].astype(float)-ridge['feature_mean'])/ridge['feature_scale']
            require(np.array_equal(predict_probe(model, x, mean, scale), pred), 'Saved forecasts do not exactly replay from selected MLP')
            # Independent pandas implementation of equal-athlete MAE.
            em = pd.DataFrame(np.abs(pred-truth)).groupby(val['athlete_id'], sort=True).mean().to_numpy()
            er = pd.DataFrame(np.abs(reference-truth)).groupby(val['athlete_id'], sort=True).mean().to_numpy()
            score, ridge_score = (em.mean(0)/scale).mean(), (er.mean(0)/scale).mean()
            require(abs(score-row.mlp_score) < 1e-12 and abs(ridge_score-row.ridge_score) < 1e-12, 'Fit metric mismatch')
            history = pd.read_csv(directory/'history.csv', float_precision='round_trip')
            values = history.validation_equal_athlete_standardized_mae.to_numpy()
            selected = int(np.argmin(values))+1
            require(selected == checkpoint['epoch'] == row.selected_mlp_epoch and len(history) == row.epochs_run,
                    'Selected checkpoint is not earliest minimum validation epoch')
            require(abs(values[selected-1]-score) < 1e-12 and abs(checkpoint['validation_score']-score) < 1e-12,
                    'History/checkpoint score mismatch')
            require(len(history) <= 100 and (len(history) == 100 or len(history)-selected == 15), 'Early stopping mismatch')
            errors[(variant, encoder_seed, row.probe_seed)] = (em, er)
            verified_fits.append({'variant': variant, 'encoder_seed': encoder_seed, 'probe_seed': row.probe_seed,
                                  'checkpoint_prediction_replay': 'exact', 'metric_recomputation': 'passed'})
    for variant in ('both', 'wellness_only'):
        base = scores[(scores.variant == variant) & (scores.probe_seed == 0)]
        require(len(base) == 3 and set(base.encoder_seed) == {0, 1, 2}, 'Missing initial encoder seed fits')
        trigger = 1-base.mlp_score.mean()/base.ridge_score.mean() >= .01
        expected_seeds = {0, 1, 2} if trigger else {0}
        actual = {(e, p) for v, e, p in errors if v == variant}
        require(actual == {(e, p) for e in range(3) for p in expected_seeds}, 'Fixed sensitivity policy not followed')
        require(set(summary[variant]) == ({'probe_seed_0', 'probe_seeds_0_1_2'} if trigger else {'probe_seed_0'}), 'Wrong summary stages')
        for stage, saved in summary[variant].items():
            seeds = {0} if stage == 'probe_seed_0' else {0, 1, 2}
            pairs = [errors[(variant, e, p)] for p in sorted(seeds) for e in range(3)]
            m, r = np.mean([x[0] for x in pairs], axis=0), np.mean([x[1] for x in pairs], axis=0)
            m, r = np.column_stack((m, (m/scale).mean(1))), np.column_stack((r, (r/scale).mean(1)))
            draws = np.random.default_rng(1729).integers(len(m), size=(1000, len(m)))
            bm, br = m[draws].mean(1), r[draws].mean(1)
            expected = {'model': m.mean(0), 'ridge': r.mean(0), 'delta': (m-r).mean(0),
                        'relative_improvement': 1-m.mean(0)/r.mean(0),
                        'delta_ci': np.quantile(bm-br, [.025, .975], axis=0).T,
                        'relative_improvement_ci': np.quantile(1-bm/br, [.025, .975], axis=0).T}
            for field, value in expected.items():
                require(np.allclose(value, saved[field], atol=1e-12, rtol=0), f'Summary {field} mismatch')
            subset = scores[(scores.variant == variant) & scores.probe_seed.isin(seeds)]
            encoder_delta = subset.assign(delta=subset.mlp_score-subset.ridge_score).groupby('encoder_seed').delta.mean()
            probe_means = subset.groupby('probe_seed').mlp_score.mean()
            checks = {'mean_relative_improvement_at_least_1_percent': expected['relative_improvement'][-1] >= .01,
                      'all_encoder_seed_mean_deltas_negative': bool((encoder_delta < 0).all()),
                      'paired_delta_ci_below_zero': expected['delta_ci'][-1, 1] < 0,
                      'no_variable_over_5_percent_worse': expected['relative_improvement'][:7].min() >= -.05}
            require(checks == saved['development_promotion_checks'] and all(checks.values()) == saved['development_heuristic_passed'], 'Promotion decision mismatch')
            robust = len(seeds) == 3 and bool((probe_means < expected['ridge'][-1]).all()) and expected['delta_ci'][-1, 1] < 0
            require(robust == saved['robust_across_tested_probe_seeds'], 'Sensitivity interpretation mismatch')
    require(len(scores) == len(errors) == provenance['fits_completed'], 'Unexpected/missing fit rows')
    check_identities(preflight['input_hashes'])
    return {'status': 'passed', 'fits': verified_fits, 'input_files_verified_unchanged': len(preflight['input_hashes']),
            'summary_intervals_and_decisions': 'independently recomputed', 'consumed_test_accessed': False,
            'encoder_deserialized_or_executed': False,
            'limitation': 'Static identity and historical V0 replay evidence; current replay is MLP-only'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--write-report', action='store_true')
    args = parser.parse_args()
    if args.write_report:
        require(not (args.output/'verification_report.json').exists(), 'Refusing to overwrite verification report')
    report = verify(args.output)
    if args.write_report:
        (args.output/'verification_report.json').write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
