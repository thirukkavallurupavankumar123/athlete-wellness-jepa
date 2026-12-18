"""Run the approved Stage-1 probe audit, then stop. No encoder or test entrypoint."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import platform
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

from synth_v1.stage1_artifacts import (REPO, VARIABLES, OUTPUT_ROOT, check_identities,
    sha256, verify_stage1_inputs, validate_output_path, require)
from synth_v1.stage1_metrics import athlete_mae, paired_seed_mean_intervals, score_matched_forecasts
from synth_v1.stage1_probe import Stage1ProbeConfig, FrozenLatentMLP, train_probe, predict_probe

DEFAULT_CONFIG = REPO/'configs/v1/stage1_probe_audit.json'


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False)+'\n', encoding='utf-8')


def write_config_snapshot(source, destination):
    # Keep byte identity on Windows too; text serialization can change CRLF/LF.
    Path(destination).write_bytes(Path(source).read_bytes())


def validate_settings(config):
    require(config['mlp'] == vars(Stage1ProbeConfig()), 'The approved fixed MLP settings changed')
    require(config['probe_seed'] == 0 and config['sensitivity_seeds'] == [1, 2], 'Fixed probe seeds changed')
    require(config['bootstrap'] == {'replicates': 1000, 'seed': 1729}, 'Fixed bootstrap settings changed')
    require(config['promotion'] == {'relative_improvement': .01, 'max_variable_deterioration': .05,
        'require_all_encoder_seeds_improve': True, 'require_paired_delta_ci_below_zero': True}, 'Approved heuristic changed')


def summarize(fits, scale, config):
    result = paired_seed_mean_intervals(np.stack([f['model_errors'] for f in fits]),
        np.stack([f['ridge_errors'] for f in fits]), scale, **config['bootstrap'])
    result['variable_order'] = VARIABLES+['ALL']
    result['probe_seed_means'] = {
        str(s): float(np.mean([f['mlp_score'] for f in fits if f['probe_seed'] == s]))
        for s in sorted({f['probe_seed'] for f in fits})}
    result['encoder_seed_mean_deltas'] = {
        str(s): float(np.mean([f['mlp_score']-f['ridge_score'] for f in fits if f['encoder_seed'] == s]))
        for s in sorted({f['encoder_seed'] for f in fits})}
    # Variation across encoder seeds is separate from athlete-cluster uncertainty.
    encoder_means = [np.mean([f['mlp_score'] for f in fits if f['encoder_seed'] == s]) for s in range(3)]
    result['encoder_seed_mlp_score_sample_sd'] = float(np.std(encoder_means, ddof=1))
    result['encoder_seed_ridge_score_sample_sd'] = float(np.std([
        np.mean([f['ridge_score'] for f in fits if f['encoder_seed'] == s]) for s in range(3)], ddof=1))
    checks = {'mean_relative_improvement_at_least_1_percent': result['relative_improvement'][-1] >= .01,
              'all_encoder_seed_mean_deltas_negative': all(x < 0 for x in result['encoder_seed_mean_deltas'].values()),
              'paired_delta_ci_below_zero': result['delta_ci'][-1][1] < 0,
              'no_variable_over_5_percent_worse': min(result['relative_improvement'][:7]) >= -.05}
    result['development_promotion_checks'] = checks
    result['development_heuristic_passed'] = all(checks.values())
    result['robust_across_tested_probe_seeds'] = (len(result['probe_seed_means']) == 3 and
        all(x < result['ridge'][-1] for x in result['probe_seed_means'].values()) and result['delta_ci'][-1][1] < 0)
    return result


def run_fit(bundle, probe_seed, target_mean, target_scale, config, output):
    record, ridge = bundle['record'], bundle['ridge']
    train, val = bundle['train'], bundle['validation']
    x = (train['prediction'].astype(float)-ridge['feature_mean'])/ridge['feature_scale']
    vx = (val['prediction'].astype(float)-ridge['feature_mean'])/ridge['feature_scale']
    directory = output/record['variant']/f"encoder_seed_{record['seed']}"/f'probe_seed_{probe_seed}'
    directory.mkdir(parents=True, exist_ok=False)
    model, checkpoint, history = train_probe(x, train['truth'], train['athlete_id'], vx, val['truth'], val['athlete_id'],
        target_mean, target_scale, Stage1ProbeConfig(**config['mlp']), probe_seed)
    prediction = predict_probe(model, vx, target_mean, target_scale)
    checkpoint.update({'variant': record['variant'], 'encoder_seed': record['seed'], 'encoder_epoch': record['epoch'],
        'encoder_checkpoint_sha256': record['checkpoint_sha256'], 'representation_type': 'prediction',
        'feature_mean': ridge['feature_mean'].tolist(), 'feature_scale': ridge['feature_scale'].tolist(),
        'target_mean': target_mean.tolist(), 'target_scale': target_scale.tolist(), 'frozen_after_selection': True})
    torch.save(checkpoint, directory/'selected_mlp.pt')
    reloaded = torch.load(directory/'selected_mlp.pt', weights_only=True, map_location='cpu')
    replay_model = FrozenLatentMLP()
    replay_model.load_state_dict(reloaded['model_state'])
    replay_model.requires_grad_(False)
    replay = predict_probe(replay_model, vx, np.array(reloaded['target_mean']), np.array(reloaded['target_scale']))
    require(np.array_equal(prediction, replay), 'Selected MLP checkpoint reload mismatch')
    require(not any(p.requires_grad for p in model.parameters()), 'Selected MLP is not frozen')
    pd.DataFrame(history).to_csv(directory/'history.csv', index=False)
    frame = pd.DataFrame({k: val[k] for k in ('window_id', 'athlete_id', 'target_date')})
    for i, variable in enumerate(VARIABLES):
        frame['truth_'+variable] = val['truth'][:, i]
        frame['prediction_'+variable] = prediction[:, i]
        frame['ridge_'+variable] = bundle['reference'][:, i]
    frame.to_csv(directory/'predictions_validation.csv', index=False)
    _, errors = athlete_mae(val['truth'], prediction, val['athlete_id'])
    _, ridge_errors = athlete_mae(val['truth'], bundle['reference'], val['athlete_id'])
    score = score_matched_forecasts(val['truth'], prediction, val['athlete_id'], target_scale)
    require(score == checkpoint['validation_score'], 'Selected score changed after reload')
    result = {'variant': record['variant'], 'encoder_seed': record['seed'], 'probe_seed': probe_seed,
              'encoder_epoch': record['epoch'], 'selected_mlp_epoch': checkpoint['epoch'], 'epochs_run': len(history),
              'mlp_score': score, 'ridge_score': record['selected_score'],
              'relative_improvement': 1-score/record['selected_score'], 'checkpoint_reload_exact': True,
              'directory': str(directory.relative_to(output)), 'model_errors': errors, 'ridge_errors': ridge_errors}
    write_json(directory/'metrics.json', {k: v for k, v in result.items() if not k.endswith('_errors')})
    print(f"{record['variant']} encoder={record['seed']} probe={probe_seed}: epoch={checkpoint['epoch']}/{len(history)} "
          f"MLP={score:.9f} Ridge={record['selected_score']:.9f} gain={result['relative_improvement']:.2%}", flush=True)
    return result


def write_review(output, summaries, fits):
    lines = ['# SYNTH Stage-1 frozen-representation probe audit', '',
        'Development results only. Ridge remains the primary reference. The MLP was trained on frozen predicted-future latents, selected by development MAE, then frozen.', '',
        '| Variant / probe seeds | Ridge MAE | MLP MAE | Relative improvement | Paired 95% delta interval |',
        '|---|---:|---:|---:|---|']
    for variant, stages in summaries.items():
        for stage, s in stages.items():
            lo, hi = s['delta_ci'][-1]
            lines.append(f"| {variant} / {stage} | {s['ridge'][-1]:.6f} | {s['model'][-1]:.6f} | {s['relative_improvement'][-1]:.2%} | [{lo:.6f}, {hi:.6f}] |")
    lines += ['', 'Lower MAE is better. Delta = MLP minus Ridge. Scores average individual-model errors, not ensemble predictions.', '',
        '## Fixed-seed results', '', '| Variant | Encoder seed | Probe seed | Selected epoch / run | MLP MAE | Gain vs Ridge |', '|---|---:|---:|---:|---:|---:|']
    for f in fits:
        lines.append(f"| {f['variant']} | {f['encoder_seed']} | {f['probe_seed']} | {f['selected_mlp_epoch']} / {f['epochs_run']} | {f['mlp_score']:.6f} | {f['relative_improvement']:.2%} |")
    for variant, stages in summaries.items():
        lines += ['', f'## {variant}', '']
        base = stages['probe_seed_0']
        lines += [f"Initial development promotion heuristic passed: **{base['development_heuristic_passed']}**."]
        for name, passed in base['development_promotion_checks'].items():
            lines.append(f'- {name}: {passed}')
        final = stages.get('probe_seeds_0_1_2', base)
        lines += ['', f"Fixed probe-seed sensitivity completed: **{len(final['probe_seed_means']) == 3}**.",
                  f"Favorable across tested probe seeds with pooled paired CI below zero: **{final['robust_across_tested_probe_seeds']}**.", '',
                  '| Variable | Ridge equal-athlete raw MAE | MLP equal-athlete raw MAE | Relative improvement |',
                  '|---|---:|---:|---:|']
        for i, variable in enumerate(VARIABLES):
            lines.append(f"| {variable} | {final['ridge'][i]:.6f} | {final['model'][i]:.6f} | {final['relative_improvement'][i]:.2%} |")
    lines += ['', '## Interpretation and limits', '',
        '- The 1% criterion is a development promotion heuristic, not a scientific success threshold.',
        '- This experiment changes only the supervised probe. It cannot demonstrate improved JEPA representations, a need for 64 dimensions, or better held-out generalization.',
        '- The existing validation period selected V0 encoders/Ridge and now selects MLP epochs. Selection optimism remains. No genuinely new held-out evaluation is available here.',
        '- Bootstrap intervals resample 47 whole athletes with paired errors across fixed models. They do not correct for selection, shared team/calendar shocks, or population uncertainty over encoder/probe training.',
        '- Probe seeds 1 and 2 are triggered by at least 1% mean gain at probe seed 0. No best seed is selected; all triggered fits are reported.',
        '- The fixed MLP uses weighted MSE for fitting and equal-athlete standardized MAE for selection. A failure applies to this readout and budget, not all nonlinear probes.',
        '- No encoder was instantiated or retrained. Historical exact replay evidence and current source/checkpoint/cache hashes establish provenance; this run does not repeat neural inference.',
        '- Consumed final-test artifacts were not opened. Stage 2 has not begun.', '',
        '## Review stopping point', '', 'Review these Stage-1 results before authorizing any Stage-2 change. See summary.json, fit_scores.csv, preflight.json, provenance.json and verification_report.json for machine-readable evidence.', '']
    (output/'STAGE1_REVIEW.md').write_text('\n'.join(lines), encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
    parser.add_argument('--output', type=Path, default=OUTPUT_ROOT/'run_001')
    parser.add_argument('--preflight-only', action='store_true')
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding='utf-8'))
    validate_settings(config)
    output = validate_output_path(args.output)
    source_paths = [Path(__file__), *sorted((REPO/'synth_v1').glob('*.py')),
                    REPO/'tools/verify_v1_stage1_artifacts.py', REPO/'docs/V1_STAGE1_PROTOCOL.md',
                    *sorted((REPO/'tests').glob('test_v1_stage1_*.py'))]
    new_source_hashes = {str(p): sha256(p) for p in source_paths}
    config_digest = sha256(args.config)
    bundles, target_mean, target_scale, manifests, preflight = verify_stage1_inputs(config)
    print('Preflight passed: six frozen V0 encoders; train/validation only; saved Ridge scores reproduced.', flush=True)
    if args.preflight_only:
        return
    output.mkdir(parents=True, exist_ok=False)
    write_config_snapshot(args.config, output/'approved_config.json')
    write_json(output/'preflight.json', preflight)
    provenance = {'started_utc': datetime.now(timezone.utc).isoformat(), 'config_sha256': config_digest,
        'config_path': str(args.config.resolve()), 'stage1_source_hashes': new_source_hashes,
        'python': sys.version, 'executable': sys.executable, 'torch': torch.__version__, 'numpy': np.__version__,
        'pandas': pd.__version__, 'platform': platform.platform(), 'device': 'cpu', 'compute_threads': 1,
        'deterministic_algorithms': True, 'training_dtype': 'float32', 'scaling_and_metrics_dtype': 'float64',
        'encoder_execution': False, 'consumed_test_accessed': False, 'parameters_per_mlp': 775}
    write_json(output/'provenance.json', provenance)
    fits, summaries = [], {}
    for variant in ('both', 'wellness_only'):
        selected = sorted([b for b in bundles if b['record']['variant'] == variant], key=lambda b: b['record']['seed'])
        baseline = [run_fit(b, 0, target_mean, target_scale, config, output) for b in selected]
        fits.extend(baseline)
        initial = summarize(baseline, target_scale, config)
        summaries[variant] = {'probe_seed_0': initial}
        if initial['relative_improvement'][-1] >= config['promotion']['relative_improvement']:
            print(f'{variant}: fixed sensitivity trigger met; running probe seeds 1 and 2.', flush=True)
            extra = [run_fit(b, s, target_mean, target_scale, config, output)
                     for s in config['sensitivity_seeds'] for b in selected]
            fits.extend(extra)
            summaries[variant]['probe_seeds_0_1_2'] = summarize(baseline+extra, target_scale, config)
        else:
            print(f'{variant}: fixed sensitivity trigger not met.', flush=True)
        write_json(output/'summary.json', summaries)
    public_fits = [{k: v for k, v in f.items() if not k.endswith('_errors')} for f in fits]
    pd.DataFrame(public_fits).to_csv(output/'fit_scores.csv', index=False)
    check_identities(preflight['input_hashes'])
    check_identities(new_source_hashes)
    require(sha256(args.config) == config_digest, 'Configuration changed during run')
    provenance.update({'finished_utc': datetime.now(timezone.utc).isoformat(), 'frozen_input_hashes_unchanged': True,
                       'stage1_source_hashes_unchanged': True, 'fits_completed': len(fits)})
    write_json(output/'provenance.json', provenance)
    write_review(output, summaries, public_fits)
    print(f'Stage 1 complete. Verify saved artifacts, then review {output / "STAGE1_REVIEW.md"}. Stop before Stage 2.', flush=True)


if __name__ == '__main__':
    main()
