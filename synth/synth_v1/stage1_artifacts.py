"""Strict train/validation artifact boundary. Never loads a V0 neural model."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .stage1_metrics import score_matched_forecasts
from .stage1_probe import athlete_weights

REPO = Path(__file__).resolve().parents[1]
WORKSPACE = REPO.parent
V0_ROOT = WORKSPACE/'analysis/jepa_attention_h7'
BASELINE_ROOT = WORKSPACE/'analysis/baselines_h7'
OUTPUT_ROOT = WORKSPACE/'analysis/v1/stage1_probe_audit'
VARIABLES = ['readiness', 'fatigue', 'sleep_duration', 'sleep_quality', 'stress', 'soreness', 'mood']
SOURCE_NAMES = ['run_jepa_attention.py', 'run_supervised_attention.py', 'run_supervised_mlp.py',
                'tests/test_jepa_attention.py', 'tools/verify_jepa_artifacts.py'] + [
    'synth_v0/'+n+'.py' for n in ['jepa_attention', 'jepa_probes', 'jepa_training',
    'supervised_attention', 'supervised_gru', 'supervised_mlp', 'mlp_data', 'calendar_features',
    'calendar_baselines', 'calendar_metrics', 'calendar_pipeline', 'soccermon']]
COMMON_NAMES = ['protocol.json', 'training_config.json', 'checkpoint_manifest.json',
                'verification.json', 'artifact_validation.json', 'normalization.json',
                'train_window_manifest.csv', 'validation_window_manifest.csv', 'seed_scores.csv']


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def key_hash(keys):
    return hashlib.sha256('\n'.join(np.asarray(keys, str)).encode()).hexdigest()


def validate_output_path(path, must_be_new=True):
    path = Path(path).absolute()
    # Compare resolved destination to the literal approved root, catching junction escapes.
    require(path.resolve().is_relative_to(OUTPUT_ROOT.absolute()) and path.resolve() != OUTPUT_ROOT.absolute(),
            'Output must be a new run directory inside analysis/v1/stage1_probe_audit')
    if must_be_new:
        require(not path.exists(), 'Refusing to overwrite an existing run')
    return path


def input_registry(config):
    """Validate every pathname before hashing or opening any experiment input."""
    require(Path(config['input_root']) == V0_ROOT and Path(config['baseline_root']) == BASELINE_ROOT,
            'Only the pinned V0 development roots are permitted')
    require(Path(config['output_root']) == OUTPUT_ROOT, 'Unexpected output root')
    require(config['variables'] == VARIABLES, 'Target ordering changed')
    identity = config['identity']
    source = {str(REPO/p) for p in SOURCE_NAMES}
    common = {str(V0_ROOT/p) for p in COMMON_NAMES} | {str(BASELINE_ROOT/f'{s}_tensors.npz') for s in ('train', 'validation')}
    require(set(identity['source_hashes']) == source and set(identity['common_hashes']) == common,
            'Unexpected input path in source/common allowlist')
    registry = {**identity['source_hashes'], **identity['common_hashes']}
    records = identity['records']
    require(len(records) == 6 and {(r['variant'], r['seed']) for r in records} ==
            {(v, s) for v in ('both', 'wellness_only') for s in range(3)}, 'Expected the six selected V0 encoders')
    for record in records:
        root = V0_ROOT/record['variant']/f"seed_{record['seed']}"
        pairs = [(record['checkpoint_path'], root/'best_checkpoint.pt', record['checkpoint_sha256']),
                 (record['reference_predictions'], root/'predictions_validation.csv', record['reference_predictions_sha256']),
                 (record['ridge']['path'], root/'selected_prediction_probe.npz', record['ridge']['sha256']),
                 (record['ridge']['equivalent_probe_path'], root/'probe_prediction.npz', record['ridge']['equivalent_probe_sha256'])]
        require(len(record['representations']) == 2 and {x['split'] for x in record['representations']} == {'train', 'validation'},
                'Only train/validation representations are allowed')
        for item in record['representations']:
            require(item['member'] == 'prediction', 'Only predicted-future latents are forecast inputs')
            pairs.append((item['path'], root/f"representations_{item['split']}.npz", item['sha256']))
        for supplied, expected, digest in pairs:
            require(Path(supplied) == expected, 'Unexpected/forbidden experiment input path')
            registry[supplied] = digest
    for path in registry:
        require(Path(path).resolve() == Path(path).absolute(), 'Input redirects outside its pinned location')
    return registry


def check_identities(registry):
    actual = {path: sha256(path) for path in registry}
    changed = [p for p in registry if registry[p] != actual[p]]
    require(not changed, f'Frozen input identity mismatch: {changed}')
    return actual


def validate_keys(data, manifest, split, expected):
    require(split in ('train', 'validation'), 'Only train and validation are permitted')
    n = expected['rows']
    keys, ids = np.asarray(data['window_id'], str), np.asarray(data['athlete_id'], str)
    dates = np.asarray(data['target_date'], dtype='datetime64[D]')
    require(len(keys) == n and len(set(keys)) == n and len(manifest) == n, 'Duplicate or mismatched row keys')
    require(key_hash(keys) == expected['ordered_window_id_sha256'], 'Ordered forecast-key identity changed')
    require(np.array_equal(keys, manifest.window_id.to_numpy(str)) and np.array_equal(ids, manifest.athlete_id.to_numpy(str)),
            'Manifest key/athlete mismatch')
    require(np.array_equal(dates, pd.to_datetime(manifest.target_date).to_numpy('datetime64[D]')), 'Manifest date mismatch')
    require(manifest.split.eq('train' if split == 'train' else 'val').all(), 'Wrong split label')
    bounds = ('2020-01-01', '2021-06-30') if split == 'train' else ('2021-07-08', '2021-09-30')
    require(np.all((dates >= np.datetime64(bounds[0])) & (dates <= np.datetime64(bounds[1]))), 'Forbidden split dates')
    require([str(dates.min()), str(dates.max())] == expected['dates'] and len(set(ids)) == expected['athletes'], 'Split coverage changed')


def load_prediction_latents(item, manifest, expected):
    require(item['split'] in ('train', 'validation') and item['member'] == 'prediction', 'Forbidden latent input')
    with np.load(item['path'], allow_pickle=False) as z:
        # Explicit member reads: context and EMA target are never loaded.
        data = {k: z[k].copy() for k in ('prediction', 'truth', 'window_id', 'athlete_id', 'target_date')}
    require(data['prediction'].shape == (expected['rows'], 16) and data['prediction'].dtype == np.float32,
            'Expected cached float32 [N,16] predicted-future latents')
    require(data['truth'].shape == (expected['rows'], 7) and all(np.isfinite(data[k]).all() for k in ('prediction', 'truth')),
            'Invalid latent/label arrays')
    validate_keys(data, manifest, item['split'], expected)
    return data


def load_ridge_reference(record, train, validation, scale):
    with np.load(record['ridge']['path'], allow_pickle=False) as z:
        ridge = {k: z[k].copy() for k in ('feature_mean', 'feature_scale', 'coefficients', 'intercept', 'alphas', 'fit_rows', 'fit_window_sha256')}
    require(int(ridge['fit_rows']) == len(train['truth']) and str(ridge['fit_window_sha256']) == key_hash(train['window_id']),
            'Ridge scaler fit keys are not this training split')
    x, weights = np.asarray(train['prediction'], float), athlete_weights(train['athlete_id'])
    mean = np.average(x, axis=0, weights=weights)
    sd = np.sqrt(np.average((x-mean)**2, axis=0, weights=weights))
    expected_scale = np.where(sd >= 1e-6, sd, 1.)
    require(np.array_equal(mean, ridge['feature_mean']) and np.array_equal(expected_scale, ridge['feature_scale']),
            'Frozen latent scaler does not exactly reproduce training-only statistics')
    require(np.array_equal(ridge['alphas'], record['ridge']['alphas']), 'Selected Ridge alphas changed')
    frame = pd.read_csv(record['reference_predictions'], float_precision='round_trip')
    require(len(frame) == len(validation['truth']) and frame.probe.eq('prediction').all() and
            frame.variant.eq(record['variant']).all() and frame.seed.eq(record['seed']).all(), 'Wrong Ridge reference')
    for key in ('window_id', 'athlete_id'):
        require(np.array_equal(frame[key].to_numpy(str), validation[key]), 'Ridge forecast keys differ')
    require(np.array_equal(pd.to_datetime(frame.target_date).to_numpy('datetime64[D]'), validation['target_date']), 'Ridge dates differ')
    truth = frame[['truth_'+v for v in VARIABLES]].to_numpy(float)
    prediction = frame[['prediction_'+v for v in VARIABLES]].to_numpy(float)
    require(np.array_equal(truth, validation['truth']), 'Ridge labels differ')
    replay = ((validation['prediction'].astype(float)-mean)/expected_scale)@ridge['coefficients']+ridge['intercept']
    require(np.allclose(replay, prediction, rtol=0, atol=1e-12), 'Saved Ridge prediction replay mismatch')
    score = score_matched_forecasts(truth, prediction, validation['athlete_id'], scale)
    require(abs(score-record['selected_score']) < 1e-12, 'Saved selected Ridge metric does not reproduce')
    return ridge, prediction


def verify_stage1_inputs(config):
    registry = input_registry(config)
    check_identities(registry)
    normalizer = json.loads((V0_ROOT/'normalization.json').read_text())
    mean = np.array([normalizer['features'][v]['mean'] for v in VARIABLES])
    scale = np.array([normalizer['features'][v]['scale'] for v in VARIABLES])
    historical = json.loads((V0_ROOT/'artifact_validation.json').read_text())
    checkpoints = json.loads((V0_ROOT/'checkpoint_manifest.json').read_text())
    require(historical['test_evaluation_performed'] is False, 'Unexpected historical development verification')
    manifests, labels = {}, {}
    for split in ('train', 'validation'):
        manifests[split] = pd.read_csv(V0_ROOT/f'{split}_window_manifest.csv')
        with np.load(BASELINE_ROOT/f'{split}_tensors.npz', allow_pickle=False) as z:
            labels[split] = {k: z[k].copy() for k in ('y_raw', 'window_id', 'athlete_id', 'target_date')}
        validate_keys(labels[split], manifests[split], split, config['identity']['splits'][split])
    require(not set(labels['train']['window_id']) & set(labels['validation']['window_id']), 'Train/validation overlap')
    loaded, checks = [], []
    for record in config['identity']['records']:
        saved = next(x for x in checkpoints if (x['variant'], x['seed']) == (record['variant'], record['seed']))
        old = next(x for x in historical['checks'] if (x['variant'], x['seed']) == (record['variant'], record['seed']))
        require(saved['best_epoch'] == old['best_epoch'] == record['epoch'] and saved['sha256'] == record['checkpoint_sha256'],
                'Selected encoder checkpoint/epoch mismatch')
        require(saved['representations_reload_exact'] and saved['checkpoint_reload_exact'] and old['representations'] == 'exact',
                'Missing historical exact neural replay evidence')
        splits = {}
        for item in record['representations']:
            split = item['split']
            splits[split] = load_prediction_latents(item, manifests[split], config['identity']['splits'][split])
            require(np.array_equal(splits[split]['truth'], labels[split]['y_raw']), 'Cached labels differ from frozen tensors')
        ridge, reference = load_ridge_reference(record, splits['train'], splits['validation'], scale)
        loaded.append({'record': record, **splits, 'ridge': ridge, 'reference': reference})
        checks.append({'variant': record['variant'], 'encoder_seed': record['seed'], 'encoder_epoch': record['epoch'],
                       'hashes_keys_labels_scalers': 'passed', 'saved_ridge_replay_and_metric': 'passed',
                       'historical_neural_replay': 'exact (existing evidence; no new encoder inference)'})
    return loaded, mean, scale, manifests, {'checks': checks, 'input_hashes': registry,
        'consumed_test_accessed': False, 'encoder_loaded_or_executed': False,
        'loaded_representation_member': 'prediction', 'status': 'passed'}
