"""Frozen scientific settings; no tuning entrypoint."""
import json
from pathlib import Path
from synth_v1.stage2.config import REPO, WORKSPACE, TRAINING, VARIABLES

REFERENCE = WORKSPACE/'analysis/v1/stage2_capacity/run_002'
OUTPUT_ROOT = WORKSPACE/'analysis/v1/stage3_covariance'
CONFIG_ROOT = REPO/'configs/v1/stage3_covariance'
MANIFEST_HASHES = {
    'provenance.json': 'ff867a90889cb4f3623e0bffdfdf23cf5ae45e90a54e8663b6bde7b038ab3688',
    'artifact_hashes.json': '0fd8c035163308ea3b2fd14894b2e306621c02f081ae3186a8212c1db778b651',
    'checkpoint_manifest.json': '8c381cdc64ac96586d49f71bee0bafee6dd16963e79191dfbb9c2b8f2167f8c5',
}
EXPERIMENT = {
    'dimension': 64, 'variants': ['both','wellness_only'], 'encoder_seeds': [0,1,2],
    'probe_seeds': [0,1,2], 'jepa_fits': 6, 'mlp_fits': 18,
    'covariance': {'coefficient': .01, 'branch': 'prediction', 'normalize_eps': 1e-12,
        'scale': 8., 'correction': 1, 'off_diagonal_entries': 4032, 'reduction': 'mean_squared',
        'athlete_weighted': False, 'epsilon': 0., 'dtype': 'float32', 'singleton': 'connected_zero'},
    'training': TRAINING, 'bootstrap_replicates': 1000, 'bootstrap_seed': 1729,
    'gates': {'rank_ratio_min': 1.20, 'covariance_ratio_max': .80, 'mean_trace_ratio_min': .95,
        'preservation_margin': .002, 'max_variable_deterioration': .05, 'ridge_promotion_margin': .005},
    'primary_variant': 'both', 'primary_probe': 'ridge', 'development_only': True,
    'offline_gradient_rows': 128, 'max_jepa_steps': 55200, 'max_mlp_steps': 165600,
}

def read_config():
    if json.loads((CONFIG_ROOT/'experiment.json').read_text()) != EXPERIMENT:
        raise ValueError('Approved Stage-3A settings changed')
    if json.loads((CONFIG_ROOT/'reference_lock.json').read_text()) != MANIFEST_HASHES:
        raise ValueError('Approved reference manifest identities changed')
    return EXPERIMENT
