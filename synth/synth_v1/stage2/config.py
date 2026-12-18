"""Fixed, approved Stage-2 settings; no tuning or Stage-3 entrypoint."""
from pathlib import Path
import json

REPO = Path(__file__).resolve().parents[2]
WORKSPACE = REPO.parent
OUTPUT_ROOT = WORKSPACE/'analysis/v1/stage2_capacity'
STAGE1_ROOT = WORKSPACE/'analysis/v1/stage1_probe_audit/run_002'
JEPA_ROOT = WORKSPACE/'analysis/jepa_attention_h7'
BASELINE_ROOT = WORKSPACE/'analysis/baselines_h7'
CONFIG_ROOT = REPO/'configs/v1'
VARIABLES = ['readiness','fatigue','sleep_duration','sleep_quality','stress','soreness','mood']
TRAINING = {'learning_rate': .001, 'weight_decay': .0001, 'gradient_clip': 1.,
            'batch_size': 128, 'max_epochs': 100, 'patience': 6, 'evaluation_every': 5}
MATRIX = {'dimensions': [16,64], 'variants': ['both','wellness_only'], 'encoder_seeds': [0,1,2],
          'probe_seeds': [0,1,2], 'bootstrap_replicates': 1000, 'bootstrap_seed': 1729,
          'promotion_absolute_margin': .010, 'max_variable_deterioration': .05,
          'primary_variant': 'both', 'primary_probe': 'ridge', 'development_only': True}


def architecture(d):
    if d not in (16,64):
        raise ValueError('Unapproved dimension')
    return {'dimension': d, 'encoder_hidden': 16 if d == 16 else 32, 'heads': 2 if d == 16 else 4,
            'ffn_hidden': 2*d, 'predictor_hidden': d, 'gru_layers': 1, 'history_days': 7,
            'dropout': .1, 'ema_momentum': .99, 'variance_threshold': .5/d**.5,
            'variance_epsilon': 1e-4, 'loss_coefficients': [1,1,1],
            'covariance_coefficient': 0, 'modality_dropout': 0, 'temporal_summary': 'final_hidden',
            'training': TRAINING}


def read_config():
    matrix = json.loads((CONFIG_ROOT/'stage2_matrix.json').read_text())
    if matrix != MATRIX:
        raise ValueError('Approved run matrix changed')
    for d,name in [(16,'stage2_16d_reference.json'),(64,'stage2_64d_core.json')]:
        if json.loads((CONFIG_ROOT/name).read_text()) != architecture(d):
            raise ValueError('Approved architecture/training settings changed')
    return matrix
