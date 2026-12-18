"""Read only frozen train/validation tensor packs; never call the old broad loader."""
import json
import numpy as np
import pandas as pd
from .config import BASELINE_ROOT, JEPA_ROOT
from .artifacts import require
from synth_v0.calendar_features import CalendarWindows, DayStandardizer
from synth_v0.jepa_probes import check_keys


def validate_pack(windows, manifest, scaler, split):
    check_keys(windows, manifest, split)
    n = len(manifest)
    shapes = {'training': (n,7,6), 'wellness': (n,7,14), 'metadata': (n,7,6),
              'training_present': (n,7), 'wellness_present': (n,7), 'y_raw': (n,7),
              'y_standardized': (n,7), 'target_wellness': (n,14), 'history_raw': (n,7,7)}
    for name,shape in shapes.items():
        require(getattr(windows,name).shape == shape, f'Invalid {name} shape')
    for name in ('training','wellness','metadata','y_raw','y_standardized','target_wellness'):
        require(np.isfinite(getattr(windows,name)).all(), f'Nonfinite {name}')
    for x,start in [(windows.training,3),(windows.wellness,7)]:
        masks = x[:,:,start:]
        require(np.isin(masks,[0,1]).all(), 'Nonbinary validity mask')
        require((x[:,:,:start][masks == 0] == 0).all(), 'Missing value not zero after scaling')
    meta = windows.metadata
    require(np.isin(meta[:,:,:4],[0,1]).all() and ((meta[:,:,4:]>=0)&(meta[:,:,4:]<=1)).all(), 'Invalid metadata')
    require(np.array_equal(windows.training_present,meta[:,:,0].astype(bool)) and
            np.array_equal(windows.wellness_present,meta[:,:,1].astype(bool)), 'Presence mismatch')
    require(np.array_equal(windows.wellness_present, windows.wellness[:,:,7:].any(2)), 'Wellness presence semantics changed')
    require(np.array_equal(windows.training_present,windows.training[:,:,3].astype(bool)), 'Training report/count mask mismatch')
    require((windows.training[~windows.training_present] == 0).all(), 'Unknown training treated as observed')
    require(np.array_equal(windows.target_wellness[:,:7],windows.y_standardized) and
            (windows.target_wellness[:,7:] == 1).all(), 'Incomplete/malformed future target')
    require(np.allclose((windows.y_raw-scaler.wellness_mean)/scaler.wellness_scale,windows.y_standardized,atol=1e-12,rtol=0), 'Target scaler mismatch')
    require(np.array_equal(np.isfinite(windows.history_raw),windows.wellness[:,:,7:].astype(bool)), 'Raw history masks mismatch')
    require(np.allclose(np.where(np.isfinite(windows.history_raw),(windows.history_raw-scaler.wellness_mean)/scaler.wellness_scale,0),windows.wellness[:,:,:7],atol=1e-12,rtol=0), 'History scaling mismatch')
    require(np.array_equal(windows.training_present_cohort,manifest.cohort_training_present.to_numpy(bool)), 'Cohort mismatch')
    require(np.array_equal(windows.training_present_cohort,windows.training_present.any(1)), 'Training-present cohort changed')
    dates = windows.target_date.astype('datetime64[D]')
    for i in range(1,8):
        observed = pd.to_datetime(manifest[f'history_{i:02d}_date']).to_numpy('datetime64[D]')
        require(np.array_equal(observed,dates-np.timedelta64(8-i,'D')), 'History is not seven causal calendar days')
    require(np.array_equal(windows.team,manifest.team.to_numpy(str)), 'Team key mismatch')


def load_development():
    scaler = DayStandardizer.from_dict(json.loads((JEPA_ROOT/'normalization.json').read_text()))
    require(scaler.provenance['unique_calendar_rows'] == 18613 and len(scaler.provenance['fit_athlete_ids']) == 46 and
            scaler.provenance['permitted_date_range'] == ['2020-01-01','2021-06-30'] and scaler.provenance['fold'] is None,
            'Normalization fitting population changed')
    result = {}
    for split,n,a in [('train',11775,45),('validation',2607,47)]:
        manifest = pd.read_csv(JEPA_ROOT/f'{split}_window_manifest.csv')
        with np.load(BASELINE_ROOT/f'{split}_tensors.npz',allow_pickle=False) as z:
            windows = CalendarWindows(**{k:z[k].copy() for k in CalendarWindows.__dataclass_fields__})
        validate_pack(windows,manifest,scaler,split)
        require(len(manifest) == n and len(np.unique(windows.athlete_id)) == a, 'Development population mismatch')
        result[split] = (windows,manifest)
    require(not set(result['train'][0].window_id)&set(result['validation'][0].window_id),'Split overlap')
    return result,scaler
