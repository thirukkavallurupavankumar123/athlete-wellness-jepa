"""Validation-only numeric guards; identities/keys remain exact."""
from contextlib import contextmanager
from contextvars import ContextVar

import numpy as np

from .calendar_baselines import equal_athlete_mae
from .soccermon import WELLNESS

PREDICTION_ATOL_STANDARDIZED = 1e-6
PRIMARY_METRIC_ATOL = 1e-10
POLICY = {
    'version':'float32-validation-reproducibility-v1',
    'prediction_atol_standardized':PREDICTION_ATOL_STANDARDIZED,
    'prediction_rtol':0.,
    'primary_metric_atol':PRIMARY_METRIC_ATOL,
    'primary_metric_rtol':0.,
    'identity':'checkpoint, scaler, config, manifest and source hashes exact; forecast keys/IDs/dates exact',
    'inference':'preserve original reload requires_grad flags; eval/no-grad; historical CPU float32 batch128 ordered inputs',
    'baseline_float64_prediction_atol':1e-12,
    'justification':'seed0 forced gradient-flag change gave max3.129243850708008e-7 standardized drift and 5.558908888758651e-11 primary metric drift; original flags restore exact predictions',
}
_DIAGNOSTIC = ContextVar('validation_only_diagnostic',default=False)


@contextmanager
def validation_diagnostic():
    token = _DIAGNOSTIC.set(True)
    try:
        yield
    finally:
        _DIAGNOSTIC.reset(token)


def reject_test_during_diagnostic():
    if _DIAGNOSTIC.get():
        raise ValueError('Final test gathering/scoring/evaluation is blocked during validation diagnostics')


def difference_stats(current, saved):
    delta = np.abs(np.asarray(current,dtype=float)-np.asarray(saved,dtype=float))
    return {'max_absolute_difference':float(delta.max()),'mean_absolute_difference':float(delta.mean()),
            'median_absolute_difference':float(np.median(delta)),
            'p99_absolute_difference':float(np.quantile(delta,.99)),
            'count_gt_1e_8':int((delta>1e-8).sum()),'count_gt_1e_7':int((delta>1e-7).sum()),
            'count_gt_1e_6':int((delta>1e-6).sum()),'values_compared':int(delta.size)}


def verify_validation_forecasts(windows, scaler, saved, prediction, saved_score):
    dates = windows.target_date.astype('datetime64[D]')
    if not np.all((dates>=np.datetime64('2021-07-08')) & (dates<=np.datetime64('2021-09-30'))):
        raise ValueError('Reproducibility diagnostics accept validation targets only; final test prohibited')
    if saved.window_id.duplicated().any() or list(saved.window_id)!=list(windows.window_id) or not np.array_equal(saved.athlete_id.to_numpy(str),windows.athlete_id) or not np.array_equal(saved.target_date.to_numpy(str),windows.target_date.astype(str)):
        raise ValueError('Saved validation forecast keys/IDs/dates must match exactly')
    actual = saved[[f'truth_{v}' for v in WELLNESS]].to_numpy(float)
    old = saved[[f'prediction_{v}' for v in WELLNESS]].to_numpy(float)
    prediction = np.asarray(prediction,dtype=float)
    if prediction.shape!=windows.y_raw.shape or not np.isfinite(prediction).all() or not np.isfinite(old).all():
        raise ValueError('Malformed or nonfinite validation predictions')
    if not np.allclose(actual,windows.y_raw,rtol=0,atol=1e-12):
        raise ValueError('Saved validation truths differ from the immutable validation pack')
    normalized = (prediction-scaler.wellness_mean)/scaler.wellness_scale
    old_normalized = (old-scaler.wellness_mean)/scaler.wellness_scale
    stats = difference_stats(normalized,old_normalized)
    if stats['max_absolute_difference']>PREDICTION_ATOL_STANDARDIZED:
        raise ValueError('Validation prediction drift exceeds standardized absolute tolerance')
    old_metric = float((equal_athlete_mae(windows.y_raw,old,windows.athlete_id)/scaler.wellness_scale).mean())
    metric = float((equal_athlete_mae(windows.y_raw,prediction,windows.athlete_id)/scaler.wellness_scale).mean())
    if not np.isfinite(saved_score) or abs(old_metric-saved_score)>PRIMARY_METRIC_ATOL or abs(metric-saved_score)>PRIMARY_METRIC_ATOL:
        raise ValueError('Validation primary metric drift exceeds strict absolute tolerance')
    return {'standardized_prediction_difference':stats,'raw_prediction_difference':difference_stats(prediction,old),
            'saved_validation_MAE':float(saved_score),'saved_CSV_recomputed_MAE':old_metric,
            'recomputed_validation_MAE':metric,'metric_absolute_difference':abs(metric-saved_score),
            'metric_relative_difference':abs(metric-saved_score)/abs(saved_score) if saved_score else 0.,
            'keys_match_exactly':True,'status':'passed'}
