"""Thin wrapper around the frozen primary metric (PREREGISTRATION_v1 section 6).

score() IS synth_v1.stage1_metrics.score_matched_forecasts; athlete_composites() uses the frozen
athlete_mae; per_variable() uses the frozen calendar_metrics.athlete_errors. Equivalence with the
frozen level_metrics is tested in tests/test_metric.py.
"""
import numpy as np

from ._frozen import calendar_metrics, stage1_metrics


def score(truth, prediction, ids, sd):
    """Equal-athlete standardized MAE: mean over 7 vars of (mean over athletes of athlete MAE) / SD."""
    return stage1_metrics.score_matched_forecasts(truth, prediction, ids, sd)


def athlete_composites(truth, prediction, ids, sd):
    """(sorted athlete ids, per-athlete composite = mean_v athlete_MAE_v / SD_v). Mean over athletes == score()."""
    athletes, mae = stage1_metrics.athlete_mae(truth, prediction, ids)
    return athletes, (mae / np.asarray(sd, float)[None, :]).mean(1)


def window_composites(truth, prediction, sd):
    """Per-window composite mean_v |e_v| / SD_v (linear, so weighted athlete means reproduce the metric)."""
    return (np.abs(np.asarray(prediction, float) - np.asarray(truth, float)) / np.asarray(sd, float)[None, :]).mean(1)


def per_variable(truth, prediction, ids, sd):
    """Per-variable equal-athlete MAE / SD (descriptive), via the frozen athlete_errors."""
    _, mae, _ = calendar_metrics.athlete_errors(np.asarray(truth, float), np.asarray(prediction, float), np.asarray(ids))
    return mae.mean(0) / np.asarray(sd, float)
