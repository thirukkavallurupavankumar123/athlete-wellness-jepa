"""Non-neural baselines. All statistics come from the training split only.

Fallback chain for history-based baselines (so every baseline is evaluated on
exactly the same samples): value in window -> last observed in window (LOCF)
-> athlete train mean -> global train mean. Coverage of the *strict* version is
reported so fallbacks are visible.
"""
from __future__ import annotations

import warnings
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .config import WELLNESS_VARS
from .data import WindowArrays
from .probes import fit_linear_probe

W = list(WELLNESS_VARS)


def athlete_train_means(day: pd.DataFrame, fit_mask: np.ndarray) -> Tuple[pd.DataFrame, np.ndarray]:
    d = day.loc[fit_mask]
    return d.groupby("athlete_id")[W].mean(), d[W].mean().to_numpy()


def athlete_mean_prediction(athlete_ids: np.ndarray, ath_means: pd.DataFrame, global_mean: np.ndarray) -> np.ndarray:
    pred = ath_means.reindex(athlete_ids).to_numpy(float)
    return np.where(np.isnan(pred), global_mean[None, :], pred)


def locf(hist: np.ndarray) -> np.ndarray:
    """Last observed value in the window, per variable. hist (n, H, 7)."""
    pred = hist[:, -1].copy()
    for k in range(hist.shape[1] - 2, -1, -1):
        pred = np.where(np.isnan(pred), hist[:, k], pred)
    return pred


def _fill(pred: np.ndarray, *fallbacks: np.ndarray) -> np.ndarray:
    out = pred.copy()
    for fb in fallbacks:
        out = np.where(np.isnan(out), fb, out)
    return out


def history_baselines(wa: WindowArrays, ath_means: pd.DataFrame, global_mean: np.ndarray,
                      use_athlete_mean: bool = True) -> Tuple[Dict[str, np.ndarray], Dict[str, float]]:
    am = athlete_mean_prediction(wa.athlete_id, ath_means, global_mean) if use_athlete_mean \
        else np.broadcast_to(global_mean, wa.y_raw.shape).copy()
    last = locf(wa.hist_y_raw)
    preds = {"athlete_mean" if use_athlete_mean else "population_mean": am}
    preds["persistence"] = _fill(wa.hist_y_raw[:, -1], last, am)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        for k in (3, 7):
            preds[f"rolling_mean_{k}d"] = _fill(np.nanmean(wa.hist_y_raw[:, -k:], axis=1), last, am)
    coverage = {
        "persistence_strict_yesterday": float(np.mean(~np.isnan(wa.hist_y_raw[:, -1]).any(1))),
        "any_wellness_in_window": float(np.mean(~np.isnan(last).all(1))),
        "athlete_has_train_mean": float(np.mean(~ath_means.reindex(wa.athlete_id).isna().all(1).to_numpy())),
    }
    return preds, coverage


def ridge_baseline(tr: WindowArrays, va: WindowArrays, alphas: Sequence[float], y_scale: np.ndarray):
    probe = fit_linear_probe(tr.flat_features(), tr.y_raw, va.flat_features(), va.y_raw, alphas, y_scale)
    return probe
