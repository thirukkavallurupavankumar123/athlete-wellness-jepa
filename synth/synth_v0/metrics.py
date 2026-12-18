"""Metrics.

MAE vs RMSE: wellness items are integers and very sticky, so persistence is
exactly right on most days and wins on MAE almost by construction, while
MSE-trained models/probes predict conditional means. Both MAE- and RMSE-based
skill are reported; pick the primary one BEFORE looking at test results.

Why "within-athlete" is defined this way: subtracting the same athlete mean from
both prediction and truth leaves MAE/RMSE unchanged, so "demeaned MAE" is not a
real test. Instead we report two quantities that only reward tracking
day-to-day dynamics:

  within_r2    = 1 - SSE / sum_i (y_i - mu_athlete_train)^2
                 (> 0 only if the model beats the athlete's own train mean)
  within_corr  = mean over athletes of Pearson(pred_a, y_a) on the eval split
                 (invariant to each athlete's level; a constant predictor scores 0;
                  athletes whose reported values never vary are excluded)
"""
from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd

from .config import WELLNESS_VARS

W = list(WELLNESS_VARS)


def _per_athlete_corr(y: np.ndarray, p: np.ndarray, ath: np.ndarray, min_n: int) -> float:
    vals = []
    for a in np.unique(ath):
        m = ath == a
        if m.sum() < min_n:
            continue
        ya, pa = y[m], p[m]
        if ya.std() < 1e-9:
            continue                    # undefined: athlete never varies
        if pa.std() < 1e-9:
            vals.append(0.0)            # constant prediction tracks nothing
            continue
        vals.append(float(np.corrcoef(ya, pa)[0, 1]))
    return float(np.mean(vals)) if vals else float("nan")


def _eq_athlete_mae(err: np.ndarray, ath: np.ndarray) -> float:
    return float(pd.Series(np.abs(err)).groupby(ath).mean().mean())


def evaluate(y: np.ndarray, pred: np.ndarray, ath: np.ndarray, y_scale: np.ndarray,
             pred_persistence: np.ndarray, pred_athlete_mean: np.ndarray,
             min_athlete_n: int = 10) -> pd.DataFrame:
    """Return a per-variable metrics table plus an 'ALL' row (mean over variables)."""
    rows = []
    for k, v in enumerate(W):
        e = pred[:, k] - y[:, k]
        ep = pred_persistence[:, k] - y[:, k]
        mae, mae_p = np.abs(e).mean(), np.abs(ep).mean()
        sst_within = ((y[:, k] - pred_athlete_mean[:, k]) ** 2).sum()
        eq_mae, eq_mae_p = _eq_athlete_mae(e, ath), _eq_athlete_mae(ep, ath)
        rows.append(
            {
                "var": v,
                "MAE": mae,
                "RMSE": float(np.sqrt((e ** 2).mean())),
                "MAE_std": mae / y_scale[k],
                "skill_vs_persistence": 1.0 - mae / mae_p if mae_p > 0 else np.nan,
                "rmse_skill_vs_persistence": 1.0 - np.sqrt((e ** 2).mean() / (ep ** 2).mean()) if (ep ** 2).mean() > 0 else np.nan,
                "eqA_MAE_std": eq_mae / y_scale[k],
                "eqA_skill_vs_persistence": 1.0 - eq_mae / eq_mae_p if eq_mae_p > 0 else np.nan,
                "within_r2": 1.0 - (e ** 2).sum() / sst_within if sst_within > 0 else np.nan,
                "within_corr": _per_athlete_corr(y[:, k], pred[:, k], ath, min_athlete_n),
            }
        )
    df = pd.DataFrame(rows)
    allrow = df.drop(columns=["var", "MAE", "RMSE"]).mean().to_dict()
    allrow.update({"var": "ALL", "MAE": np.nan, "RMSE": np.nan})
    return pd.concat([df, pd.DataFrame([allrow])], ignore_index=True)
