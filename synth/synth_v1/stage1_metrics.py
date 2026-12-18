"""Matched equal-athlete metrics and conditional paired development intervals."""
from __future__ import annotations

import numpy as np


def athlete_mae(truth, prediction, ids):
    truth, prediction = np.asarray(truth, float), np.asarray(prediction, float)
    ids = np.asarray(ids, str)
    if truth.ndim != 2 or truth.shape[1] != 7 or truth.shape != prediction.shape or len(ids) != len(truth) or not len(ids):
        raise ValueError("Expected matching nonempty [N,7] forecasts and athlete IDs")
    if not np.isfinite(truth).all() or not np.isfinite(prediction).all():
        raise ValueError("Nonfinite forecast/label")
    athletes, inverse, counts = np.unique(ids, return_inverse=True, return_counts=True)
    sums = np.zeros((len(athletes), 7), dtype=float)
    np.add.at(sums, inverse, np.abs(prediction-truth))
    return athletes, sums/counts[:, None]


def score_matched_forecasts(truth, prediction, ids, scale):
    scale = np.asarray(scale, float)
    if scale.shape != (7,) or not np.isfinite(scale).all() or (scale <= 0).any():
        raise ValueError("Expected seven positive, finite frozen training scales")
    _, errors = athlete_mae(truth, prediction, ids)
    return float((errors.mean(0)/scale).mean())


def paired_seed_mean_intervals(model_errors, ridge_errors, scale, replicates=1000, seed=1729):
    """Inputs [fits,athletes,7]; average errors, never predictions or athlete counts.

    Caller aligns athletes and forecast keys for every fit. The same whole-athlete
    draw is used for both methods, all variables, and every fixed fitted model.
    Intervals do not account for repeated validation selection or shared time shocks.
    """
    model, ridge = np.asarray(model_errors, float), np.asarray(ridge_errors, float)
    scale = np.asarray(scale, float)
    if model.ndim != 3 or ridge.shape != model.shape or model.shape[-1] != 7 or min(model.shape) < 1:
        raise ValueError("Expected paired [fits,athletes,7] errors")
    if scale.shape != (7,) or (scale <= 0).any() or not all(np.isfinite(x).all() for x in (model, ridge, scale)):
        raise ValueError("Invalid errors/scales")
    if (model < 0).any() or (ridge <= 0).any() or replicates < 2:
        raise ValueError("MAE must be nonnegative and reference MAE positive")
    m, r = model.mean(0), ridge.mean(0)
    m = np.column_stack([m, (m/scale).mean(1)])
    r = np.column_stack([r, (r/scale).mean(1)])
    draws = np.random.default_rng(seed).integers(0, len(m), size=(replicates, len(m)))
    bm, br = m[draws].mean(1), r[draws].mean(1)
    delta, gain = bm-br, 1-bm/br
    return {"model": m.mean(0).tolist(), "ridge": r.mean(0).tolist(),
            "delta": (m-r).mean(0).tolist(),
            "relative_improvement": (1-m.mean(0)/r.mean(0)).tolist(),
            "delta_ci": np.quantile(delta, [.025, .975], axis=0).T.tolist(),
            "relative_improvement_ci": np.quantile(gain, [.025, .975], axis=0).T.tolist(),
            "athletes": len(m), "fits": len(model), "replicates": replicates, "seed": seed,
            "units": "first seven raw; ALL in frozen training SD",
            "interpretation": "conditional paired development intervals; no selection correction"}
