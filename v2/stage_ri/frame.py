"""Evaluation frame of DECISIONS 19 (protocol v2/protocols/RI.md §2). Pure functions; unit-tested.

- answer_grids: per target, training-side min..max; step 1 for the six integer scales, 1/12 hour for sleep_duration.
- round_to_answers: nearest grid value, ties to the lower value, values outside the range to the nearest end.
- RMSE: per athlete and target sqrt(mean squared error) / SD; athlete composite = mean over targets; score = mean over
  athletes (equal weight). Secondary metric, on unrounded predictions.
"""
import numpy as np

TARGETS = ("readiness", "fatigue", "sleep_duration", "sleep_quality", "stress", "soreness", "mood")
STEP = {t: 1.0 for t in TARGETS} | {"sleep_duration": 1 / 12}


def answer_grids(y_train):
    y = np.asarray(y_train, float)
    grids = []
    for k, t in enumerate(TARGETS):
        n = round(1 / STEP[t])                     # grid points per unit: 1 or 12
        lo, hi = np.round(y[:, k].min() * n), np.round(y[:, k].max() * n)
        grids.append(np.arange(lo, hi + 1) / n)
    return grids


def round_to_answers(p, grids):
    p = np.asarray(p, float)
    out = np.empty_like(p)
    for k, g in enumerate(grids):
        out[:, k] = g[np.argmin(np.abs(p[:, k, None] - g[None, :]), 1)]   # first minimum = lower value on ties
    return out


def rmse_composites(truth, pred, ids, sd):
    """(sorted athlete ids, per-athlete composite mean_v sqrt(mean sq err_v) / SD_v)."""
    e2 = (np.asarray(pred, float) - np.asarray(truth, float)) ** 2
    ids = np.asarray(ids).astype(str)
    athletes = np.unique(ids)
    comp = np.array([(np.sqrt(e2[ids == a].mean(0)) / np.asarray(sd, float)).mean() for a in athletes])
    return athletes, comp


def rmse_score(truth, pred, ids, sd):
    return float(rmse_composites(truth, pred, ids, sd)[1].mean())


def rmse_per_variable(truth, pred, ids, sd):
    e2 = (np.asarray(pred, float) - np.asarray(truth, float)) ** 2
    ids = np.asarray(ids).astype(str)
    return np.mean([np.sqrt(e2[ids == a].mean(0)) for a in np.unique(ids)], 0) / np.asarray(sd, float)
