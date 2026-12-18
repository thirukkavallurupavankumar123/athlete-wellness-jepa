"""Small non-neural references; no imports from the legacy neural runner."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .calendar_pipeline import training_day_mask
from .soccermon import WELLNESS

ALPHAS = (0.01, 0.1, 1., 10., 100., 1000.)


def athlete_weights(ids):
    """Inverse frequency, rescaled to mean one (sum = number of windows)."""
    _, inverse, counts = np.unique(ids, return_inverse=True, return_counts=True)
    if not len(counts):
        raise ValueError("No training athletes")
    return len(ids) / (len(counts) * counts[inverse])


def equal_athlete_mae(y, pred, ids):
    return np.mean([np.abs(pred[ids == a] - y[ids == a]).mean(0) for a in np.unique(ids)], axis=0)


@dataclass
class MeanReference:
    athlete_means: object
    population_mean: np.ndarray
    fit_ids: set

    @classmethod
    def fit(cls, day, cfg, fold=None):
        observed = day.loc[training_day_mask(day, cfg, fold)]
        pop = observed[WELLNESS].mean().to_numpy(float)
        if not np.isfinite(pop).all():
            raise ValueError("Missing training population mean")
        return cls(observed.groupby("athlete_id")[WELLNESS].mean(), pop, set(observed.athlete_id))

    def predict(self, ids):
        own = self.athlete_means.reindex(ids).to_numpy(float)
        return np.where(np.isnan(own), self.population_mean[None, :], own)


def last_observed(history):
    last = np.full((len(history), 7), np.nan)
    gap = np.full_like(last, np.nan)
    for offset in range(1, history.shape[1] + 1):
        observed = np.isnan(last) & np.isfinite(history[:, -offset])
        last[observed] = history[:, -offset][observed]
        gap[observed] = offset
    return last, gap


def history_predictions(windows, means):
    if windows.history_raw.shape[1] != 7:
        raise ValueError("Named rolling references require the frozen full H7 history")
    own = means.predict(windows.athlete_id)
    last, gap = last_observed(windows.history_raw)
    filled_last = np.where(np.isnan(last), own, last)
    predictions = {"population_mean": np.broadcast_to(means.population_mean, own.shape).copy(),
                   "athlete_mean": own, "persistence": filled_last}
    for k in [3, 7]:
        history = windows.history_raw[:, -k:]
        count = np.isfinite(history).sum(1)
        average = np.divide(np.nansum(history, axis=1), count,
                            out=np.full_like(own, np.nan), where=count > 0)
        predictions[f"rolling_mean_{k}d"] = np.where(np.isnan(average), filled_last, average)
    return predictions, gap


@dataclass
class RidgeReference:
    coefficients: np.ndarray
    intercept: np.ndarray
    alphas: np.ndarray
    validation_scores: np.ndarray

    def predict(self, x):
        return np.asarray(x, dtype=float) @ self.coefficients + self.intercept

    def save(self, path):
        np.savez_compressed(path, **vars(self))


def fit_ridge(train_x, train_y, train_ids, val_x, val_y, val_ids, y_scale, alphas=ALPHAS):
    """Unpenalized intercept; per-variable alpha by equal-athlete validation MAE.

    Objective: sum_i w_i ||y_i - b - x_i beta||^2 + alpha ||beta||^2,
    w_i = N/(A*n_i). Physiological features are already scaled by unique days;
    masks and metadata are deliberately NOT standardized again here.
    """
    x, y, vx = (np.asarray(v, dtype=float) for v in [train_x, train_y, val_x])
    if not all(np.isfinite(v).all() for v in [x, y, vx, val_y, y_scale]):
        raise ValueError("Nonfinite ridge inputs")
    if x.ndim != 2 or vx.shape[1] != x.shape[1] or y.shape != (len(x), 7):
        raise ValueError("Ridge shape mismatch")
    if not len(vx) or len(val_y) != len(vx) or len(val_ids) != len(vx) or len(train_ids) != len(x):
        raise ValueError("Ridge needs aligned nonempty train/validation keys")
    alphas = np.asarray(alphas, dtype=float)
    if not len(alphas) or not np.isfinite(alphas).all() or (alphas <= 0).any() or (y_scale <= 0).any():
        raise ValueError("Ridge scales and penalties must be positive")
    weights = athlete_weights(train_ids)
    xm = np.average(x, axis=0, weights=weights)
    ym = np.average(y, axis=0, weights=weights)
    xc, yc = x - xm, y - ym
    gram = xc.T @ (weights[:, None] * xc)
    rhs = xc.T @ (weights[:, None] * yc)
    eigenvalues, vectors = np.linalg.eigh(gram)
    eigenvalues = np.maximum(eigenvalues, 0.)
    projected = vectors.T @ rhs
    coefficients, scores = [], []
    for alpha in alphas:
        beta = vectors @ (projected / (eigenvalues[:, None] + alpha))
        predictions = (vx - xm) @ beta + ym
        scores.append(equal_athlete_mae(val_y, predictions, val_ids) / y_scale)
        coefficients.append(beta)
    scores = np.asarray(scores)
    best = np.argmin(scores, axis=0)  # deterministic first/smaller alpha on exact ties
    chosen = np.stack(coefficients)[best, :, np.arange(7)].T
    return RidgeReference(chosen, ym - xm @ chosen, alphas[best], scores)
