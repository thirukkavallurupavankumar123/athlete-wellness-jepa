"""Linear probes: one ridge regression per wellness variable, each with its own
alpha chosen on the validation split. Inputs are standardised with train stats.
Used both for the frozen-JEPA probes and for the ridge baseline."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import warnings

import numpy as np
from scipy.linalg import LinAlgWarning
from sklearn.linear_model import Ridge


@dataclass
class LinearProbe:
    x_mean: np.ndarray
    x_std: np.ndarray
    model: Ridge
    alphas: np.ndarray

    def predict(self, x: np.ndarray) -> np.ndarray:
        return self.model.predict((x - self.x_mean) / self.x_std)


def fit_linear_probe(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_va: np.ndarray,
    y_va: np.ndarray,
    alphas: Sequence[float],
    y_scale: np.ndarray,
) -> LinearProbe:
    """y_* in raw units; per-target alpha chosen by validation MAE."""
    xm = x_tr.mean(0)
    xs = x_tr.std(0)
    xs = np.where(xs > 1e-8, xs, 1.0)
    xtr = (x_tr - xm) / xs
    xva = (x_va - xm) / xs
    val_mae = []
    warnings.filterwarnings("ignore", category=LinAlgWarning)
    for a in alphas:
        m = Ridge(alpha=a).fit(xtr, y_tr)
        val_mae.append(np.abs(m.predict(xva) - y_va).mean(0) / y_scale)
    val_mae = np.stack(val_mae)                     # (n_alpha, n_targets)
    best = np.asarray(alphas)[val_mae.argmin(0)]
    model = Ridge(alpha=best).fit(xtr, y_tr)
    return LinearProbe(xm, xs, model, best)
