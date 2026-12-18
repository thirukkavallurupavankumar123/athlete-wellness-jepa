"""Frozen latent ridge probes with explicit train-only fitting and key guards."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .calendar_baselines import ALPHAS, athlete_weights, fit_ridge
from .soccermon import WELLNESS


def check_keys(windows, manifest, split):
    if split not in ("train", "validation"):
        raise ValueError("Final test keys cannot enter a JEPA probe")
    label = "train" if split == "train" else "val"
    if not len(windows.window_id) or not manifest.split.eq(label).all() or not np.array_equal(windows.window_id, manifest.window_id.to_numpy(str)) or manifest.window_id.duplicated().any():
        raise ValueError("Probe requires the matching train/validation forecast manifest")
    dates = windows.target_date.astype("datetime64[D]")
    bounds = ("2020-01-01", "2021-06-30") if split == "train" else ("2021-07-08", "2021-09-30")
    if not np.all((dates >= np.datetime64(bounds[0])) & (dates <= np.datetime64(bounds[1]))):
        raise ValueError("Forbidden final-test or mismatched split dates in probe")
    if not np.array_equal(windows.athlete_id, manifest.athlete_id.to_numpy(str)) or not np.array_equal(dates, pd.to_datetime(manifest.target_date).to_numpy(dtype="datetime64[D]")):
        raise ValueError("Probe athlete/date keys differ from manifest")


@dataclass
class FrozenProbe:
    feature_mean: np.ndarray
    feature_scale: np.ndarray
    coefficients: np.ndarray
    intercept: np.ndarray
    alphas: np.ndarray
    validation_scores: np.ndarray
    fit_window_sha256: str
    fit_rows: int

    def predict(self, x):
        x = np.asarray(x, dtype=float)
        if x.ndim != 2 or x.shape[1] != 16 or not np.isfinite(x).all():
            raise ValueError("Probe needs finite frozen16D representations")
        return ((x-self.feature_mean)/self.feature_scale) @ self.coefficients + self.intercept

    def save(self, path):
        np.savez_compressed(path, **vars(self))

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as saved:
            fields = {name: saved[name].copy() for name in cls.__dataclass_fields__}
        fields["fit_rows"] = int(fields["fit_rows"])
        fields["fit_window_sha256"] = str(fields["fit_window_sha256"])
        return cls(**fields)


def fit_probe(train_z, train, train_manifest, val_z, val, val_manifest, scale,
              train_offset=None, val_offset=None, alphas=ALPHAS):
    check_keys(train, train_manifest, "train")
    check_keys(val, val_manifest, "validation")
    if set(train.window_id) & set(val.window_id):
        raise ValueError("Probe training and validation keys overlap")
    x, vx = np.asarray(train_z, float), np.asarray(val_z, float)
    if x.shape != (len(train.window_id), 16) or vx.shape != (len(val.window_id), 16) or not np.isfinite(x).all() or not np.isfinite(vx).all():
        raise ValueError("Probe representations must match manifest rows and be finite")
    if (train_offset is None) != (val_offset is None):
        raise ValueError("Demeaned probe needs both permitted train-mean offsets")
    y, vy = train.y_raw.copy(), val.y_raw.copy()
    if train_offset is not None:
        if train_offset.shape != y.shape or val_offset.shape != vy.shape or not np.isfinite(train_offset).all() or not np.isfinite(val_offset).all():
            raise ValueError("Invalid train-mean offsets")
        y -= train_offset; vy -= val_offset
    weights = athlete_weights(train.athlete_id)
    mean = np.average(x, axis=0, weights=weights)
    sd = np.sqrt(np.average((x-mean)**2, axis=0, weights=weights))
    feature_scale = np.where(sd >= 1e-6, sd, 1.)
    ridge = fit_ridge((x-mean)/feature_scale, y, train.athlete_id,
                      (vx-mean)/feature_scale, vy, val.athlete_id, scale, alphas)
    fingerprint = hashlib.sha256("\n".join(train.window_id).encode()).hexdigest()
    return FrozenProbe(mean, feature_scale, ridge.coefficients, ridge.intercept,
                       ridge.alphas, ridge.validation_scores, fingerprint, len(x))


def train_mean_offsets(baselines, windows, population_mean):
    """Reuse verified unique-training-day means, population fallback for new IDs.

    Used only by the separately fitted diagnostic residual probe. ID is not a
    neural input. These offsets never use validation outcomes.
    """
    table = pd.read_csv(Path(baselines)/"athlete_training_means.csv").set_index("athlete_id")
    if table.index.duplicated().any():
        raise ValueError("Duplicate training mean athlete IDs")
    means = table.reindex(windows.athlete_id)[WELLNESS].to_numpy(float)
    return np.where(np.isnan(means), np.asarray(population_mean)[None, :], means)
