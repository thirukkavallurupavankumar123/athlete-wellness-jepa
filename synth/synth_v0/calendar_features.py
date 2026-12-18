"""Train-only numerical transforms for the reviewed calendar contract.

Fit on unique calendar rows, never repeated histories. Missing values are
filled with zero AFTER scaling; validity and reporting flags stay binary.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .calendar_pipeline import (
    METADATA, TRAINING_MASKS, TRAINING_VALUES, WELLNESS_MASKS,
    training_day_mask, validate_calendar_days, validate_window_manifest,
)
from .soccermon import WELLNESS

VALUES = [*TRAINING_VALUES, *WELLNESS]
MASKS = [*TRAINING_MASKS, *WELLNESS_MASKS]


@dataclass
class DayStandardizer:
    mean: np.ndarray
    scale: np.ndarray
    provenance: dict

    @classmethod
    def fit(cls, day, cfg, fold=None):
        validate_calendar_days(day)
        fit = day.loc[training_day_mask(day, cfg, fold)].copy()
        if fit.empty:
            raise ValueError("No permitted training calendar rows")
        x = fit[VALUES].to_numpy(float)
        valid = fit[MASKS].to_numpy(bool)
        if not np.array_equal(valid, np.isfinite(x)):
            raise ValueError("Numeric values must be finite exactly where valid")
        counts = valid.sum(0)
        if (counts == 0).any():
            raise ValueError(f"No training observations for {[VALUES[i] for i in np.flatnonzero(counts == 0)]}")
        mean = np.nanmean(x, axis=0)
        sd = np.nanstd(x, axis=0, ddof=0)
        constant = sd < 1e-6
        scale = np.where(constant, 1., sd)
        # The hash includes missingness and keys, independent of window copies.
        fingerprint = fit[["athlete_id", "date", *VALUES, *MASKS]].to_csv(
            index=False, date_format="%Y-%m-%d", lineterminator="\n").encode("utf-8")
        features = {}
        for i, name in enumerate(VALUES):
            observed = fit.loc[valid[:, i]]
            features[name] = {"mean": float(mean[i]), "raw_population_sd": float(sd[i]),
                              "scale": float(scale[i]), "observations": int(counts[i]),
                              "constant_scale_replaced": bool(constant[i]),
                              "first_observed_date": str(observed.date.min().date()),
                              "last_observed_date": str(observed.date.max().date())}
        provenance = {"version": "unique-training-days-v1", "columns": VALUES,
                      "ddof": 0, "constant_sd_threshold": 1e-6,
                      "unique_calendar_rows": len(fit), "fit_athlete_ids": sorted(fit.athlete_id.unique()),
                      "first_fit_date": str(fit.date.min().date()), "last_fit_date": str(fit.date.max().date()),
                      "permitted_date_range": [cfg.train_start, cfg.train_end],
                      "fold": None if fold is None else fold["fold"],
                      "fit_rows_sha256": hashlib.sha256(fingerprint).hexdigest(),
                      "features": features, "flags_standardized": False,
                      "missing_value_policy": "zero after scaling; mask remains zero; raw data unchanged"}
        return cls(mean, scale, provenance)

    def to_dict(self):
        return self.provenance

    @classmethod
    def from_dict(cls, value):
        if value["version"] != "unique-training-days-v1" or value["columns"] != VALUES:
            raise ValueError("Unknown standardizer contract")
        features = value["features"]
        mean = np.array([features[c]["mean"] for c in VALUES], dtype=float)
        scale = np.array([features[c]["scale"] for c in VALUES], dtype=float)
        if not np.isfinite(mean).all() or not np.isfinite(scale).all() or (scale <= 0).any():
            raise ValueError("Invalid standardizer parameters")
        return cls(mean, scale, value)

    @property
    def wellness_mean(self):
        return self.mean[3:]

    @property
    def wellness_scale(self):
        return self.scale[3:]

    def transform_rows(self, rows):
        x = rows[VALUES].to_numpy(float)
        valid = rows[MASKS].to_numpy(bool)
        if not np.array_equal(valid, np.isfinite(x)):
            raise ValueError("Invalid numerical/mask alignment")
        z = np.where(valid, (x - self.mean) / self.scale, 0.)
        training = np.concatenate([z[:, :3], valid[:, :3]], axis=1)
        wellness = np.concatenate([z[:, 3:], valid[:, 3:]], axis=1)
        metadata = rows[METADATA].to_numpy(float)
        if not np.isfinite(metadata).all() or not np.isin(metadata[:, :4], [0, 1]).all():
            raise ValueError("Reporting flags must be binary and metadata finite")
        if ((metadata[:, 4:] < 0) | (metadata[:, 4:] > 1)).any():
            raise ValueError("Gap metadata outside its fixed bounded transform")
        return training, wellness, metadata


@dataclass
class CalendarWindows:
    training: np.ndarray
    wellness: np.ndarray
    metadata: np.ndarray
    training_present: np.ndarray
    wellness_present: np.ndarray
    y_raw: np.ndarray
    y_standardized: np.ndarray
    target_wellness: np.ndarray
    history_raw: np.ndarray
    athlete_id: np.ndarray
    team: np.ndarray
    target_date: np.ndarray
    window_id: np.ndarray
    training_present_cohort: np.ndarray

    def flat_features(self, variant="both"):
        training, wellness, metadata = self.training.copy(), self.wellness.copy(), self.metadata.copy()
        if variant in ["wellness_only", "metadata_only"]:
            training[:] = 0
        if variant in ["training_only", "metadata_only"]:
            wellness[:] = 0
        if variant == "wellness_only":
            metadata[:, :, [0, 2, 4]] = 0
        elif variant == "training_only":
            metadata[:, :, [1, 3, 5]] = 0
        elif variant not in ["both", "metadata_only"]:
            raise ValueError(f"Unknown input variant: {variant}")
        # Per-day order: training6, wellness14, metadata6; H7 = 182.
        return np.concatenate([training, wellness, metadata], axis=-1).reshape(len(self.y_raw), -1)

    def save(self, path):
        np.savez_compressed(path, **vars(self))


def gather_windows(day, windows, standardizer, cfg):
    """Gather only requested train/validation histories and labels.

    This stage deliberately rejects test/purged/out targets. A later locked
    evaluation must use an explicit, separately reviewed entry point.
    """
    validate_window_manifest(day, windows, cfg)
    if windows.empty or not windows.split.isin(["train", "val"]).all():
        raise ValueError("Baseline development gathers train/validation targets only")
    h = windows[[f"history_{i+1:02d}_day_index" for i in range(cfg.history_days)]].to_numpy()
    rows = day.iloc[h.ravel()]
    training, wellness, metadata = standardizer.transform_rows(rows)
    n, H = h.shape
    target = day.iloc[windows.target_day_index.to_numpy()]
    y = target[WELLNESS].to_numpy(float)
    if not np.isfinite(y).all():
        raise ValueError("Incomplete future target")
    yz = (y - standardizer.wellness_mean) / standardizer.wellness_scale
    return CalendarWindows(
        training.reshape(n, H, 6), wellness.reshape(n, H, 14), metadata.reshape(n, H, 6),
        rows.training_observed.to_numpy(bool).reshape(n, H),
        rows.wellness_observed.to_numpy(bool).reshape(n, H), y, yz,
        np.concatenate([yz, np.ones_like(yz)], axis=1),
        rows[WELLNESS].to_numpy(float).reshape(n, H, 7),
        windows.athlete_id.to_numpy(str), windows.team.to_numpy(str),
        windows.target_date.to_numpy(dtype="datetime64[D]"), windows.window_id.to_numpy(str),
        windows.cohort_training_present.to_numpy(bool),
    )
