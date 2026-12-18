"""Train-fold-only normaliser and 7-day-mean fallbacks (V2 re-implementation of V1's definitions).

Mean and SD (ddof 0) of the 10 numerical values over unique calendar rows dated TRAIN_START..train_end, observed
values only; an SD below 1e-6 becomes 1. Target SDs for the metric are the 7 wellness SDs. Athlete fallback means
are per-athlete means of observed wellness over the same rows; the population fallback is the normaliser mean.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .calendar import MASKS, VALUES, WELLNESS
from .folds import TRAIN_START


@dataclass
class FoldScaler:
    mean: np.ndarray            # [10]
    scale: np.ndarray           # [10]
    athlete_means: pd.DataFrame  # index athlete_id, columns WELLNESS (NaN where never observed)
    train_end: np.datetime64

    @classmethod
    def fit(cls, day, train_end):
        dates = day["date"].to_numpy().astype("datetime64[D]")
        rows = day.loc[(dates >= TRAIN_START) & (dates <= np.datetime64(train_end, "D"))]
        if rows.empty:
            raise ValueError("no training calendar rows")
        x = rows[VALUES].to_numpy(float)
        if not np.array_equal(np.isfinite(x), rows[MASKS].to_numpy(bool)):
            raise ValueError("mask/value mismatch")
        if (np.isfinite(x).sum(0) == 0).any():
            raise ValueError("a feature has no training observation")
        mean = np.nanmean(x, 0)
        sd = np.nanstd(x, 0, ddof=0)
        scale = np.where(sd < 1e-6, 1.0, sd)
        am = rows.groupby("athlete_id")[WELLNESS].mean()
        return cls(mean, scale, am, np.datetime64(train_end, "D"))

    @property
    def wellness_mean(self):
        return self.mean[3:]

    @property
    def wellness_scale(self):
        return self.scale[3:]

    def standardize(self, x):
        """Raw [..., 10] -> standardized; NaN stays NaN."""
        return (x - self.mean) / self.scale

    def fallback(self, athlete_ids):
        """Per-variable athlete training mean, else population mean (raw units) [N, 7]."""
        own = self.athlete_means.reindex(np.asarray(athlete_ids, str)).to_numpy(float)
        return np.where(np.isnan(own), self.wellness_mean[None, :], own)


def rolling_mean_7d(hist_raw7, athlete_ids, scaler):
    """V1 7-day mean: per variable, mean of observed values in u-7..u-1, else athlete mean, else population.

    hist_raw7: [N, 7 days, 7 vars] raw wellness with NaN where missing (last 7 history days, oldest first).
    (V1's intermediate 'last observed in the same 7 days' step can never apply when the mean is undefined.)
    """
    count = np.isfinite(hist_raw7).sum(1)
    avg = np.divide(np.nansum(hist_raw7, 1), count, out=np.full(count.shape, np.nan), where=count > 0)
    return np.where(np.isnan(avg), scaler.fallback(athlete_ids), avg)
