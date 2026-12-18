"""Outer folds (rolling quarters) and inner slices, exactly as experiments/robustness_dev/PROTOCOL.md.

For an evaluation block [S, E]: training side = targets <= S-8 (purge S-7..S-1, 7 days, independent of the
history length); inner slice = the last 42 days of the training side (S-49..S-8); inner fit = targets <= S-57.
"""
from dataclasses import dataclass

import numpy as np

import devdata

DAY = np.timedelta64(1, "D")
TRAIN_START = np.datetime64("2020-01-01")
PURGE_DAYS = 7
INNER_DAYS = 42
INNER_GAP = 8

BLOCKS = {"2020-Q4": ("2020-10-01", "2020-12-31"), "2021-Q1": ("2021-01-01", "2021-03-31"),
          "2021-Q2": ("2021-04-01", "2021-06-30"), "2021-Q3": ("2021-07-01", "2021-09-30")}
# Development split (frozen V1 split): training targets <= 2021-06-30, evaluation 2021-07-08..2021-09-30.
DEV = ("dev", "2021-06-30", "2021-07-08", "2021-09-30")


@dataclass(frozen=True)
class Fold:
    name: str
    train_end: np.datetime64     # last training target date
    eval_start: np.datetime64
    eval_end: np.datetime64

    def __post_init__(self):
        devdata.guard_dates([self.train_end, self.eval_start, self.eval_end], f"fold {self.name}")
        if not (self.train_end < self.eval_start <= self.eval_end):
            raise ValueError("fold dates out of order")
        if self.eval_start - self.train_end - DAY < np.timedelta64(PURGE_DAYS, "D"):
            raise ValueError("purge shorter than 7 days")

    @property
    def inner_start(self):
        return self.train_end - np.timedelta64(INNER_DAYS - 1, "D")

    @property
    def inner_fit_end(self):
        return self.inner_start - np.timedelta64(INNER_GAP, "D")

    def segments(self, target_dates):
        """Boolean masks (train, eval, inner_fit, inner_slice) for target dates."""
        d = devdata.guard_dates(target_dates, f"fold {self.name} targets")
        train = (d >= TRAIN_START) & (d <= self.train_end)
        ev = (d >= self.eval_start) & (d <= self.eval_end)
        return {"train": train, "eval": ev, "inner_fit": train & (d <= self.inner_fit_end),
                "inner_slice": train & (d >= self.inner_start)}


def fold(name):
    if name == "dev":
        _, te, s, e = DEV
        return Fold("dev", np.datetime64(te), np.datetime64(s), np.datetime64(e))
    s, e = (np.datetime64(x) for x in BLOCKS[name])
    return Fold(name, s - np.timedelta64(PURGE_DAYS + 1, "D"), s, e)


QUARTERS = tuple(BLOCKS)
