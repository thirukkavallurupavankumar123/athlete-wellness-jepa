"""Athlete-day table, feature construction, 7-calendar-day windows and splits.

Input contract (long format, one file per source):

sessions.csv   athlete_id, date, duration_min, rpe          (one row per SESSION)
wellness.csv   athlete_id, date, readiness, fatigue, sleep_duration,
               sleep_quality, stress, soreness, mood         (one row per athlete-day)
athletes.csv   athlete_id, team                              (optional)

Key invariants (from the handoff):
  * Calendar days, never "last 7 observations". A day without data stays a day.
  * Missing modalities are masked, not shifted and not silently zero-filled.
  * All statistics (scaling, baselines, probes) are fit on the training split only.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .config import (
    DURATION_RANGE_MIN,
    N_TRAIN_FEATURES,
    N_WELL_FEATURES,
    RPE_RANGE,
    WELLNESS_RANGES,
    WELLNESS_VARS,
    DataConfig,
)

W = list(WELLNESS_VARS)


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
def _require(df: pd.DataFrame, cols, name):
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"{name} is missing required columns: {missing}")


def _check_legacy_input(path: str):
    """Reviewed raw artifacts must not silently enter the old 5/15 pipeline."""
    marker = Path(path).resolve().parent / "pipeline_contract.json"
    if marker.is_file():
        contract = json.loads(marker.read_text(encoding="utf-8"))
        if contract.get("legacy_runner_compatible") is False:
            raise ValueError("Reviewed native artifacts require the new calendar/feature pipeline; "
                             "the legacy 5/15-dimensional runner has not been migrated")


def load_sessions(path: str) -> pd.DataFrame:
    _check_legacy_input(path)
    df = pd.read_csv(path)
    _require(df, ["athlete_id", "date", "duration_min", "rpe"], "sessions")
    return df


def load_wellness(path: str) -> pd.DataFrame:
    _check_legacy_input(path)
    df = pd.read_csv(path)
    _require(df, ["athlete_id", "date", *W], "wellness")
    return df


def load_athletes(path: Optional[str]) -> Optional[pd.DataFrame]:
    if path is None:
        return None
    df = pd.read_csv(path)
    _require(df, ["athlete_id", "team"], "athletes")
    df["athlete_id"] = df["athlete_id"].astype(str)
    return df


# --------------------------------------------------------------------------- #
# Athlete-day table
# --------------------------------------------------------------------------- #
def _days_since(dates: pd.Series, flag: pd.Series, groups: pd.Series, strictly_before: bool) -> pd.Series:
    """Days since the most recent flagged day within each group (NaN if none)."""
    last = dates.where(flag)
    last = last.groupby(groups).ffill()
    if strictly_before:
        last = last.groupby(groups).shift(1)
    return (dates - last).dt.days.astype(float)


def build_athlete_day_table(
    sessions: pd.DataFrame,
    wellness: pd.DataFrame,
    cfg: DataConfig,
    athletes: Optional[pd.DataFrame] = None,
) -> Tuple[pd.DataFrame, Dict]:
    """Return a calendar-complete athlete-day table and a data-quality report."""
    dq: Dict[str, object] = {}

    s = sessions.copy()
    s["athlete_id"] = s["athlete_id"].astype(str)
    s["date"] = pd.to_datetime(s["date"]).dt.normalize()
    dq["session_rows"] = int(len(s))
    for col, (lo, hi) in (("rpe", RPE_RANGE), ("duration_min", DURATION_RANGE_MIN)):
        s[col] = pd.to_numeric(s[col], errors="coerce")
        bad = s[col].notna() & ((s[col] < lo) | (s[col] > hi))
        dq[f"session_{col}_out_of_range"] = int(bad.sum())
        s.loc[bad, col] = np.nan
        dq[f"session_{col}_missing"] = int(s[col].isna().sum())

    s["_dr"] = s["duration_min"] * s["rpe"]
    s["_dv"] = s["duration_min"].where(s["rpe"].notna())
    g = s.groupby(["athlete_id", "date"])
    daily_t = pd.DataFrame(
        {
            "session_count": g.size(),
            "total_duration": g["duration_min"].sum(min_count=1),
            "_dr": g["_dr"].sum(min_count=1),
            "_dv": g["_dv"].sum(min_count=1),
            "_rpe_mean": g["rpe"].mean(),
        }
    )
    dw = daily_t["_dr"] / daily_t["_dv"]
    daily_t["dw_mean_rpe"] = dw.where(daily_t["_dv"] > 0, daily_t["_rpe_mean"])
    daily_t = daily_t[["session_count", "total_duration", "dw_mean_rpe"]].reset_index()
    dq["session_days"] = int(len(daily_t))
    dq["session_days_multi_session"] = int((daily_t["session_count"] > 1).sum())

    w = wellness.copy()
    w["athlete_id"] = w["athlete_id"].astype(str)
    w["date"] = pd.to_datetime(w["date"]).dt.normalize()
    for v in W:
        w[v] = pd.to_numeric(w[v], errors="coerce")
        lo, hi = WELLNESS_RANGES[v]
        bad = w[v].notna() & ((w[v] < lo) | (w[v] > hi))
        dq[f"wellness_{v}_out_of_range"] = int(bad.sum())
        w.loc[bad, v] = np.nan
    dup = w.duplicated(["athlete_id", "date"], keep=False)
    dq["wellness_duplicate_rows"] = int(dup.sum())
    w = w.groupby(["athlete_id", "date"], as_index=False)[W].mean()

    # Calendar: each athlete from first to last record of either kind.
    spans = pd.concat([daily_t[["athlete_id", "date"]], w[["athlete_id", "date"]]])
    spans = spans.groupby("athlete_id")["date"].agg(["min", "max"])
    grid = [
        pd.DataFrame({"athlete_id": a, "date": pd.date_range(r["min"], r["max"], freq="D")})
        for a, r in spans.iterrows()
    ]
    day = pd.concat(grid, ignore_index=True)
    day = day.merge(daily_t, on=["athlete_id", "date"], how="left")
    day = day.merge(w, on=["athlete_id", "date"], how="left")
    day = day.sort_values(["athlete_id", "date"]).reset_index(drop=True)

    day["has_session"] = day["session_count"].fillna(0) > 0
    day["session_count"] = day["session_count"].fillna(0.0)
    # On no-session days exposure is a true zero; on session days a missing
    # duration/RPE stays NaN and is later filled with the train mean (0 after
    # standardisation).
    for c in ("total_duration", "dw_mean_rpe"):
        day.loc[~day["has_session"], c] = 0.0

    grp = day["athlete_id"]
    ds_train = _days_since(day["date"], day["has_session"], grp, strictly_before=False)
    if cfg.rest_day_max_gap <= 0:
        day["train_present"] = day["has_session"]
    else:
        day["train_present"] = day["has_session"] | (ds_train <= cfg.rest_day_max_gap)
    day["days_since_last_training"] = ds_train.fillna(np.inf).clip(upper=cfg.days_since_cap)

    obs = day[W].notna()
    for v in W:
        day[f"obs_{v}"] = obs[v]
    day["well_present"] = obs.any(axis=1)
    day["well_complete"] = obs.all(axis=1)
    ds_well = _days_since(day["date"], day["well_present"], grp, strictly_before=True)
    day["days_since_prev_wellness"] = ds_well.fillna(np.inf).clip(upper=cfg.days_since_cap)

    if athletes is not None:
        day = day.merge(athletes[["athlete_id", "team"]], on="athlete_id", how="left")
        day["team"] = day["team"].fillna("unknown")
    else:
        day["team"] = "unknown"

    dq["athletes"] = int(day["athlete_id"].nunique())
    dq["athlete_days"] = int(len(day))
    dq["days_with_session"] = int(day["has_session"].sum())
    dq["days_training_token_present"] = int(day["train_present"].sum())
    dq["days_with_wellness"] = int(day["well_present"].sum())
    dq["days_with_complete_wellness"] = int(day["well_complete"].sum())
    dq["partial_wellness_days"] = int((day["well_present"] & ~day["well_complete"]).sum())
    dq["days_with_neither"] = int((~day["train_present"] & ~day["well_present"]).sum())
    dq["date_min"] = str(day["date"].min().date())
    dq["date_max"] = str(day["date"].max().date())
    return day, dq


# --------------------------------------------------------------------------- #
# Scaling (train-split statistics only)
# --------------------------------------------------------------------------- #
@dataclass
class Scaler:
    stats: Dict[str, Tuple[float, float]]

    def z(self, name: str, x) -> np.ndarray:
        m, s = self.stats[name]
        return (np.asarray(x, dtype=float) - m) / s

    def to_json(self) -> str:
        return json.dumps(self.stats, indent=2)


def _ms(x: pd.Series) -> Tuple[float, float]:
    x = x.dropna().astype(float)
    if len(x) == 0:
        return 0.0, 1.0
    sd = float(x.std(ddof=0))
    return float(x.mean()), (sd if sd > 1e-6 else 1.0)


def fit_scaler(day: pd.DataFrame, fit_mask: np.ndarray) -> Scaler:
    d = day.loc[fit_mask]
    st: Dict[str, Tuple[float, float]] = {}
    for v in W:
        st[v] = _ms(d[v])
    tp = d.loc[d["train_present"]]
    st["session_count"] = _ms(tp["session_count"])
    st["total_duration"] = _ms(tp["total_duration"])
    st["dw_mean_rpe"] = _ms(tp["dw_mean_rpe"])
    st["log_days_since_train"] = _ms(np.log1p(tp["days_since_last_training"]))
    wp = d.loc[d["well_present"]]
    st["log_days_since_well"] = _ms(np.log1p(wp["days_since_prev_wellness"]))
    return Scaler(st)


# --------------------------------------------------------------------------- #
# Per-day feature matrices (with a trailing all-zero PAD row)
# --------------------------------------------------------------------------- #
@dataclass
class DayFeatures:
    xt: np.ndarray        # (N+1, 5)
    mt: np.ndarray        # (N+1,) bool, training token present
    xw: np.ndarray        # (N+1, 15)
    mw: np.ndarray        # (N+1,) bool, wellness token present
    xw_target: np.ndarray # (N+1, 15)  target-encoder input (canonical gap)
    y_raw: np.ndarray     # (N+1, 7)   NaN where missing
    has_session: np.ndarray  # (N+1,) bool
    pad: int              # index of the PAD row (= N)


def make_day_features(day: pd.DataFrame, scaler: Scaler, cfg: DataConfig) -> DayFeatures:
    n = len(day)
    z = scaler.z
    xt = np.stack(
        [
            z("session_count", day["session_count"]),
            z("total_duration", day["total_duration"]),
            z("dw_mean_rpe", day["dw_mean_rpe"]),
            day["has_session"].astype(float).to_numpy(),          # training_available
            z("log_days_since_train", np.log1p(day["days_since_last_training"])),
        ],
        axis=1,
    )
    xt = np.nan_to_num(xt, nan=0.0)
    mt = day["train_present"].to_numpy(bool)
    xt[~mt] = 0.0

    vals = np.stack([z(v, day[v]) for v in W], axis=1)
    masks = np.stack([day[f"obs_{v}"].to_numpy(float) for v in W], axis=1)
    vals = np.nan_to_num(vals, nan=0.0)                              # zero AFTER standardisation
    gap = z("log_days_since_well", np.log1p(day["days_since_prev_wellness"]))[:, None]
    xw = np.concatenate([vals, masks, gap], axis=1)
    mw = day["well_present"].to_numpy(bool)
    xw[~mw] = 0.0

    tgap = z("log_days_since_well", np.log1p(np.full(n, cfg.target_days_since_prev)))[:, None]
    xw_target = np.concatenate([vals, masks, tgap], axis=1)

    y_raw = day[W].to_numpy(float)

    def pad(a, fill=0.0):
        extra = np.full((1,) + a.shape[1:], fill, dtype=a.dtype)
        return np.concatenate([a, extra], axis=0)

    assert xt.shape[1] == N_TRAIN_FEATURES and xw.shape[1] == N_WELL_FEATURES
    return DayFeatures(
        xt=pad(xt.astype(np.float32)),
        mt=pad(mt, False),
        xw=pad(xw.astype(np.float32)),
        mw=pad(mw, False),
        xw_target=pad(xw_target.astype(np.float32)),
        y_raw=pad(y_raw, np.nan),
        has_session=pad(day["has_session"].to_numpy(bool), False),
        pad=n,
    )


# --------------------------------------------------------------------------- #
# Windows
# --------------------------------------------------------------------------- #
def build_windows(day: pd.DataFrame, cfg: DataConfig) -> Tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Return (hist_idx (M,H), tgt_idx (M,), meta).

    hist_idx[i] are row indices into `day` for calendar days t-H+1..t (PAD = len(day)
    for days before the athlete's first record). tgt_idx[i] is the row of day t+1.
    """
    H = cfg.history_days
    pad_idx = len(day)
    assert day.index.equals(pd.RangeIndex(len(day))), "day table must have a RangeIndex"
    hist_all, tgt_all = [], []
    for _, rows in day.groupby("athlete_id", sort=False).indices.items():
        rows = np.sort(rows)
        n = len(rows)
        if n < 2:
            continue
        ext = np.concatenate([np.full(H, pad_idx), rows])
        js = np.arange(1, n)                                  # target positions
        hist_all.append(ext[js[:, None] + np.arange(H)[None, :]])
        tgt_all.append(rows[js])
    hist = np.concatenate(hist_all)
    tgt = np.concatenate(tgt_all)

    # Sanity: calendar contiguity (no shifting of observations).
    dates = day["date"].to_numpy()
    last_hist = hist[:, -1]
    assert np.all((dates[tgt] - dates[last_hist]) == np.timedelta64(1, "D"))

    keep = day["well_complete"].to_numpy()[tgt] if cfg.require_complete_target else day["well_present"].to_numpy()[tgt]
    hist, tgt = hist[keep], tgt[keep]

    has_sess = np.append(day["has_session"].to_numpy(bool), False)
    tp = np.append(day["train_present"].to_numpy(bool), False)
    wp = np.append(day["well_present"].to_numpy(bool), False)
    meta = pd.DataFrame(
        {
            "athlete_id": day["athlete_id"].to_numpy()[tgt],
            "team": day["team"].to_numpy()[tgt],
            "target_date": day["date"].to_numpy()[tgt],
            "n_session_days": has_sess[hist].sum(1),
            "n_train_tokens": tp[hist].sum(1),
            "n_well_days": wp[hist].sum(1),
            "well_yesterday": wp[hist[:, -1]],
        }
    )
    meta["cohort_train_and_wellness"] = (meta["n_session_days"] > 0) & (meta["n_well_days"] > 0)
    meta["cohort_any_wellness"] = meta["n_well_days"] > 0
    meta["cohort_all"] = True
    return hist, tgt, meta


def cohort_report(meta: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for split in ["train", "val", "test", "purged", "out"]:
        m = meta[meta["split"] == split] if "split" in meta else meta
        if len(m) == 0:
            continue
        rows.append(
            {
                "split": split,
                "windows_complete_target": len(m),
                ">=1 session & >=1 wellness": int(m["cohort_train_and_wellness"].sum()),
                ">=1 wellness": int(m["cohort_any_wellness"].sum()),
                "wellness yesterday": int(m["well_yesterday"].sum()),
                "athletes": int(m["athlete_id"].nunique()),
            }
        )
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Splits
# --------------------------------------------------------------------------- #
def assign_time_split(target_dates: pd.Series, cfg: DataConfig) -> np.ndarray:
    td = pd.to_datetime(target_dates)
    out = np.full(len(td), "out", dtype=object)
    tr_end = pd.Timestamp(cfg.train_end)
    v0, v1 = pd.Timestamp(cfg.val_start), pd.Timestamp(cfg.val_end)
    t0, t1 = pd.Timestamp(cfg.test_start), pd.Timestamp(cfg.test_end)
    p = pd.Timedelta(days=cfg.purge_days)
    out[(td <= tr_end).to_numpy()] = "train"
    out[((td >= v0) & (td <= v1)).to_numpy()] = "val"
    out[((td >= t0) & (td <= t1)).to_numpy()] = "test"
    out[(((td >= v0) & (td < v0 + p)) | ((td >= t0) & (td < t0 + p))).to_numpy()] = "purged"
    return out


def athlete_disjoint_folds(athletes: pd.DataFrame, k: int = 5, seed: int = 0) -> List[Dict[str, List[str]]]:
    """Team-stratified athlete folds. Fold i: test = fold i, val = fold i+1, train = rest."""
    rng = np.random.default_rng(seed)
    fold_of: Dict[str, int] = {}
    offset = 0
    for _, g in athletes.groupby("team"):
        ids = g["athlete_id"].astype(str).to_numpy().copy()
        rng.shuffle(ids)
        for j, a in enumerate(ids):
            fold_of[a] = (j + offset) % k
        offset += len(ids)
    folds = []
    for i in range(k):
        test = [a for a, f in fold_of.items() if f == i]
        val = [a for a, f in fold_of.items() if f == (i + 1) % k]
        train = [a for a, f in fold_of.items() if f not in (i, (i + 1) % k)]
        folds.append({"train": train, "val": val, "test": test})
    return folds


# --------------------------------------------------------------------------- #
# Window arrays (what the models consume)
# --------------------------------------------------------------------------- #
@dataclass
class WindowArrays:
    xt: np.ndarray         # (n, H, 5)
    mt: np.ndarray         # (n, H)
    xw: np.ndarray         # (n, H, 15)
    mw: np.ndarray         # (n, H)
    xw_target: np.ndarray  # (n, 15)
    y_raw: np.ndarray      # (n, 7)
    y_z: np.ndarray        # (n, 7) standardised with train stats
    hist_y_raw: np.ndarray # (n, H, 7) raw wellness history (NaN = missing) for baselines
    athlete_id: np.ndarray
    target_date: np.ndarray

    def __len__(self):
        return len(self.y_raw)

    def flat_features(self) -> np.ndarray:
        """Flattened 7-day feature vector for ridge / linear baselines (n, H*22)."""
        return np.concatenate(
            [self.xt, self.mt[..., None], self.xw, self.mw[..., None]], axis=-1
        ).reshape(len(self), -1).astype(np.float32)


def gather_windows(feat: DayFeatures, hist: np.ndarray, tgt: np.ndarray, meta: pd.DataFrame,
                   scaler: Scaler, sel: np.ndarray) -> WindowArrays:
    h, t = hist[sel], tgt[sel]
    y_raw = feat.y_raw[t]
    y_z = np.stack([scaler.z(v, y_raw[:, k]) for k, v in enumerate(W)], axis=1).astype(np.float32)
    return WindowArrays(
        xt=feat.xt[h],
        mt=feat.mt[h],
        xw=feat.xw[h],
        mw=feat.mw[h],
        xw_target=feat.xw_target[t],
        y_raw=y_raw,
        y_z=y_z,
        hist_y_raw=feat.y_raw[h],
        athlete_id=meta["athlete_id"].to_numpy()[sel],
        target_date=meta["target_date"].to_numpy()[sel],
    )
