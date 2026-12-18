"""Arm 1 members (protocol §3) and the 420 features of arms 2-3 (protocol §4). Pure functions of a 28-day WindowSet,
its fold scaler and the athletes' training-side SDs. No value of day u or later is used (leakage test, §8 check 6)."""
import warnings

import numpy as np

from v2.data.calendar import WELLNESS
from v2.models.v1_front import to_inputs

H = 28
MED = (3, 7, 14, 28)
EWM = (3, 7, 14)
MEMBERS = tuple(f"med{k}" for k in MED) + tuple(f"ewm{h}" for h in EWM)
F2_WINDOWS = (7, 14, 28)
N_F1, N_F2 = 14 * 27, 7 * 3 * 2


def raw_history(ws, scaler):
    """Raw wellness of the 28 history days [N, 28, 7] (oldest first; NaN where missing), recovered from the
    standardised inputs and snapped to the 1/12 grid exactly as run_dc.recovered_raw7 does for 7 days."""
    if ws.well_val.shape[1] != H:
        raise ValueError("28-day windows required")
    raw = ws.well_val.astype(float) * np.asarray(scaler.wellness_scale, float) + np.asarray(scaler.wellness_mean, float)
    raw = np.round(raw * 12) / 12
    return np.where(ws.well_mask.astype(bool), raw, np.nan)


def _nan(fn, *a, **k):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return fn(*a, **k)


def ewm_weights(h):
    """Weight of lag d (day u-d), d = 28..1 in history order (oldest first): 0.5 ** ((d - 1) / h)."""
    d = np.arange(H, 0, -1, dtype=float)
    return 0.5 ** ((d - 1) / h)


def members(ws, scaler, hist=None):
    """{member: [N, 7] raw predictions}; fallback (no observed value in the window): FoldScaler.fallback."""
    h = raw_history(ws, scaler) if hist is None else hist
    fb = scaler.fallback(ws.athlete_id)
    out = {}
    for k in MED:
        w = h[:, -k:]
        cnt = np.isfinite(w).sum(1)
        med = np.where(cnt > 0, _nan(np.nanmedian, w, 1), np.nan)
        out[f"med{k}"] = np.where(np.isnan(med), fb, med)
    obs = np.isfinite(h)
    for hl in EWM:
        wt = ewm_weights(hl)[None, :, None] * obs
        den = wt.sum(1)
        num = (np.where(obs, h, 0.0) * wt).sum(1)
        out[f"ewm{hl}"] = np.where(den > 0, num / np.where(den > 0, den, 1.0), fb)
    return out


def athlete_sd(day, rows):
    """Per-athlete SD (ddof 0) of each answer over the given training-side calendar rows (observed values only);
    NaN with fewer than 2 observations."""
    r = day.loc[rows]
    g = r.groupby("athlete_id")[WELLNESS]
    sd, n = g.std(ddof=0), g.count()
    return sd.where(n >= 2)


def f2(ws, scaler, ath_sd, hist=None):
    """[N, 42]: for each answer (outer) and k in 7, 14, 28 (middle): standardised median, SD / fold SD (inner)."""
    h = raw_history(ws, scaler) if hist is None else hist
    mean, scale = np.asarray(scaler.wellness_mean, float), np.asarray(scaler.wellness_scale, float)
    fb = scaler.fallback(ws.athlete_id)
    asd = ath_sd.reindex(np.asarray(ws.athlete_id, str)).to_numpy(float)
    out = np.empty((len(h), 7, len(F2_WINDOWS), 2))
    for j, k in enumerate(F2_WINDOWS):
        w = h[:, -k:]
        cnt = np.isfinite(w).sum(1)
        med = np.where(cnt > 0, _nan(np.nanmedian, w, 1), np.nan)
        med = np.where(np.isnan(med), fb, med)
        sd = np.where(cnt >= 2, _nan(np.nanstd, w, 1, ddof=0), np.nan)
        sd = np.where(np.isfinite(sd), sd, np.where(np.isfinite(asd), asd, scale[None, :]))
        out[:, :, j, 0] = (med - mean) / scale
        out[:, :, j, 1] = sd / scale
    return out.reshape(len(h), N_F2)


def features(ws, scaler, ath_sd):
    """[N, 420] float64: F1 = V2's 14-day inputs flattened (day-major, 27 channels), then F2 (42)."""
    f1 = to_inputs(ws, 14).reshape(len(ws), N_F1).astype(float)
    return np.concatenate([f1, f2(ws, scaler, ath_sd)], 1)
