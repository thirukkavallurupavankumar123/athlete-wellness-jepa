"""Swing-day flagging and split-conformal calibration (protocol paper/protocols/SWING_CAL_PROTOCOL.md §4-§5).
Pure functions; unit-tested in paper/swing_cal/tests."""
import math

import numpy as np
import pandas as pd

from v2.data.calendar import WELLNESS
from v2.data.folds import TRAIN_START
from v2.stage_dc.run_dc import recovered_raw7

MIN_EACH = 5                  # within-athlete eligibility: >= 5 swing and >= 5 non-swing targets
SHARE_LO, SHARE_HI = 0.05, 0.95
ALPHAS = (0.20, 0.10)


# ---------------------------------------------------------------- AUROC
def auroc(score, label):
    """Mann-Whitney AUROC, ties counted 1/2. NaN if a class is empty."""
    s, y = np.asarray(score, float), np.asarray(label, bool)
    pos, neg = s[y], np.sort(s[~y])
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    lt = np.searchsorted(neg, pos, "left")
    le = np.searchsorted(neg, pos, "right")
    return float((lt + 0.5 * (le - lt)).sum() / (len(pos) * len(neg)))


def pair_counts(score, label, athlete, n_athletes):
    """C[a, b] = sum over positives i of athlete a and negatives j of athlete b of [s_i > s_j] + 1/2 [s_i = s_j];
    P[a], N[a] = positive / negative counts. The athlete-weighted AUROC for multiplicities m is m C m / ((m.P)(m.N))."""
    s, y, a = np.asarray(score, float), np.asarray(label, bool), np.asarray(athlete, int)
    C = np.zeros((n_athletes, n_athletes))
    sp, ap = s[y], a[y]
    for b in np.unique(a[~y]):
        nb = np.sort(s[~y & (a == b)])
        lt = np.searchsorted(nb, sp, "left")
        le = np.searchsorted(nb, sp, "right")
        C[:, b] = np.bincount(ap, weights=lt + 0.5 * (le - lt), minlength=n_athletes)
    P = np.bincount(a[y], minlength=n_athletes).astype(float)
    N = np.bincount(a[~y], minlength=n_athletes).astype(float)
    return C, P, N


def weighted_auroc(C, P, N, M):
    """M: [draws, A] multiplicities (or [A]) -> AUROC per draw (NaN when a class has zero weight)."""
    M = np.atleast_2d(np.asarray(M, float))
    num = np.einsum("da,ab,db->d", M, C, M)
    den = (M @ P) * (M @ N)
    return np.where(den > 0, num / np.where(den > 0, den, 1), np.nan)


# ---------------------------------------------------------------- swing labels and scores
def swing_labels(s_train, s_eval):
    """tau_v = 2/3 quantile (linear) of the training-side |y - m7|; swing = s > tau (strict)."""
    tau = np.quantile(np.asarray(s_train, float), 2 / 3, axis=0)
    return np.asarray(s_eval, float) > tau[None, :], tau


def athlete_train_sd(day, train_end):
    """Per-athlete SD (ddof 0) of each answer over training-side calendar rows (TRAIN_START..train_end, observed values
    only); NaN with fewer than 2 observations."""
    d = day["date"].to_numpy().astype("datetime64[D]")
    rows = day.loc[(d >= TRAIN_START) & (d <= np.datetime64(train_end, "D"))]
    g = rows.groupby("athlete_id")[WELLNESS]
    sd, n = g.std(ddof=0), g.count()
    return sd.where(n >= 2)


def sd7(ws, scaler, ath_sd):
    """S2 numerator: SD (ddof 0) of the observed raw values in u-7..u-1; < 2 observed -> athlete training SD -> population
    training SD (scaler.wellness_scale)."""
    h = recovered_raw7(ws, scaler)
    cnt = np.isfinite(h).sum(1)
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            own = np.nanstd(h, 1, ddof=0)
    own = np.where(cnt >= 2, own, np.nan)
    ath = ath_sd.reindex(np.asarray(ws.athlete_id, str)).to_numpy(float)
    pop = np.broadcast_to(np.asarray(scaler.wellness_scale, float), own.shape)
    return np.where(np.isfinite(own), own, np.where(np.isfinite(ath), ath, pop))


def cell_included(share):
    return (share >= SHARE_LO) & (share <= SHARE_HI)


def within_athlete(score, label, ids, athletes):
    """Per athlete in `athletes` order: AUROC on that athlete's windows if >= 5 swings and >= 5 non-swings, else NaN."""
    ids = np.asarray(ids).astype(str)
    out = np.full(len(athletes), np.nan)
    for i, a in enumerate(athletes):
        m = ids == a
        npos = int(label[m].sum())
        if npos >= MIN_EACH and int(m.sum()) - npos >= MIN_EACH:
            out[i] = auroc(score[m], label[m])
    return out


def weighted_mean_draws(values, M):
    """values [A] with NaN = not eligible; M [draws, A] -> multiplicity-weighted mean per draw (NaN if no weight)."""
    v = np.asarray(values, float)
    ok = np.isfinite(v)
    Mw = np.asarray(M, float)[:, ok]
    tot = Mw.sum(1)
    return np.where(tot > 0, (Mw @ v[ok]) / np.where(tot > 0, tot, 1), np.nan)


def nanmean_stack(arrs):
    """Elementwise mean over a list of equal-shape arrays ignoring NaN (NaN where all are NaN)."""
    a = np.stack(arrs)
    cnt = np.isfinite(a).sum(0)
    return np.where(cnt > 0, np.nansum(a, 0) / np.maximum(cnt, 1), np.nan)


# ---------------------------------------------------------------- conformal
def conformal_quantile(resid, alpha):
    """The ceil((n + 1)(1 - alpha))-th smallest residual (+inf if that rank exceeds n)."""
    r = np.sort(np.asarray(resid, float))
    k = math.ceil((len(r) + 1) * (1 - alpha))
    return float("inf") if k > len(r) else float(r[k - 1])


def covered(y, pred, q):
    """y in the closed interval [pred - q, pred + q] (raw units, not rounded)."""
    y, p = np.asarray(y, float), np.asarray(pred, float)
    return (y >= p - q) & (y <= p + q)


def spread(rates, nominal):
    r = np.asarray(rates, float)
    return {"athletes": int(len(r)), "min": float(r.min()),
            **{f"p{k}": float(np.percentile(r, k)) for k in (10, 25, 50, 75, 90)},
            "share_below_nominal_minus_10pts": float((r < nominal - 0.10).mean())}


def coverage_label(cov, ci, nominal):
    if abs(cov - nominal) <= 0.03:
        return "calibrated"
    if cov < nominal - 0.03 and ci[1] < nominal:
        return "under-covers"
    if cov > nominal + 0.03 and ci[0] > nominal:
        return "over-covers"
    return "inconclusive"


def a1_label(delta, ci, quarter_deltas):
    lo, hi = ci
    if not (lo > 0 or hi < 0):
        return "inconclusive"
    up = lo > 0
    agree = sum((d > 0) if up else (d < 0) for d in quarter_deltas if np.isfinite(d))
    who = "V2 flags swings better than the 7-day SD" if up else "7-day SD better"
    return f"{who} (robust)" if agree >= 3 else f"favourable to {'V2' if up else '7-day SD'}, not robust"
