"""Paired athlete bootstrap and crossed athlete x week bootstrap (PREREGISTRATION_v1 section 9, D2).

The same resample indices are applied to every fit: draws are generated once per population and
passed to every fit's re-scoring.
"""
import numpy as np
import pandas as pd

R_DEFAULT = 10_000
SEED = 1729


def _multiplicity(idx, n):
    r = idx.shape[0]
    m = np.zeros((r, n), dtype=np.int32)
    np.add.at(m, (np.repeat(np.arange(r), idx.shape[1]), idx.ravel()), 1)
    return m


def athlete_multiplicities(n_athletes, replicates=R_DEFAULT, seed=SEED):
    rng = np.random.default_rng(seed)
    return _multiplicity(rng.integers(0, n_athletes, size=(replicates, n_athletes)), n_athletes)


def crossed_multiplicities(n_athletes, n_weeks, replicates=R_DEFAULT, seed=SEED):
    """Athlete draws first (identical to the primary), then independent week draws, one generator."""
    rng = np.random.default_rng(seed)
    a = rng.integers(0, n_athletes, size=(replicates, n_athletes))
    w = rng.integers(0, n_weeks, size=(replicates, n_weeks))
    return _multiplicity(a, n_athletes), _multiplicity(w, n_weeks)


def athlete_bootstrap(composites, multiplicities):
    """composites: {fit: per-athlete composite [N] (athletes in sorted order)}.
    Returns {fit: draws [R]} = multiplicity-weighted equal-athlete mean, same draws for every fit."""
    m = multiplicities.astype(float)
    total = m.sum(1)
    return {f: (m @ np.asarray(c, float)) / total for f, c in composites.items()}


def week_index(dates):
    """Monday of the Monday-Sunday target week; returns (sorted week list, index per window)."""
    d = pd.to_datetime(pd.Series(dates))
    monday = (d - pd.to_timedelta(d.dt.dayofweek, unit="D")).dt.normalize().to_numpy("datetime64[D]")
    weeks, idx = np.unique(monday, return_inverse=True)
    return weeks, idx


def crossed_bootstrap(window_composites, athlete_idx, week_idx, n_athletes, n_weeks, a_mult, w_mult):
    """window_composites: {fit: per-window composite [n]}; athlete_idx/week_idx: [n] integer codes.

    Window weight = athlete multiplicity x week multiplicity. Per-athlete means use those weights; the
    fit metric is the equal-athlete mean weighted by athlete multiplicity over athletes with >= 1
    positively weighted window. Returns ({fit: draws [R] (NaN if no athlete remains)}, diagnostics).
    """
    C = np.zeros((n_athletes, n_weeks))
    np.add.at(C, (athlete_idx, week_idx), 1.0)
    wm = w_mult.astype(float)
    den = C @ wm.T                                   # [N, R]
    am = a_mult.T.astype(float)                      # [N, R]
    present = den > 0
    weight = am * present
    wsum = weight.sum(0)
    out = {}
    for f, comp in window_composites.items():
        S = np.zeros((n_athletes, n_weeks))
        np.add.at(S, (athlete_idx, week_idx), np.asarray(comp, float))
        num = S @ wm.T
        mean = np.divide(num, den, out=np.zeros_like(num), where=present)
        with np.errstate(invalid="ignore", divide="ignore"):
            out[f] = np.where(wsum > 0, (weight * mean).sum(0) / np.where(wsum > 0, wsum, 1), np.nan)
    dropout = ((am > 0) & ~present).any(0)
    diag = {"draws": int(a_mult.shape[0]), "fraction_draws_with_athlete_dropout": float(dropout.mean()),
            "draws_with_no_athlete_remaining": int((wsum == 0).sum()), "weeks": int(n_weeks), "athletes": int(n_athletes)}
    return out, diag


def interval(draws):
    d = np.asarray(draws, float)
    d = d[np.isfinite(d)]
    lo, hi = np.quantile(d, [0.025, 0.975])
    return {"lower": float(lo), "upper": float(hi), "half_width": float((hi - lo) / 2), "finite_draws": int(d.size)}
