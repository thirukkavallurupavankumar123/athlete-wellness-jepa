"""Baselines, metric and inference for PMData (protocol §4.3, §7). Pure functions.

Primary: equal-participant standardised MAE after rounding to an integer grid (per target, integers from the minimum
to the maximum training target of the fold); SDs = the fold scaler's wellness SDs (training-side calendar rows, V2's
definition). Secondary: unrounded RMSE. Pooling over folds: standardised errors of every evaluation target (each with
its own fold's SDs) are pooled per participant; composite = mean over the 7 targets; score = mean over participants.
"""
from math import comb

import numpy as np

from v2.stage_dc.run_dc import recovered_raw7, rolling_median_7d
from v2.stage_ri.frame import round_to_answers
from v2.stage_t import stats as S


# ---------------------------------------------------------------- baselines
def baselines(fd):
    ws, sc = fd.eval, fd.scaler
    h = recovered_raw7(ws, sc)                         # [N, 7 days, 7 vars], oldest first
    last = np.full(h.shape[::2], np.nan)
    for k in range(1, h.shape[1] + 1):
        take = np.isnan(last) & np.isfinite(h[:, -k])
        last[take] = h[:, -k][take]
    return {"median": rolling_median_7d(ws, sc), "mean": ws.baseline_raw.astype(float),
            "persistence": np.where(np.isnan(last), sc.fallback(ws.athlete_id), last)}


# ---------------------------------------------------------------- metric
def integer_grids(y_train):
    y = np.asarray(y_train, float)
    return [np.arange(np.round(y[:, k].min()), np.round(y[:, k].max()) + 1) for k in range(y.shape[1])]


def std_errors(fd, pred):
    """-> {"abs": |round(p) - y| / SD [N,7], "sq": (p - y)^2 / SD^2 [N,7]}."""
    sd = np.asarray(fd.scaler.wellness_scale, float)[None, :]
    y = fd.eval.y_raw.astype(float)
    p = np.asarray(pred, float)
    r = round_to_answers(p, integer_grids(fd.train.y_raw))
    return {"abs": np.abs(r - y) / sd, "sq": (p - y) ** 2 / sd ** 2}


def composites(ids, err, participants):
    """Per participant (in `participants` order; NaN if absent): primary and secondary composites."""
    ids = np.asarray(ids).astype(str)
    out = {"primary": np.full(len(participants), np.nan), "secondary": np.full(len(participants), np.nan)}
    for i, a in enumerate(participants):
        m = ids == a
        if m.any():
            out["primary"][i] = err["abs"][m].mean(0).mean()
            out["secondary"][i] = np.sqrt(err["sq"][m].mean(0)).mean()
    return out


def pooled(parts, participants):
    """parts: list of (ids, err) over folds -> composites over the pooled targets."""
    ids = np.concatenate([np.asarray(i).astype(str) for i, _ in parts])
    err = {k: np.concatenate([e[k] for _, e in parts]) for k in ("abs", "sq")}
    return composites(ids, err, participants)


# ---------------------------------------------------------------- inference
def sign_critical(n, alpha=0.05):
    """Smallest k with one-sided exact P(X >= k | n, 1/2) < alpha (n + 1 if none)."""
    for k in range(n + 1):
        if sum(comb(n, j) for j in range(k, n + 1)) / 2 ** n < alpha:
            return k
    return n + 1


def sign_p(k, n):
    return sum(comb(n, j) for j in range(k, n + 1)) / 2 ** n if n else 1.0


def contrast(d, mult):
    """d: per-participant seed-mean difference X - Y (no NaN). -> delta, CI, sign counts, one-sided p."""
    d = np.asarray(d, float)
    neg, pos = int((d < 0).sum()), int((d > 0).sum())
    n = neg + pos
    lo, hi = S.ci(d, mult)
    return {"delta": float(d.mean()), "ci": [float(lo), float(hi)], "participants": int(len(d)),
            "favour_first": neg, "favour_second": pos, "ties": int(len(d) - n), "n_untied": n,
            "sign_critical": sign_critical(n), "p_first": sign_p(neg, n), "p_second": sign_p(pos, n)}


def verdict(pooled_c, fold_deltas, robust_allowed=True):
    """Protocol §7.2 label for a pooled contrast with its per-fold point estimates."""
    lo, hi = pooled_c["ci"]
    if not (hi < 0 or lo > 0):
        return "inconclusive", {}
    first = hi < 0
    crit = {"ci_excludes_0": True,
            "folds_agree": int(sum((x < 0) if first else (x > 0) for x in fold_deltas)),
            "folds": len(fold_deltas),
            "sign_count": pooled_c["favour_first" if first else "favour_second"],
            "sign_critical": pooled_c["sign_critical"]}
    who = "first" if first else "second"
    if not robust_allowed:
        return f"descriptive: CI favours {who}", crit
    ok = crit["folds_agree"] >= 2 and crit["sign_count"] >= crit["sign_critical"]
    return (f"robust: {who} better" if ok else f"favourable to {who}, not robust"), crit
