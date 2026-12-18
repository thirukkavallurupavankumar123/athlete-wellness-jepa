"""Stage-T statistics (protocol v2/protocols/T.md §5-§7 and amendments A1-A4). Pure functions; unit-tested.

Bootstraps follow experiments/robustness_dev PROTOCOL §6 [A5] (re-implemented with confirmation.bootstrap):
per-quarter paired whole-athlete CI and a combined CI from one multiplicity matrix over the union of athletes.
"""
import numpy as np

from confirmation import bootstrap as bs

DRAWS, SEED = 2000, 1729
MARGIN = 0.002


def multiplicities(n):
    return bs.athlete_multiplicities(n, DRAWS, SEED)


def ci(per_athlete, mult):
    """Paired athlete-bootstrap 95% percentile CI of an equal-athlete mean (diagnostics.lib.ci without `present`)."""
    m = mult.astype(float)
    draws = (m @ np.asarray(per_athlete, float)) / np.where(m.sum(1) > 0, m.sum(1), np.nan)
    iv = bs.interval(draws)
    return [iv["lower"], iv["upper"]]


def combined(per_quarter, confirmatory=False):
    """per_quarter: {q: {"athletes": sorted ids, "athlete_delta": [n], "delta": float, "ci": [lo, hi]}}.
    One multiplicity matrix over the sorted union of athletes; per draw, each quarter's multiplicity-weighted
    equal-athlete mean of the athlete deltas; the statistic is the unweighted mean over quarters."""
    union = sorted(set().union(*[set(v["athletes"]) for v in per_quarter.values()]))
    pos = {a: i for i, a in enumerate(union)}
    M = multiplicities(len(union)).astype(float)
    draws, deltas = [], {}
    for q, v in per_quarter.items():
        Mq = M[:, [pos[a] for a in v["athletes"]]]
        tot = Mq.sum(1)
        draws.append((Mq @ np.asarray(v["athlete_delta"], float)) / np.where(tot > 0, tot, np.nan))
        deltas[q] = float(v["delta"])
    stat = np.mean(draws, 0)
    iv = bs.interval(stat)
    lo, hi = iv["lower"], iv["upper"]
    n_neg = sum(d < 0 for d in deltas.values())
    out = {"per_quarter": {q: {"delta": deltas[q], "ci": per_quarter[q]["ci"]} for q in per_quarter},
           "mean_delta": float(np.mean(list(deltas.values()))), "combined_ci": [lo, hi],
           "quarters_favouring_first": int(n_neg), "quarters_favouring_second": int(sum(d > 0 for d in deltas.values())),
           "athletes_in_union": len(union), "draws_with_empty_quarter": int((~np.isfinite(stat)).sum())}
    if confirmatory:
        robust = (hi < 0 or lo > 0) and n_neg >= 3
        out["label"] = "robust" if robust else ("not robust (comparator better)" if lo > 0 else "not robust")
    else:
        out["label"] = "descriptive"
    return out


def choose_history(inner, margin=MARGIN):
    """A1: inner = {7: x, 14: y, 28: z} (mean over quarters of seed-mean inner scores). Start at 7; a longer H replaces
    the current choice only if it is lower by >= margin. Returns (H*, list of steps)."""
    best, steps = 7, []
    for h in (14, 28):
        gain = inner[best] - inner[h]
        accept = gain >= margin - 1e-12
        steps.append({"candidate": h, "against": best, "inner_gain": float(gain), "accepted": bool(accept)})
        if accept:
            best = h
    return best, steps


# ---------------------------------------------------------------- swing / stable (A4)
def swing_scores(y, base, sd):
    """s = |y - 7-day mean| / SD per cell, [N,7]."""
    return np.abs(np.asarray(y, float) - np.asarray(base, float)) / np.asarray(sd, float)[None, :]


def sd_rule(y, base, sd):
    """Rule 1: labels [N,7], 1 = swing (s >= 1), 0 = stable."""
    return (swing_scores(y, base, sd) >= 1).astype(int)


def tercile_thresholds(y_train, base_train, sd):
    """Rule 2 thresholds: per target, the 1/3 and 2/3 quantiles of s over the training-side windows -> [2,7]."""
    return np.quantile(swing_scores(y_train, base_train, sd), [1 / 3, 2 / 3], axis=0)


def tercile_rule(y, base, sd, thresholds):
    """Rule 2 labels [N,7]: 0 stable (<= q1/3), 1 middle, 2 big swing (> q2/3)."""
    s = swing_scores(y, base, sd)
    q1, q2 = thresholds
    return np.where(s <= q1[None, :], 0, np.where(s <= q2[None, :], 1, 2))


def v1_window_rule(y, base, sd):
    """Rule 3 (diagnostics/run_diagnostics.py §4b): window swing = mean over targets of s; terciles at the evaluation
    windows' own 1/3 and 2/3 quantiles. Returns (labels [N,7] broadcast per window, thresholds [2])."""
    w = swing_scores(y, base, sd).mean(1)
    q = np.quantile(w, [1 / 3, 2 / 3])
    lab = np.where(w <= q[0], 0, np.where(w <= q[1], 1, 2))
    return np.repeat(lab[:, None], 7, 1), q


def bin_stats(y, pred, ids, sd, labels, n_bins):
    """Per bin: equal-athlete standardized MAE over the bin's cells (athletes with >= 1 cell), share of total
    |error|/SD, cell and athlete counts."""
    e = np.abs(np.asarray(pred, float) - np.asarray(y, float)) / np.asarray(sd, float)[None, :]
    ids = np.asarray(ids)
    total = e.sum()
    out = []
    for b in range(n_bins):
        m = labels == b
        per = [e[ids == a][m[ids == a]].mean() for a in np.unique(ids) if m[ids == a].any()]
        out.append({"mae": float(np.mean(per)) if per else float("nan"), "share_of_error": float(e[m].sum() / total),
                    "cells": int(m.sum()), "share_of_cells": float(m.mean()), "athletes": len(per)})
    return out


def mean_bin_stats(stats_per_seed):
    """Average bin_stats over seeds (mae and share); counts are seed-independent."""
    out = []
    for parts in zip(*stats_per_seed):
        out.append({**parts[0], "mae": float(np.mean([p["mae"] for p in parts])),
                    "share_of_error": float(np.mean([p["share_of_error"] for p in parts]))})
    return out


def choose_sequential(order, inner, margin=MARGIN):
    """Generic simplicity rule: start at order[0]; each later candidate replaces the current choice only if its inner
    score is lower by >= margin. choose_history is the special case order = (7, 14, 28)."""
    best, steps = order[0], []
    for c in order[1:]:
        gain = inner[best] - inner[c]
        accept = gain >= margin - 1e-12
        steps.append({"candidate": c, "against": best, "inner_gain": float(gain), "accepted": bool(accept)})
        if accept:
            best = c
    return best, steps


# ---------------------------------------------------------------- stage B diagnostics (diagnostics/run_diagnostics.py §4a, §4c)
def bias_share(y, pred, ids, sd):
    """§4a: E = (pred - y)/SD; per athlete bias_a = mean E (per target). Returns (share = mean_a mean_v bias^2 /
    mean_a mean_v E^2, MAE after oracle per-athlete debias = mean_a mean_v |E - bias_a|)."""
    E = (np.asarray(pred, float) - np.asarray(y, float)) / np.asarray(sd, float)[None, :]
    ids = np.asarray(ids)
    b2, ms, deb = [], [], []
    for a in np.unique(ids):
        e = E[ids == a]
        bias = e.mean(0)
        b2.append(float((bias ** 2).mean())); ms.append(float((e ** 2).mean())); deb.append(float(np.abs(e - bias).mean()))
    return float(np.mean(b2) / np.mean(ms)), float(np.mean(deb))


def dispersion(y, pred, ids):
    """§4c per target: overall SD ratio, within-athlete SD ratio (athlete means removed), within-athlete calibration
    slope (regression of demeaned truth on demeaned prediction)."""
    import pandas as pd
    y, pred, ids = np.asarray(y, float), np.asarray(pred, float), np.asarray(ids)
    demean = lambda v: v - pd.Series(v).groupby(ids).transform("mean").to_numpy()  # noqa: E731
    out = []
    for i in range(y.shape[1]):
        dp, dy = demean(pred[:, i]), demean(y[:, i])
        out.append({"sd_ratio": float(pred[:, i].std() / y[:, i].std()), "within_athlete_sd_ratio": float(dp.std() / dy.std()),
                    "within_athlete_calibration_slope": float(np.polyfit(dp, dy, 1)[0])})
    return out
