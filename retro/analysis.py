"""Retrospective analysis of already-made predictions (RETRO_PROTOCOL_v1.1 sections 4-8).

Reuses, by import: confirmation.metric (frozen metric), confirmation.seeds (metric-level seed aggregation;
predictions are never averaged), confirmation.bootstrap (paired athlete and crossed athlete x week).
Labels come from retro.labels (the confirmation decision table is NOT used).
"""
import numpy as np

from confirmation import bootstrap as bs
from confirmation import metric, seeds
from confirmation._frozen import WELLNESS

from . import labels as lb

TEST_START, TEST_END = np.datetime64("2021-10-08"), np.datetime64("2021-12-31")
MIN_TARGETS = 14
CONTRASTS = {
    "A": ("d64_ridge", "d16_ridge"),
    "C": ("d64_mlp", "d16_mlp"),
    "B": ("d64_ridge", "rolling_mean_7d"),
    "D": ("d64_ridge", "persistence"),
    "E_ridge_concat": ("d64_ridge", "v0_concat"),
    "E_ridge_attention": ("d64_ridge", "v0_attention"),
    "E_ridge_gru": ("d64_ridge", "v0_gru"),
    "E_mlp_concat": ("d64_mlp", "v0_concat"),
    "E_mlp_attention": ("d64_mlp", "v0_attention"),
    "E_mlp_gru": ("d64_mlp", "v0_gru"),
}
RETENTION = ("A", "C")


def models(values):
    """Seed-aggregated model metrics from per-fit metric values (scalars or 1-D arrays)."""
    out = {"d16_ridge": seeds.ridge(values, 16), "d64_ridge": seeds.ridge(values, 64),
           "d16_mlp": seeds.mlp(values, 16), "d64_mlp": seeds.mlp(values, 64)}
    for b in ("rolling_mean_7d", "persistence"):
        if b in values:
            out[b] = np.asarray(values[b], float)
    for kind in ("concat", "attention", "gru"):
        m = seeds.v0(values, kind)
        if m is not None:
            out[f"v0_{kind}"] = m
    return out


def _quantiles(x):
    x = np.sort(np.asarray(x, float))
    q = np.quantile(x, [0.25, 0.5, 0.75])
    return {"n": int(x.size), "min": float(x[0]), "q25": float(q[0]), "median": float(q[1]), "q75": float(q[2]),
            "max": float(x[-1]), "count_negative": int((x < 0).sum())}


def population(y, preds, ids, dates, sd, replicates=bs.R_DEFAULT, seed=bs.SEED):
    """y [n,7]; preds {fit: [n,7]}; ids [n]; dates [n] datetime64[D]. Test-period targets only."""
    y, ids = np.asarray(y, float), np.asarray(ids).astype(str)
    dates = np.asarray(dates).astype("datetime64[D]")
    if not ((dates >= TEST_START) & (dates <= TEST_END)).all():
        raise ValueError("Retrospective analysis scores 2021-10-08..2021-12-31 targets only")
    per_fit, comps, wins, pervar = {}, {}, {}, {}
    athletes = None
    for f, p in preds.items():
        p = np.asarray(p, float)
        if p.shape != y.shape or not np.isfinite(p).all():
            raise ValueError(f"{f}: malformed predictions")
        s = metric.score(y, p, ids, sd)
        a, c = metric.athlete_composites(y, p, ids, sd)
        if abs(c.mean() - s) > 1e-12:
            raise AssertionError(f"{f}: composite mean differs from frozen metric")
        if athletes is None:
            athletes = a
        elif not np.array_equal(a, athletes):
            raise AssertionError("athlete order differs between fits")
        per_fit[f], comps[f] = float(s), c
        wins[f] = metric.window_composites(y, p, sd)
        pervar[f] = metric.per_variable(y, p, ids, sd)
    uniq, a_idx = np.unique(ids, return_inverse=True)
    if not np.array_equal(uniq, athletes):
        raise AssertionError("athlete index differs from metric order")
    weeks, w_idx = bs.week_index(dates)
    N, K = len(uniq), len(weeks)
    am = bs.athlete_multiplicities(N, replicates, seed)
    cam, cwm = bs.crossed_multiplicities(N, K, replicates, seed)
    if not np.array_equal(am, cam):
        raise AssertionError("crossed athlete draws must equal the primary athlete draws")
    adraws = bs.athlete_bootstrap(comps, am)
    cdraws, cdiag = bs.crossed_bootstrap(wins, a_idx, w_idx, N, K, cam, cwm)
    m_pt, m_a, m_c, m_ath = models(per_fit), models(adraws), models(cdraws), models(comps)
    contrasts, athlete_level = {}, {"athletes": [str(a) for a in uniq], "delta": {}}
    for k, (first, second) in CONTRASTS.items():
        if first not in m_pt or second not in m_pt:
            continue
        d = float(m_pt[first] - m_pt[second])
        ia, ic = bs.interval(m_a[first] - m_a[second]), bs.interval(m_c[first] - m_c[second])
        lab = lb.label(d, ia, ic)
        per_ath = m_ath[first] - m_ath[second]
        athlete_level["delta"][k] = [float(x) for x in per_ath]
        entry = {"first": first, "second": second, "delta": d, "pct_change_vs_comparator": 100.0 * d / float(m_pt[second]),
                 "athlete_ci": ia, "crossed_ci": ic, **lab, "per_athlete_delta": _quantiles(per_ath)}
        if k in RETENTION:
            dd = lb.dev_delta(k)
            entry.update(delta_dev=dd, retention_ratio=lb.retention(d, dd), did_not_reproduce=lb.did_not_reproduce(lab),
                         reproduction_statement=lb.reproduction_statement(lab))
        contrasts[k] = entry
    var_models = {}
    for i in range(7):
        for name, value in models({f: pervar[f][i] for f in per_fit}).items():
            var_models.setdefault(name, {})[WELLNESS[i]] = float(value)
    return {"athletes": int(N), "windows": int(len(ids)), "weeks": int(K),
            "first_target": str(dates.min()), "last_target": str(dates.max()),
            "per_fit": per_fit, "models": {k: float(v) for k, v in m_pt.items()},
            "contrasts": contrasts, "per_variable": var_models, "crossed_diagnostics": cdiag,
            "replicates": int(replicates), "seed": int(seed)}, athlete_level


def ge14_mask(ids):
    ids = np.asarray(ids).astype(str)
    u, inv, cnt = np.unique(ids, return_inverse=True, return_counts=True)
    return cnt[inv] >= MIN_TARGETS


def analyse(y, preds, ids, dates, sd, replicates=bs.R_DEFAULT, seed=bs.SEED):
    """Primary (all athletes with >= 1 window) and sensitivity (>= 14 windows) populations."""
    keep = ge14_mask(ids)
    primary, ath_p = population(y, preds, ids, dates, sd, replicates, seed)
    sens, ath_s = population(np.asarray(y)[keep], {f: np.asarray(p)[keep] for f, p in preds.items()},
                             np.asarray(ids)[keep], np.asarray(dates)[keep], sd, replicates, seed)
    ids = np.asarray(ids).astype(str)
    excluded = sorted(set(ids) - set(ids[keep]))
    sens["excluded_lt14"] = {"athletes": len(excluded), "windows": int((~keep).sum())}
    return {"primary_ge1": primary, "sensitivity_ge14": sens}, {"primary_ge1": ath_p, "sensitivity_ge14": ath_s}
