"""Orchestrates the preregistered analysis on a predictions table + eligibility table.

No inference: inputs are already-made predictions. Order follows PREREGISTRATION_v1 section 16.
"""
import numpy as np
import pandas as pd

from . import bootstrap as bs
from . import decide, metric, seeds
from . import io as cio
from ._frozen import WELLNESS, frozen_target_sd
from .eligibility import exclusion_counts


def _population(pred, keys, sd, replicates, seed):
    fits = sorted(pred.fit_id.unique())
    per_fit, comps, wins, pervar, ath_comp = {}, {}, {}, {}, {}
    athletes = dates = None
    for f in fits:
        t, p, ids, d = cio.wide(pred, f, keys)
        if athletes is None:
            athletes, dates = ids, d
        elif not (np.array_equal(ids, athletes) and np.array_equal(d, dates)):
            raise cio.SchemaError("Fits are not aligned on keys")
        s = metric.score(t, p, ids, sd)                       # frozen metric
        a, c = metric.athlete_composites(t, p, ids, sd)
        if abs(c.mean() - s) > 1e-12:
            raise AssertionError(f"{f}: composite mean differs from frozen metric")
        per_fit[f], comps[f] = s, c
        wins[f] = metric.window_composites(t, p, sd)
        pervar[f] = metric.per_variable(t, p, ids, sd)
        ath_comp[f] = dict(zip(a, c))
    uniq, a_idx = np.unique(athletes, return_inverse=True)
    weeks, w_idx = bs.week_index(dates)
    N, K = len(uniq), len(weeks)
    am = bs.athlete_multiplicities(N, replicates, seed)
    adraws = bs.athlete_bootstrap(comps, am)
    cam, cwm = bs.crossed_multiplicities(N, K, replicates, seed)
    if not np.array_equal(am, cam):
        raise AssertionError("Crossed athlete draws must equal the primary athlete draws")
    cdraws, cdiag = bs.crossed_bootstrap(wins, a_idx, w_idx, N, K, cam, cwm)
    models_pt = seeds.aggregate(per_fit)
    models_a, models_c = seeds.aggregate(adraws), seeds.aggregate(cdraws)
    con_pt, con_a, con_c = seeds.contrasts(models_pt), seeds.contrasts(models_a), seeds.contrasts(models_c)
    comps_out = {}
    for k in con_pt:
        ia, ic = bs.interval(con_a[k]), bs.interval(con_c[k])
        lab = decide.label(ia, ic)
        comps_out[k] = {"delta": float(con_pt[k]), "athlete": ia, "crossed": ic, **lab}
    hier = decide.gatekeeping({k: comps_out[k] for k in decide.HIERARCHY})
    for k in decide.HIERARCHY:
        comps_out[k]["interpretation"] = hier[k]["interpretation"]
    for k in comps_out:
        if k.startswith("E_"):
            comps_out[k]["interpretation"] = "exploratory (outside the hierarchy)"
    # Per-variable descriptive metrics: the same seed aggregation, applied variable by variable.
    var_models = {}
    for i in range(7):
        for name, value in seeds.aggregate({f: pervar[f][i] for f in per_fit}).items():
            var_models.setdefault(name, []).append(float(value))
    ath_delta = {a: float(np.mean([ath_comp[f"d64_ridge_e{e}"][a] for e in (0, 1, 2)]) -
                          np.mean([ath_comp[f"d16_ridge_e{e}"][a] for e in (0, 1, 2)])) for a in uniq}
    return {"athletes": int(N), "windows": int(len(athletes)), "weeks": int(K),
            "first_target": str(dates.min()), "last_target": str(dates.max()),
            "per_fit": per_fit, "models": {k: float(v) for k, v in models_pt.items()},
            "comparisons": comps_out, "crossed_diagnostics": cdiag,
            "per_variable": {m: dict(zip(WELLNESS, map(float, v))) for m, v in var_models.items()},
            "athlete_delta_A": ath_delta, "replicates": int(replicates), "seed": int(seed)}


def run(predictions, eligibility, replicates=bs.R_DEFAULT, seed=bs.SEED, sd=None, secondary=None,
        identity=None, duplicate_report=None):
    """predictions/eligibility: io schemas. secondary: None (NOT ESTIMABLE) or (predictions, eligibility)."""
    sd = frozen_target_sd() if sd is None else np.asarray(sd, float)
    pred = cio.validate_predictions(predictions, sd)
    elig = cio.validate_eligibility(eligibility)
    results = {"identity": identity or {}, "duplicate_resolution": duplicate_report or {},
               "exclusions": exclusion_counts(elig), "populations": {}}
    for pop in ("primary", "ge1"):
        keys = cio.population_keys(elig, pop)
        results["populations"][pop] = _population(pred, keys, sd, replicates, seed) if len(keys) else None
    if secondary is None:
        results["secondary_availability_cutoff"] = {"status": "NOT ESTIMABLE",
                                                    "reason": "source lacks submission timestamps (PREREGISTRATION_v1 s.12.1)"}
    else:
        sp, se = secondary
        sp, se = cio.validate_predictions(sp, sd), cio.validate_eligibility(se)
        results["secondary_availability_cutoff"] = {"status": "estimated (descriptive only)",
                                                    "result": _population(sp, cio.population_keys(se, "primary"), sd, replicates, seed)}
    return results
