"""Seed aggregation (PREREGISTRATION_v1 section 7). Operates on METRIC values only.

Values are scalars (point estimates) or 1-D arrays of bootstrap draws. Anything with more than one
dimension (e.g. a predictions matrix) is refused: predictions are never ensembled.
"""
import numpy as np


def _metric(v, name):
    a = np.asarray(v, dtype=float)
    if a.ndim > 1:
        raise ValueError(f"{name}: seed aggregation takes metric values (scalar or 1-D draws), never predictions")
    return a


def ridge(values, width):
    """Mean over the three encoder-seed Ridge fits of one width."""
    return np.mean([_metric(values[f"d{width}_ridge_e{e}"], f"d{width}_ridge_e{e}") for e in (0, 1, 2)], axis=0)


def mlp(values, width):
    """Within each encoder seed: mean over the three probe seeds; then mean over encoder seeds."""
    per_encoder = [np.mean([_metric(values[f"d{width}_mlp_e{e}_p{p}"], f"d{width}_mlp_e{e}_p{p}") for p in (0, 1, 2)], axis=0)
                   for e in (0, 1, 2)]
    return np.mean(per_encoder, axis=0)


def v0(values, kind):
    keys = [f"v0_{kind}_both_s{s}" for s in (0, 1, 2)]
    if not all(k in values for k in keys):
        return None
    return np.mean([_metric(values[k], k) for k in keys], axis=0)


def aggregate(values):
    """Model-level metrics: d16/d64 Ridge and MLP seed means, baselines, and V0 controls if present."""
    out = {"d16_ridge": ridge(values, 16), "d64_ridge": ridge(values, 64),
           "d16_mlp": mlp(values, 16), "d64_mlp": mlp(values, 64),
           "rolling_mean_7d": _metric(values["rolling_mean_7d"], "rolling_mean_7d"),
           "persistence": _metric(values["persistence"], "persistence")}
    for kind in ("concat", "attention"):
        m = v0(values, kind)
        if m is not None:
            out[f"v0_{kind}"] = m
    return out


CONTRASTS = {
    "A": ("d64_ridge", "d16_ridge"),
    "B": ("d64_ridge", "rolling_mean_7d"),
    "C": ("d64_mlp", "d16_mlp"),
    "D": ("d64_ridge", "persistence"),
    "E_concat": ("d64_ridge", "v0_concat"),
    "E_attention": ("d64_ridge", "v0_attention"),
}


def contrasts(models):
    """Delta = first-named model - second (negative favours the first)."""
    return {k: models[a] - models[b] for k, (a, b) in CONTRASTS.items() if a in models and b in models}
