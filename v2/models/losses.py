"""Losses.

Default JEPA objective (DECISIONS 6, V1 exactly):
    total = alignment + var(prediction) + var(online_wellness_encoder(future)),   weights 1 : 1 : 1
    alignment = mean_i w_i (1 - cos(prediction_i, stopgrad(target_i)))         w = athlete weights (mean 1)
    var(z)    = mean_d relu(0.5/sqrt(D) - sqrt(Var_batch(normalize(z))_d + 1e-4))
V1 final adds lam * athlete-weighted MSE of a linear aux head on the context (lam = 0.3).

Stage-L arms only (not used before stage L): forecast MAE (athlete-balanced, training-SD units) and the hybrid
    L = forecast + lam_a * alignment + lam_v * variance.
"""
import math

import torch
from torch.nn import functional as F


def variance_penalty(z):
    if z.ndim != 2 or not len(z) or not torch.isfinite(z).all():
        raise ValueError("variance penalty needs finite [B,D]")
    normalized = F.normalize(z, dim=-1)
    std = torch.sqrt(normalized.var(dim=0, correction=0) + 1e-4)
    return F.relu(0.5 / math.sqrt(z.shape[1]) - std).mean()


def alignment(prediction, target, weights):
    pn = F.normalize(prediction, dim=-1)
    tn = F.normalize(target.detach(), dim=-1)
    return ((1. - (pn * tn).sum(-1)) * weights).mean()


def jepa_v1(model, out, future, weights):
    """V1 JEPA loss given the forward output `out` of the history (no second forward pass)."""
    if len(future) != len(out["prediction"]) or weights.shape != (len(future),) or not torch.all(weights > 0):
        raise ValueError("future, weights and batch must align")
    target = model.encode_target(future)
    online_future = model.online_wellness_encoder(future)      # training regularizer only, never context
    a = alignment(out["prediction"], target, weights)
    pv = variance_penalty(out["prediction"])
    fv = variance_penalty(online_future)
    return a + pv + fv, {"alignment": a, "prediction_variance": pv, "online_future_variance": fv}


def aux_mse(head, context, ystd, weights):
    return (weights * ((head(context) - ystd) ** 2).mean(1)).mean()


def forecast_mae(pred_std, y_std, weights, mask=None):
    """Athlete-balanced MAE in training-SD units; mask [B,7] selects observed targets (all observed by eligibility)."""
    err = (pred_std - y_std).abs()
    if mask is not None:
        err = (err * mask).sum(1) / mask.sum(1).clamp(min=1)
    else:
        err = err.mean(1)
    return (weights * err).mean()


def hybrid(pred_std, y_std, weights, prediction, target, online_latents, lam_align=0.1, lam_var=1.0, mask=None):
    """Spec hybrid objective (stage L only): forecast MAE + lam_align * alignment + lam_var * V1 variance terms."""
    f = forecast_mae(pred_std, y_std, weights, mask)
    a = alignment(prediction, target, weights)
    v = sum(variance_penalty(z) for z in online_latents)
    return f + lam_align * a + lam_var * v, {"forecast": f, "alignment": a, "variance": v}


# ---------------------------------------------------------------- stage L objectives (protocol v2/protocols/L.md §3)
L1_FORECAST, L1_JEPA = 1.0, 0.1


def l1_hybrid_mse(model, head, out, future, ystd, weights):
    """L1: 1.0 x forecast-head MSE + 0.1 x (alignment + prediction variance + online-future variance), V1 terms."""
    _, parts = jepa_v1(model, out, future, weights)
    f = aux_mse(head, out["context"], ystd, weights)
    j = parts["alignment"] + parts["prediction_variance"] + parts["online_future_variance"]
    return L1_FORECAST * f + L1_JEPA * j, {"forecast": f, **parts}


def l2_supervised(head, out, ystd, weights):
    """L2: forecast-head MSE only (no JEPA terms, no EMA target)."""
    f = aux_mse(head, out["context"], ystd, weights)
    return f, {"forecast": f}
