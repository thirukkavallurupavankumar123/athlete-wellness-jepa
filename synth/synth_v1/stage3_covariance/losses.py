"""Exact Stage-2 base operations plus the single approved covariance term."""
import torch
from torch.nn import functional as F
from synth_v1.stage2.losses import variance_penalty, extract_representations, latent_diagnostics


def covariance_penalty(p):
    if p.ndim != 2 or p.shape[1] != 64 or p.dtype != torch.float32 or p.device.type != 'cpu' or not torch.isfinite(p).all():
        raise ValueError('Covariance requires finite CPU float32 [B,64]')
    if len(p) < 2:
        return p.sum() * 0.
    z = 8. * F.normalize(p, p=2., dim=1, eps=1e-12)
    centered = z - z.mean(dim=0, keepdim=True)
    covariance = centered.T @ centered / (len(p)-1)
    off_diagonal = ~torch.eye(64, dtype=torch.bool, device=p.device)
    return covariance[off_diagonal].square().mean()


def training_loss(model, history, future, weights, covariance_coefficient=.01):
    if covariance_coefficient not in (0., .01):
        raise ValueError("Only disabled fixture mode and approved lambda .01 are allowed")
    model.validate_future(future)
    if len(history) != len(future) or weights.shape != (len(history),) or not torch.isfinite(weights).all() or not torch.all(weights > 0):
        raise ValueError("Training future and positive athlete weights must align")
    out = model(history)
    target = model.encode_target(future)
    # This future-only online call is a training regularizer, never context.
    online_future = model.online_wellness_encoder(future)
    prediction_normalized = F.normalize(out["prediction"], dim=-1)
    target_normalized = F.normalize(target.detach(), dim=-1)
    alignment = ((1. - (prediction_normalized * target_normalized).sum(-1)) * weights).mean()
    prediction_variance = variance_penalty(out["prediction"])
    future_variance = variance_penalty(online_future)
    total = alignment + prediction_variance + future_variance
    components = {"alignment": alignment, "prediction_variance": prediction_variance,
                  "online_future_variance": future_variance, "total": total,
                  "prediction_l2_norm": out["prediction"].norm(dim=-1).mean().detach(),
                  "target_l2_norm": target.norm(dim=-1).mean().detach()}
    covariance = covariance_penalty(out["prediction"]) if covariance_coefficient else total.new_zeros(())
    weighted = covariance_coefficient * covariance
    components.update(covariance=covariance, weighted_covariance=weighted)
    if covariance_coefficient:
        total = total + weighted
    components["total"] = total
    return total, components


