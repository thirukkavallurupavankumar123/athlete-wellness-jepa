"""JEPA on the unchanged supervised 16D attention context backbone."""
from __future__ import annotations

import copy
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .supervised_attention import SupervisedFusion


class AttentionJEPA(nn.Module):
    def __init__(self, variant="both"):
        super().__init__()
        self.variant = variant
        self.backbone = SupervisedFusion("attention", variant)
        self.backbone.head = nn.Identity()  # remove only the supervised head
        self.predictor = nn.Sequential(nn.Linear(16, 16), nn.GELU(), nn.LayerNorm(16),
                                       nn.Dropout(0.1), nn.Linear(16, 16))
        self.target_encoder = copy.deepcopy(self.online_wellness_encoder)
        self.target_encoder.requires_grad_(False)
        self.target_encoder.eval()
        for name, value in self.online_wellness_encoder.state_dict().items():
            if not torch.equal(value, self.target_encoder.state_dict()[name]):
                raise ValueError("EMA must initialize exactly from online wellness")

    @property
    def online_wellness_encoder(self):
        return self.backbone.registry.encoder_for("wellness")

    def train(self, mode=True):
        super().train(mode)
        self.target_encoder.eval()
        return self

    def forward(self, history):
        # Deliberately no future/target argument in the forecasting API.
        h = self.backbone.final_hidden(history)
        return {"context": h, "prediction": self.predictor(h)}

    @staticmethod
    def validate_future(future):
        if future.ndim != 2 or future.shape[1] != 14 or not len(future):
            raise ValueError("Future wellness must be nonempty [B,14]")
        if not torch.isfinite(future).all() or not torch.all(future[:, 7:] == 1):
            raise ValueError("Future targets must be finite, complete, with seven masks1")

    @torch.no_grad()
    def encode_target(self, future):
        self.validate_future(future)
        self.target_encoder.eval()
        return self.target_encoder(future)

    def online_parameters(self):
        return (p for p in self.parameters() if p.requires_grad)

    @torch.no_grad()
    def update_ema(self):
        online = dict(self.online_wellness_encoder.named_parameters())
        for name, target in self.target_encoder.named_parameters():
            if target.requires_grad or target.grad is not None:
                raise ValueError("EMA target must stay frozen with no gradients")
            target.mul_(0.99).add_(online[name], alpha=0.01)
        # Current Linear/LayerNorm encoder has no buffers. If buffers exist,
        # copy each named buffer exactly, including integer counters.
        buffers = dict(self.online_wellness_encoder.named_buffers())
        for name, target in self.target_encoder.named_buffers():
            target.copy_(buffers[name])
        self.target_encoder.eval()


def variance_penalty(z):
    if z.ndim != 2 or z.shape[1] != 16 or not len(z) or not torch.isfinite(z).all():
        raise ValueError("Variance penalty needs finite [B,16]")
    normalized = F.normalize(z, dim=-1)
    std = torch.sqrt(normalized.var(dim=0, correction=0) + 1e-4)
    return F.relu(0.5 / math.sqrt(16) - std).mean()


def training_loss(model, history, future, weights):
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
    return total, components


@torch.no_grad()
def extract_representations(model, history, future=None, batch_size=128):
    model.eval()
    x = torch.as_tensor(history, dtype=torch.float32)
    if not len(x):
        raise ValueError("Cannot extract empty representation set")
    arrays = {"context": [], "prediction": []}
    if future is not None:
        future = torch.as_tensor(future, dtype=torch.float32)
        if len(future) != len(x):
            raise ValueError("Diagnostic target rows must align")
        arrays["target"] = []
    for start in range(0, len(x), batch_size):
        out = model(x[start:start+batch_size])
        for name in ["context", "prediction"]:
            arrays[name].append(out[name].cpu().numpy())
        if future is not None:
            arrays["target"].append(model.encode_target(future[start:start+batch_size]).cpu().numpy())
    result = {name: np.concatenate(chunks) for name, chunks in arrays.items()}
    if any(value.shape != (len(x), 16) or not np.isfinite(value).all() for value in result.values()):
        raise ValueError("Nonfinite or malformed representations")
    return result


def parameter_counts():
    model = AttentionJEPA()
    components = {"registry": sum(p.numel() for p in model.backbone.registry.parameters()),
                  "fusion": sum(p.numel() for p in model.backbone.fusion.parameters()),
                  "gru": sum(p.numel() for p in model.backbone.gru.parameters()),
                  "predictor": sum(p.numel() for p in model.predictor.parameters())}
    return {"online_components": components, "online_trainable": sum(components.values()),
            "frozen_target": sum(p.numel() for p in model.target_encoder.parameters()),
            "total_including_target": sum(p.numel() for p in model.parameters())}


def latent_diagnostics(z):
    z = np.asarray(z, dtype=float)
    if z.ndim != 2 or z.shape[1] != 16 or len(z) < 2 or not np.isfinite(z).all():
        raise ValueError("Latent diagnostics need finite [N>=2,16]")
    norms = np.linalg.norm(z, axis=1)
    normalized = z / np.maximum(norms[:, None], 1e-12)
    def spectrum_and_rank(values):
        centered = values - values.mean(0)
        spectrum = np.maximum(np.linalg.eigvalsh(centered.T @ centered / len(values)), 0.)[::-1]
        trace = spectrum.sum()
        if trace <= 1e-12:
            return spectrum, 0.
        probabilities = spectrum[spectrum > 0.] / trace
        return spectrum, float(np.exp(-(probabilities * np.log(probabilities)).sum()))
    raw_spectrum, raw_rank = spectrum_and_rank(z)
    spectrum, rank = spectrum_and_rank(normalized)
    pairwise = ((normalized.sum(0) ** 2).sum() - (normalized ** 2).sum()) / (len(z) * (len(z)-1))
    return {"rows": len(z), "mean_l2_norm": float(norms.mean()),
            "raw_coordinate_std": z.std(0, ddof=0).tolist(),
            "normalized_coordinate_std": normalized.std(0, ddof=0).tolist(),
            "normalized_mean_std_ratio": float(normalized.std(0, ddof=0).mean() * 4),
            "covariance_eigenvalues": spectrum.tolist(), "raw_covariance_eigenvalues": raw_spectrum.tolist(),
            "centered_effective_rank": rank, "raw_centered_effective_rank": raw_rank,
            "mean_pairwise_cosine": float(np.clip(pairwise, -1., 1.)),
            "constant_screen": rank == 0.}
