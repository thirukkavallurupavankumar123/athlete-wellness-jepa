"""The V2 spec model, assembled from v2.models.blocks (used from stage D/L/E/F onward, not by stage T).

Per day: feature-wise training (3) and wellness (7) encoders -> metadata context c (16D) -> FiLM per modality ->
mask-aware gated fusion -> daily state (64D). Then the GRU over the history (not-yet-seen prefix skipped), an
aggregation module (final / attention / means), the projected residual predictor (predicted 64D latent) and a
residual decoder on the 7-day mean b (standardized space). EMA target: a copy of the UNCONDITIONED online wellness
encoder (no FiLM, no metadata), updated after each optimizer step, never optimized and never used at inference.
Inputs come from v2.data.WindowSet (batch()); personal-baseline inputs are added only in stage B (DECISIONS 10).
"""
import copy

import numpy as np
import torch
from torch import nn

from .blocks import DECODERS, FiLM, GatedFusion, MetadataEncoder, ModalityEncoder, ProjectedResidualPredictor
from .temporal import AGGREGATIONS, run_gru

KEYS = ("train_val", "train_mask", "well_val", "well_mask", "flags", "gap_log", "not_yet_seen", "baseline_std")


def batch(ws, rows=None, history=None):
    """WindowSet -> dict of float32 / bool tensors (inputs only; no targets)."""
    w = ws if history is None else ws.last(history)
    sel = slice(None) if rows is None else rows
    out = {}
    for k in KEYS:
        a = getattr(w, k)[sel]
        out[k] = torch.as_tensor(a) if a.dtype == bool else torch.as_tensor(np.asarray(a, np.float32))
    return out


class V2Model(nn.Module):
    def __init__(self, aggregation="attention", decoder="gated", film=True, gate=True, zero_init_correction=False):
        super().__init__()
        self.training_encoder = ModalityEncoder(3)
        self.wellness_encoder = ModalityEncoder(7)
        self.metadata = MetadataEncoder()
        self.film = film
        if film:
            self.film_training, self.film_wellness = FiLM(), FiLM()
        self.fusion = GatedFusion(gate)
        self.gru = nn.GRU(64, 64, 1, batch_first=True)
        self.aggregation = AGGREGATIONS[aggregation]()
        self.predictor = ProjectedResidualPredictor(zero_init_correction)
        self.decoder = DECODERS[decoder]()
        self.target_encoder = copy.deepcopy(self.wellness_encoder)
        self.target_encoder.requires_grad_(False)

    # ---------------------------------------------------------------- per day
    def daily(self, b):
        flags = b["flags"]
        c = self.metadata(flags, b["gap_log"])
        z_t = self.training_encoder(b["train_val"], b["train_mask"])
        z_w = self.wellness_encoder(b["well_val"], b["well_mask"])
        if self.film:
            z_t, z_w = self.film_training(z_t, c), self.film_wellness(z_w, c)
        return self.fusion(z_t, z_w, c, flags[..., 0:1], flags[..., 1:2])

    def forward(self, b):
        valid = ~b["not_yet_seen"]
        if not bool(valid[:, -1].all()):
            raise ValueError("day u-1 cannot be not-yet-seen")
        Z = self.daily(b)
        H, h_last = run_gru(self.gru, Z, valid)
        observed = (b["flags"][..., 0] > .5) | (b["flags"][..., 1] > .5)
        context = self.aggregation(h_last, H, Z, valid, observed)
        z_hat = self.predictor(context)
        return {"context": context, "prediction": z_hat, "forecast_std": self.decoder(z_hat, b["baseline_std"])}

    # ---------------------------------------------------------------- target branch
    @property
    def online_wellness_encoder(self):
        return self.wellness_encoder

    def train(self, mode=True):
        super().train(mode)
        self.target_encoder.eval()
        return self

    def online_parameters(self):
        return [p for p in self.parameters() if p.requires_grad]

    @torch.no_grad()
    def encode_target(self, y_std, mask=None):
        """Day-u wellness (standardized values, masks) -> 64D target latent, unconditioned, no gradients."""
        mask = torch.ones_like(y_std) if mask is None else mask
        self.target_encoder.eval()
        return self.target_encoder(y_std, mask)

    @torch.no_grad()
    def update_ema(self):
        online = dict(self.wellness_encoder.named_parameters())
        for name, t in self.target_encoder.named_parameters():
            if t.requires_grad or t.grad is not None:
                raise ValueError("EMA target must stay frozen")
            t.mul_(0.99).add_(online[name], alpha=0.01)


def parameter_counts(**kw):
    m = V2Model(**kw)
    n = lambda mod: sum(p.numel() for p in mod.parameters())
    parts = {"training_encoder": n(m.training_encoder), "wellness_encoder": n(m.wellness_encoder),
             "metadata_encoder": n(m.metadata),
             "film": (n(m.film_training) + n(m.film_wellness)) if m.film else 0,
             "fusion": n(m.fusion), "gru": n(m.gru), "aggregation": n(m.aggregation),
             "predictor": n(m.predictor), "decoder": n(m.decoder)}
    online = sum(parts.values())
    ema = sum(p.numel() for p in m.target_encoder.parameters())
    assert online == sum(p.numel() for p in m.online_parameters())
    return {"parts": parts, "online_trainable": online, "ema_target_stored": ema, "total_stored": online + ema}
