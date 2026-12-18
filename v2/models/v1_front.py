"""The V1 64D JEPA (Stage-2 capacity model + aux head), re-implemented in V2 for H = 7..28 days.

Module types, construction order, initialisation and forward arithmetic follow the frozen V1 model exactly, so that
with H = 7 and the same seed the parameters, outputs and training trajectory are bit-identical to V1
(v2/tests/test_models_v1_fidelity.py). Generalisations:
- any history length H (input [B, H, 27]: V1's 26 daily channels + a not-yet-seen flag in channel 26);
- not-yet-seen prefix days are skipped by the GRU (temporal.run_gru); with no such days (always true at H = 7 under
  V1 eligibility) the GRU call is identical to V1's;
- an optional aggregation module after the GRU (temporal.AGGREGATIONS), created after the V1 modules and the aux head
  so that it does not change their initial values; "final" = V1 behaviour.
Daily channels: 0-5 training (3 values, 3 masks), 6-19 wellness (7 values, 7 masks), 20-25 metadata
(training_observed, wellness_observed, training_seen, wellness_seen, bounded gaps), 26 not_yet_seen.
"""
import copy

import numpy as np
import torch
from torch import nn

from .temporal import AGGREGATIONS, run_gru

D = 64
AGG_INIT_SEED = 20261206     # fixed, separate generator for aggregation modules (stage A, amendment B3)
PB_CLIP = 5.0                # stage B amendment C2: per-day deviations clipped to [-5, 5]
PB_WINDOW, PB_DAILY = 30, 10  # stage B input widths: [mean, SD, count/28] x 10 features; deviations x 10 features


class ModalityEncoder(nn.Sequential):
    def __init__(self, n_in):
        super().__init__(nn.Linear(n_in, 32), nn.GELU(), nn.LayerNorm(32), nn.Dropout(.1), nn.Linear(32, D))


class Registry(nn.Module):
    def __init__(self):
        super().__init__()
        self.names = ("training", "wellness")
        self.encoders = nn.ModuleDict({"modality_training": ModalityEncoder(6), "modality_wellness": ModalityEncoder(14)})
        self.identities = nn.ParameterDict({f"modality_{n}": nn.Parameter(torch.empty(D)) for n in self.names})
        for p in self.identities.values():
            nn.init.normal_(p, std=.02)

    def forward(self, features, presence):
        tokens, masks = [], []
        for n in self.names:
            x, present = features[n], presence[n]
            tok = self.encoders[f"modality_{n}"](torch.where(present[..., None], x, 0.))
            tok = tok + self.identities[f"modality_{n}"]
            tokens.append(torch.where(present[..., None], tok, 0.))
            masks.append(present)
        return torch.stack(tokens, dim=2), torch.stack(masks, dim=2)


class Fusion(nn.Module):
    """Per-day cross-attention of one learned query over the present modality tokens; empty days get a learned
    vector; plus a metadata projection; LayerNorm."""

    def __init__(self):
        super().__init__()
        self.empty_day = nn.Parameter(torch.empty(D))
        nn.init.normal_(self.empty_day, std=.02)
        self.metadata_projection = nn.Linear(6, D)
        self.daily_norm = nn.LayerNorm(D)
        self.query = nn.Parameter(torch.empty(1, 1, D))
        nn.init.normal_(self.query, std=.02)
        self.query_norm = nn.LayerNorm(D)
        self.attention = nn.MultiheadAttention(D, 4, dropout=.1, batch_first=True)
        self.attention_dropout = nn.Dropout(.1)
        self.ffn_norm = nn.LayerNorm(D)
        self.ffn = nn.Sequential(nn.Linear(D, 128), nn.GELU(), nn.Dropout(.1), nn.Linear(128, D), nn.Dropout(.1))
        self.final_norm = nn.LayerNorm(D)

    def forward(self, tokens, presence, metadata):
        batch, history = tokens.shape[:2]
        flat = torch.where(presence[..., None], tokens, 0.).reshape(-1, 2, D)
        available, meta = presence.reshape(-1, 2), metadata.reshape(-1, 6)
        active = available.any(dim=1)
        fused = self.empty_day.expand(batch * history, -1)
        idx = active.nonzero(as_tuple=True)[0]
        if len(idx):
            q = self.query.expand(len(idx), -1, -1)
            upd, _ = self.attention(self.query_norm(q), flat[active], flat[active],
                                    key_padding_mask=~available[active], need_weights=False)
            st = q + self.attention_dropout(upd)
            st = st + self.ffn(self.ffn_norm(st))
            st = self.final_norm(st).squeeze(1)
            fused = fused.index_copy(0, idx, st)
        return self.daily_norm(fused + self.metadata_projection(meta)).reshape(batch, history, D)


class Backbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.registry, self.fusion = Registry(), Fusion()
        self.gru = nn.GRU(D, D, 1, batch_first=True)

    @staticmethod
    def split(x):
        if x.ndim != 3 or x.shape[2] != 27 or not torch.isfinite(x).all():
            raise ValueError("expected finite [B,H,27]")
        meta = x[:, :, 20:26]
        if not torch.all((meta[:, :, :4] == 0) | (meta[:, :, :4] == 1)):
            raise ValueError("flags must be binary")
        valid = x[:, :, 26] < .5
        if not torch.all(valid[:, -1]):
            raise ValueError("day u-1 cannot be not-yet-seen")
        return x[:, :, :26], meta, valid

    def daily_states(self, x26, meta):
        tokens, presence = self.registry({"training": x26[:, :, :6], "wellness": x26[:, :, 6:20]},
                                         {"training": meta[:, :, 0].bool(), "wellness": meta[:, :, 1].bool()})
        return self.fusion(tokens, presence, meta)


class V1JEPA(nn.Module):
    """V1 CapacityJEPA64 equivalent: backbone, predictor and EMA target of the online wellness encoder."""

    def __init__(self):
        super().__init__()
        self.backbone = Backbone()
        self.predictor = nn.Sequential(nn.Linear(D, D), nn.GELU(), nn.LayerNorm(D), nn.Dropout(.1), nn.Linear(D, D))
        self.target_encoder = copy.deepcopy(self.online_wellness_encoder)
        self.target_encoder.requires_grad_(False)
        self.target_encoder.eval()

    @property
    def online_wellness_encoder(self):
        return self.backbone.registry.encoders["modality_wellness"]

    def train(self, mode=True):
        super().train(mode)
        self.target_encoder.eval()
        return self

    def online_parameters(self):
        return [p for p in self.parameters() if p.requires_grad]

    @torch.no_grad()
    def encode_target(self, future):
        if future.ndim != 2 or future.shape[1] != 14 or not torch.all(future[:, 7:] == 1):
            raise ValueError("future must be [B,14] with complete masks")
        self.target_encoder.eval()
        return self.target_encoder(future)

    @torch.no_grad()
    def update_ema(self):
        """theta_EMA <- 0.99 theta_EMA + 0.01 theta_online (literal constants, as V1)."""
        online = dict(self.online_wellness_encoder.named_parameters())
        for name, t in self.target_encoder.named_parameters():
            if t.requires_grad or t.grad is not None:
                raise ValueError("EMA target must stay frozen")
            t.mul_(0.99).add_(online[name], alpha=0.01)


class V1FinalArm(nn.Module):
    """V1 JEPA + aux head (64 -> 7) + optional aggregation. forward(x [B,H,27]) -> context, prediction (L4).

    The aggregation module is created last, inside torch.random.fork_rng() from the fixed AGG_INIT_SEED: the global RNG
    state (hence the V1-part initialisation and the dropout stream) is the same for every aggregation.
    freeze_aggregation=True keeps the module at its initial values and out of the optimizer (B3 check)."""

    def __init__(self, aggregation="final", aux=True, freeze_aggregation=False, baseline=None, freeze_baseline=False):
        super().__init__()
        self.model = V1JEPA()
        self.head = nn.Linear(D, 7) if aux else None
        self.aggregation_name = aggregation
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(AGG_INIT_SEED)
            self.aggregation = AGGREGATIONS[aggregation]()
        if freeze_aggregation:
            self.aggregation.requires_grad_(False)
        # stage B: personal-baseline projection, zero-initialised, from the same fixed separate generator
        self.baseline = baseline
        if baseline is not None:
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(AGG_INIT_SEED)
                if baseline == "window":          # B1: [mean, SD, count/28] x 10 -> added to the context
                    self.pb_proj = nn.Linear(PB_WINDOW, D)
                    nn.init.zeros_(self.pb_proj.bias)
                elif baseline == "daily":         # B2: clipped deviations x 10 -> added to each day's fused state
                    self.pb_proj = nn.Linear(PB_DAILY, D, bias=False)
                else:
                    raise ValueError(baseline)
                nn.init.zeros_(self.pb_proj.weight)
            if freeze_baseline:
                self.pb_proj.requires_grad_(False)

    def parameters_to_train(self):
        extra = [p for p in self.pb_proj.parameters() if p.requires_grad] if self.baseline is not None else []
        return self.model.online_parameters() + (list(self.head.parameters()) if self.head is not None else []) + \
            [p for p in self.aggregation.parameters() if p.requires_grad] + extra

    def baseline_daily(self, x):
        """B2 contribution per day [B,H,64]: P_B2(clip(pb_dev)); exactly zero where pb_dev is zero (no bias)."""
        return self.pb_proj(x[:, :, 27:27 + PB_DAILY].clamp(-PB_CLIP, PB_CLIP))

    def forward(self, x):
        bb = self.model.backbone
        width = 27 + {None: 0, "window": PB_WINDOW, "daily": PB_DAILY}[self.baseline]
        if x.ndim != 3 or x.shape[2] != width:
            raise ValueError(f"expected [B,H,{width}]")
        x26, meta, valid = bb.split(x[:, :, :27])
        Z = bb.daily_states(x26, meta)
        if self.baseline == "daily":
            Z = Z + self.baseline_daily(x)
        if self.aggregation_name == "final" and bool(valid.all()):
            _, h = bb.gru(Z)                  # V1's exact call
            H, h_last = None, h[-1]
            context = h_last
        else:
            H, h_last = run_gru(bb.gru, Z, valid)
            observed = (meta[:, :, 0] > .5) | (meta[:, :, 1] > .5)
            context = self.aggregation(h_last, H, Z, valid, observed)
        if self.baseline == "window":
            context = context + self.pb_proj(x[:, -1, 27:27 + PB_WINDOW])
        return {"context": context, "prediction": self.model.predictor(context)}

    def train(self, mode=True):
        super().train(mode)
        self.model.target_encoder.eval()
        return self


def parameter_counts(aggregation="final", baseline=None):
    a = V1FinalArm(aggregation, baseline=baseline)
    bb = a.model.backbone
    parts = {"registry": sum(p.numel() for p in bb.registry.parameters()),
             "fusion": sum(p.numel() for p in bb.fusion.parameters()),
             "gru": sum(p.numel() for p in bb.gru.parameters()),
             "predictor": sum(p.numel() for p in a.model.predictor.parameters()),
             "aux_head": sum(p.numel() for p in a.head.parameters()),
             "aggregation": sum(p.numel() for p in a.aggregation.parameters()),
             "baseline": sum(p.numel() for p in a.pb_proj.parameters()) if baseline else 0}
    return {"parts": parts, "online_trainable": sum(parts.values()),
            "ema_target_stored": sum(p.numel() for p in a.model.target_encoder.parameters())}


def to_inputs(ws, history=None, baseline=None):
    """V2 WindowSet -> [N,H,27] float32: V1's 26 channels (gaps as V1's bounded log1p(d)/log1p(28)) + NYS flag.
    baseline="window" appends the 30 per-window statistics [pb_mean, pb_sd, pb_count/28] (10 features each, over
    u-28..u-1) on every day; baseline="daily" appends the 10 per-day deviations pb_dev (0 where missing or NYS)."""
    w = ws if history is None else ws.last(history)
    gaps = (np.log1p(w.gap_days.astype(np.float64)) / np.log1p(28)).astype(np.float32)
    parts = [w.train_val, w.train_mask, w.well_val, w.well_mask, w.flags, gaps, w.not_yet_seen[..., None].astype(np.float32)]
    if baseline == "window":
        stats = np.concatenate([w.pb_mean, w.pb_sd, w.pb_count / 28.0], -1).astype(np.float32)        # [N,30]
        parts.append(np.broadcast_to(stats[:, None, :], (len(stats), w.train_val.shape[1], PB_WINDOW)))
    elif baseline == "daily":
        parts.append(w.pb_dev)
    elif baseline is not None:
        raise ValueError(baseline)
    return np.concatenate(parts, -1).astype(np.float32)
