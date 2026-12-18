"""Small supervised modality fusion controls; no JEPA or target encoder."""
from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import torch
from torch import nn

from .supervised_gru import prepare_daily_inputs


class ModalityEncoder(nn.Sequential):
    def __init__(self, input_size):
        super().__init__(nn.Linear(input_size, 16), nn.GELU(), nn.LayerNorm(16),
                         nn.Dropout(0.1), nn.Linear(16, 16))


class ModalityRegistry(nn.Module):
    """Named, registered encoders with stable identities and canonical ordering.

    A new modality is supplied at construction with its own encoder. No fusion
    code depends on the names or a fixed number of modalities.
    """

    def __init__(self, encoders: Mapping[str, nn.Module]):
        super().__init__()
        if not encoders or any(not name or "." in name for name in encoders):
            raise ValueError("Registry needs nonempty valid modality names")
        self.names = tuple(sorted(encoders))
        # Prefix registration keys: 'training' is a reserved nn.Module attribute.
        self.encoders = nn.ModuleDict({f"modality_{name}": encoders[name] for name in self.names})
        self.identities = nn.ParameterDict({f"modality_{name}": nn.Parameter(torch.empty(16)) for name in self.names})
        for identity in self.identities.values():
            nn.init.normal_(identity, std=0.02)

    def encoder_for(self, name):
        return self.encoders[f"modality_{name}"]

    def identity_for(self, name):
        return self.identities[f"modality_{name}"]

    def forward(self, features, presence):
        if set(features) != set(self.names) or set(presence) != set(self.names):
            raise ValueError("Features and presence must match registered names")
        tokens, masks, shape = [], [], None
        for name in self.names:
            x, present = features[name], presence[name]
            if x.ndim != 3 or present.shape != x.shape[:2] or present.dtype != torch.bool:
                raise ValueError("Expected modality [B,H,F] and boolean presence [B,H]")
            if shape is not None and x.shape[:2] != shape:
                raise ValueError("Modalities must share calendar positions")
            shape = x.shape[:2]
            if not torch.isfinite(x).all():
                raise ValueError("Nonfinite modality features")
            # Absent data cannot influence an encoder or its gradients.
            token = self.encoder_for(name)(torch.where(present[..., None], x, 0.))
            if token.shape != (*shape, 16):
                raise ValueError("Every registered encoder must produce [B,H,16]")
            token = token + self.identity_for(name)
            tokens.append(torch.where(present[..., None], token, 0.))
            masks.append(present)
        return torch.stack(tokens, dim=2), torch.stack(masks, dim=2)


class DailyFusion(nn.Module):
    """Variable-K attention or bounded encoded-concat control."""

    def __init__(self, modality_count, kind="attention"):
        super().__init__()
        if kind not in ("attention", "concat") or modality_count < 1:
            raise ValueError("Unknown fusion kind or empty registry")
        self.kind, self.modality_count = kind, modality_count
        self.empty_day = nn.Parameter(torch.empty(16))
        nn.init.normal_(self.empty_day, std=0.02)
        self.metadata_projection = nn.Linear(6, 16)
        self.daily_norm = nn.LayerNorm(16)
        if kind == "attention":
            self.query = nn.Parameter(torch.empty(1, 1, 16))
            nn.init.normal_(self.query, std=0.02)
            self.query_norm = nn.LayerNorm(16)
            self.attention = nn.MultiheadAttention(16, 2, dropout=0.1, batch_first=True)
            self.attention_dropout = nn.Dropout(0.1)
            self.ffn_norm = nn.LayerNorm(16)
            self.ffn = nn.Sequential(nn.Linear(16, 32), nn.GELU(), nn.Dropout(0.1),
                                     nn.Linear(32, 16), nn.Dropout(0.1))
            self.final_norm = nn.LayerNorm(16)
        else:
            # 16-D tokens + explicit presence bits + all six metadata fields.
            self.concat = nn.Sequential(nn.Linear(17 * modality_count + 6, 16),
                                        nn.GELU(), nn.LayerNorm(16), nn.Dropout(0.1), nn.Linear(16, 16))

    def forward(self, tokens, presence, metadata):
        if tokens.ndim != 4 or tokens.shape[2:] != (self.modality_count, 16):
            raise ValueError("Expected registered tokens [B,H,K,16]")
        if presence.shape != tokens.shape[:3] or presence.dtype != torch.bool or metadata.shape != (*tokens.shape[:2], 6):
            raise ValueError("Fusion masks or metadata shape mismatch")
        if not torch.isfinite(tokens).all() or not torch.isfinite(metadata).all():
            raise ValueError("Nonfinite fusion data")
        batch, history = tokens.shape[:2]
        flat = torch.where(presence[..., None], tokens, 0.).reshape(-1, self.modality_count, 16)
        available = presence.reshape(-1, self.modality_count)
        meta = metadata.reshape(-1, 6)
        active = available.any(dim=1)
        fused = self.empty_day.expand(batch * history, -1)
        indices = active.nonzero(as_tuple=True)[0]
        if len(indices):
            if self.kind == "attention":
                # Only active days enter MHA. All-masked softmax is impossible.
                query = self.query.expand(len(indices), -1, -1)
                update, _ = self.attention(self.query_norm(query), flat[active], flat[active],
                                           key_padding_mask=~available[active], need_weights=False)
                state = query + self.attention_dropout(update)
                state = state + self.ffn(self.ffn_norm(state))
                state = self.final_norm(state).squeeze(1)
            else:
                joined = torch.cat([flat[active].flatten(1), available[active].to(flat.dtype), meta[active]], dim=1)
                state = self.concat(joined)
            fused = fused.index_copy(0, indices, state)
        # Empty and nonempty days share explicit, always-visible metadata.
        return self.daily_norm(fused + self.metadata_projection(meta)).reshape(batch, history, 16)


class SupervisedFusion(nn.Module):
    def __init__(self, fusion_kind="attention", variant="both"):
        super().__init__()
        if variant not in ("both", "wellness_only"):
            raise ValueError("Unknown input variant")
        self.fusion_kind, self.variant = fusion_kind, variant
        self.registry = ModalityRegistry({"training": ModalityEncoder(6), "wellness": ModalityEncoder(14)})
        self.fusion = DailyFusion(len(self.registry.names), fusion_kind)
        self.gru = nn.GRU(16, 16, 1, batch_first=True)
        self.head = nn.Sequential(nn.Linear(16, 16), nn.GELU(), nn.LayerNorm(16),
                                  nn.Dropout(0.1), nn.Linear(16, 7))

    def daily_states(self, x):
        if x.ndim != 3 or tuple(x.shape[1:]) != (7, 26):
            raise ValueError("Supervised fusion input must be [B,7,26]")
        if not torch.isfinite(x).all():
            raise ValueError("Nonfinite daily input")
        if self.variant == "wellness_only":
            # Defense in depth: strict predictions cannot consume these fields.
            x = x.clone()
            x[:, :, :6] = 0.
            x[:, :, [20, 22, 24]] = 0.
        metadata = x[:, :, 20:]
        if not torch.all((metadata[:, :, :4] == 0) | (metadata[:, :, :4] == 1)):
            raise ValueError("Modality reporting flags must be binary")
        features = {"training": x[:, :, :6], "wellness": x[:, :, 6:20]}
        presence = {"training": metadata[:, :, 0].bool(), "wellness": metadata[:, :, 1].bool()}
        tokens, available = self.registry(features, presence)
        return self.fusion(tokens, available, metadata)

    def final_hidden(self, x):
        _, hidden = self.gru(self.daily_states(x))  # fresh zero state per window
        return hidden[-1]

    def forward(self, x):
        return self.head(self.final_hidden(x))


def prepare_inputs(windows, variant):
    x = prepare_daily_inputs(windows, variant)
    # Verify presence semantics before deriving masks from the daily metadata.
    if not np.array_equal(windows.training_present, windows.metadata[:, :, 0].astype(bool)) or not np.array_equal(windows.wellness_present, windows.metadata[:, :, 1].astype(bool)):
        raise ValueError("Saved presence flags disagree with daily metadata")
    return x


def parameter_counts(kind):
    model = SupervisedFusion(kind)
    parts = {name: sum(p.numel() for p in module.parameters()) for name, module in model.named_children()}
    return {"components": parts, "total": sum(parts.values())}
