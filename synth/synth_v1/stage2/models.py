"""The approved 64D configuration; the 16D factory returns the original V0 class."""
import copy
import torch
from torch import nn
from synth_v0.jepa_attention import AttentionJEPA


class ModalityEncoder64(nn.Sequential):
    def __init__(self, input_size):
        super().__init__(nn.Linear(input_size, 32), nn.GELU(), nn.LayerNorm(32),
                         nn.Dropout(.1), nn.Linear(32, 64))


class Registry64(nn.Module):
    def __init__(self):
        super().__init__()
        self.names = ('training', 'wellness')
        self.encoders = nn.ModuleDict({'modality_training': ModalityEncoder64(6),
                                       'modality_wellness': ModalityEncoder64(14)})
        self.identities = nn.ParameterDict({f'modality_{n}': nn.Parameter(torch.empty(64)) for n in self.names})
        for identity in self.identities.values():
            nn.init.normal_(identity, std=.02)

    def encoder_for(self, name):
        return self.encoders[f'modality_{name}']

    def forward(self, features, presence):
        if set(features) != set(self.names) or set(presence) != set(self.names):
            raise ValueError('Exactly the two approved modalities are required')
        tokens, masks = [], []
        for name in self.names:
            x, present = features[name], presence[name]
            if present.dtype != torch.bool or present.shape != x.shape[:2] or not torch.isfinite(x).all():
                raise ValueError('Invalid modality data')
            token = self.encoder_for(name)(torch.where(present[..., None], x, 0.))
            token = token + self.identities[f'modality_{name}']
            tokens.append(torch.where(present[..., None], token, 0.))
            masks.append(present)
        return torch.stack(tokens, dim=2), torch.stack(masks, dim=2)


class Fusion64(nn.Module):
    def __init__(self):
        super().__init__()
        self.empty_day = nn.Parameter(torch.empty(64))
        nn.init.normal_(self.empty_day, std=.02)
        self.metadata_projection = nn.Linear(6, 64)
        self.daily_norm = nn.LayerNorm(64)
        self.query = nn.Parameter(torch.empty(1, 1, 64))
        nn.init.normal_(self.query, std=.02)
        self.query_norm = nn.LayerNorm(64)
        self.attention = nn.MultiheadAttention(64, 4, dropout=.1, batch_first=True)
        self.attention_dropout = nn.Dropout(.1)
        self.ffn_norm = nn.LayerNorm(64)
        self.ffn = nn.Sequential(nn.Linear(64, 128), nn.GELU(), nn.Dropout(.1), nn.Linear(128, 64), nn.Dropout(.1))
        self.final_norm = nn.LayerNorm(64)

    def forward(self, tokens, presence, metadata):
        if tokens.ndim != 4 or tokens.shape[2:] != (2, 64) or presence.shape != tokens.shape[:3] or presence.dtype != torch.bool:
            raise ValueError('Invalid token or presence shape')
        if metadata.shape != (*tokens.shape[:2], 6) or not torch.isfinite(tokens).all() or not torch.isfinite(metadata).all():
            raise ValueError('Invalid metadata/tokens')
        batch, history = tokens.shape[:2]
        flat = torch.where(presence[..., None], tokens, 0.).reshape(-1, 2, 64)
        available, meta = presence.reshape(-1, 2), metadata.reshape(-1, 6)
        active = available.any(dim=1)
        fused = self.empty_day.expand(batch*history, -1)
        indices = active.nonzero(as_tuple=True)[0]
        if len(indices):
            query = self.query.expand(len(indices), -1, -1)
            update, _ = self.attention(self.query_norm(query), flat[active], flat[active],
                                       key_padding_mask=~available[active], need_weights=False)
            state = query+self.attention_dropout(update)
            state = state+self.ffn(self.ffn_norm(state))
            state = self.final_norm(state).squeeze(1)
            fused = fused.index_copy(0, indices, state)
        return self.daily_norm(fused+self.metadata_projection(meta)).reshape(batch, history, 64)


class Backbone64(nn.Module):
    def __init__(self, variant):
        super().__init__()
        self.variant = variant
        self.registry, self.fusion = Registry64(), Fusion64()
        self.gru = nn.GRU(64, 64, 1, batch_first=True)

    def daily_states(self, x):
        if x.ndim != 3 or tuple(x.shape[1:]) != (7, 26) or not torch.isfinite(x).all():
            raise ValueError('Expected finite [B,7,26] histories')
        if self.variant == 'wellness_only':
            x = x.clone()
            x[:, :, :6] = 0.
            x[:, :, [20, 22, 24]] = 0.
        meta = x[:, :, 20:]
        if not torch.all((meta[:, :, :4] == 0) | (meta[:, :, :4] == 1)):
            raise ValueError('Reporting flags must be binary')
        tokens, presence = self.registry({'training': x[:, :, :6], 'wellness': x[:, :, 6:20]},
            {'training': meta[:, :, 0].bool(), 'wellness': meta[:, :, 1].bool()})
        return self.fusion(tokens, presence, meta)

    def final_hidden(self, x):
        _, hidden = self.gru(self.daily_states(x))
        return hidden[-1]


class CapacityJEPA64(AttentionJEPA):
    """Reuse dimension-independent V0 forward, EMA, future validation and train-mode policy."""
    def __init__(self, variant='both'):
        nn.Module.__init__(self)
        if variant not in ('both', 'wellness_only'):
            raise ValueError('Unapproved variant')
        self.variant = variant
        self.backbone = Backbone64(variant)
        self.predictor = nn.Sequential(nn.Linear(64, 64), nn.GELU(), nn.LayerNorm(64), nn.Dropout(.1), nn.Linear(64, 64))
        self.target_encoder = copy.deepcopy(self.online_wellness_encoder)
        self.target_encoder.requires_grad_(False)
        self.target_encoder.eval()


def build_model(dimension, variant):
    if dimension == 16:
        return AttentionJEPA(variant)
    if dimension == 64:
        return CapacityJEPA64(variant)
    raise ValueError('Only exact V0 16D and the approved 64D candidate are permitted')


def parameter_counts(dimension):
    model = build_model(dimension, 'both')
    parts = {n: sum(p.numel() for p in getattr(model.backbone, n).parameters()) for n in ('registry', 'fusion', 'gru')}
    parts['predictor'] = sum(p.numel() for p in model.predictor.parameters())
    frozen = sum(p.numel() for p in model.target_encoder.parameters())
    return {'online_components': parts, 'online_trainable': sum(parts.values()), 'frozen_target': frozen,
            'total_including_target': sum(parts.values())+frozen}
