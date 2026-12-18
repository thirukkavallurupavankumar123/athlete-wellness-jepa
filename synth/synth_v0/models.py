"""Synth V0 models (PyTorch).

Shapes: B = batch, T = history days (7), K = modalities (2), D = d_model (64).
"""
from __future__ import annotations

import copy
import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import N_TRAIN_FEATURES, N_WELL_FEATURES, ModelConfig

TRAINING, WELLNESS = 0, 1


class MLPEncoder(nn.Module):
    """in -> Linear -> GELU -> LayerNorm -> Dropout -> Linear -> D (handoff §3/§4)."""

    def __init__(self, d_in: int, d_hidden: int, d_out: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, d_hidden),
            nn.GELU(),
            nn.LayerNorm(d_hidden),
            nn.Dropout(dropout),
            nn.Linear(d_hidden, d_out),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class CrossAttentionFusion(nn.Module):
    """One learned state query attends over the available modality tokens (§5-6).

    Pre-norm block: x = q + MHA(LN(q), LN(tokens)); x = x + FFN(LN(x)); out = LN(x).
    Missing modalities are excluded via key_padding_mask. Days with no modality
    get a learned EMPTY_DAY_STATE (the day is kept in the sequence).
    """

    def __init__(self, cfg: ModelConfig, n_modalities: int = 2):
        super().__init__()
        d = cfg.d_model
        self.query = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        self.modality_emb = nn.Parameter(torch.randn(n_modalities, d) * 0.02)
        self.ln_q = nn.LayerNorm(d)
        self.ln_kv = nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, cfg.n_heads, dropout=cfg.dropout, batch_first=True)
        self.ln_ffn = nn.LayerNorm(d)
        self.ffn = nn.Sequential(
            nn.Linear(d, cfg.ffn_hidden), nn.GELU(), nn.Dropout(cfg.dropout),
            nn.Linear(cfg.ffn_hidden, d), nn.Dropout(cfg.dropout),
        )
        self.ln_out = nn.LayerNorm(d)
        self.empty_state = nn.Parameter(torch.randn(d) * 0.02)

    def forward(self, tokens: torch.Tensor, present: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # tokens (M, K, D), present (M, K) bool
        M = tokens.shape[0]
        tokens = tokens + self.modality_emb.unsqueeze(0)
        any_present = present.any(-1)
        # For all-empty rows unmask everything so softmax stays finite (no NaN in
        # forward or backward); those rows are overwritten by EMPTY_DAY_STATE.
        pad_mask = (~present) & any_present.unsqueeze(-1)
        q = self.query.expand(M, -1, -1)
        kv = self.ln_kv(tokens)
        a, w = self.attn(self.ln_q(q), kv, kv, key_padding_mask=pad_mask,
                         need_weights=True, average_attn_weights=True)
        x = q + a
        x = x + self.ffn(self.ln_ffn(x))
        x = self.ln_out(x).squeeze(1)
        x = torch.where(any_present.unsqueeze(-1), x, self.empty_state.expand_as(x))
        return x, w.squeeze(1)          # w: (M, K) attention on each modality


class ConcatFusion(nn.Module):
    """Ablation: masked concatenation of modality tokens + presence flags -> MLP."""

    def __init__(self, cfg: ModelConfig, n_modalities: int = 2):
        super().__init__()
        d = cfg.d_model
        self.net = nn.Sequential(
            nn.Linear(n_modalities * d + n_modalities, cfg.ffn_hidden),
            nn.GELU(),
            nn.LayerNorm(cfg.ffn_hidden),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.ffn_hidden, d),
        )
        self.ln_out = nn.LayerNorm(d)
        self.empty_state = nn.Parameter(torch.randn(d) * 0.02)

    def forward(self, tokens: torch.Tensor, present: torch.Tensor) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        pf = present.float()
        z = tokens * pf.unsqueeze(-1)
        x = self.ln_out(self.net(torch.cat([z.flatten(1), pf], dim=-1)))
        x = torch.where(present.any(-1, keepdim=True), x, self.empty_state.expand_as(x))
        return x, None


class ContextBackbone(nn.Module):
    """Modality encoders -> per-day fusion -> 1-layer GRU over 7 calendar days."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        d = cfg.d_model
        self.train_enc = MLPEncoder(N_TRAIN_FEATURES, cfg.enc_hidden, d, cfg.dropout)
        self.well_enc = MLPEncoder(N_WELL_FEATURES, cfg.enc_hidden, d, cfg.dropout)
        if cfg.fusion == "cross_attention":
            self.fusion = CrossAttentionFusion(cfg)
        elif cfg.fusion == "concat":
            self.fusion = ConcatFusion(cfg)
        else:
            raise ValueError(cfg.fusion)
        self.gru = nn.GRU(d, d, num_layers=1, batch_first=True)

    def forward(self, xt, mt, xw, mw) -> Dict[str, torch.Tensor]:
        B, T, _ = xt.shape
        et = self.train_enc(xt.reshape(B * T, -1))
        ew = self.well_enc(xw.reshape(B * T, -1))
        tokens = torch.stack([et, ew], dim=1)                       # (B*T, 2, D)
        present = torch.stack([mt.reshape(-1), mw.reshape(-1)], 1)  # (B*T, 2)
        s, attn = self.fusion(tokens, present)
        s = s.view(B, T, -1)
        _, h = self.gru(s)
        out = {"h": h[-1], "s": s}
        if attn is not None:
            out["attn"] = attn.view(B, T, -1)
        return out


def mlp_head(d_in: int, d_hidden: int, d_out: int, dropout: float) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(d_in, d_hidden), nn.GELU(), nn.LayerNorm(d_hidden),
        nn.Dropout(dropout), nn.Linear(d_hidden, d_out),
    )


class JEPA(nn.Module):
    """Context backbone + predictor; EMA copy of the wellness encoder as target."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.backbone = ContextBackbone(cfg)
        self.predictor = mlp_head(cfg.d_model, cfg.pred_hidden, cfg.d_model, cfg.dropout)
        self.target_encoder = copy.deepcopy(self.backbone.well_enc)
        for p in self.target_encoder.parameters():
            p.requires_grad_(False)
        self.target_encoder.eval()

    def train(self, mode: bool = True):
        super().train(mode)
        self.target_encoder.eval()      # never dropout in the target branch
        return self

    def forward(self, xt, mt, xw, mw, xw_target: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        out = self.backbone(xt, mt, xw, mw)
        out["pred"] = self.predictor(out["h"])
        if xw_target is not None:
            with torch.no_grad():
                out["target"] = self.target_encoder(xw_target)
        return out

    @torch.no_grad()
    def ema_update(self, momentum: float):
        for pt, po in zip(self.target_encoder.parameters(), self.backbone.well_enc.parameters()):
            pt.mul_(momentum).add_(po.detach(), alpha=1.0 - momentum)
        for bt, bo in zip(self.target_encoder.buffers(), self.backbone.well_enc.buffers()):
            bt.copy_(bo)


def jepa_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return (1.0 - F.cosine_similarity(pred, target.detach(), dim=-1)).mean()


def variance_penalty(z: torch.Tensor, gamma: float = 1.0, eps: float = 1e-4) -> torch.Tensor:
    """Hinge on per-dim std of L2-normalised embeddings. Applied after
    normalisation because the cosine loss is scale-invariant (a raw-scale
    variance term could be satisfied by just inflating the norm)."""
    zn = F.normalize(z, dim=-1)
    std = torch.sqrt(zn.var(dim=0) + eps)
    return F.relu(gamma / math.sqrt(z.shape[-1]) - std).mean()


@torch.no_grad()
def collapse_stats(z: torch.Tensor) -> Dict[str, float]:
    """std_ratio ~1 for well-spread unit vectors, ->0 under collapse.
    erank = effective rank (exp entropy of singular values), in [1, D]."""
    zn = F.normalize(z.float(), dim=-1)
    d = zn.shape[-1]
    std_ratio = zn.std(dim=0).mean().item() * math.sqrt(d)
    sv = torch.linalg.svdvals(zn - zn.mean(0, keepdim=True))
    p = sv / sv.sum().clamp_min(1e-12)
    erank = torch.exp(-(p * torch.log(p.clamp_min(1e-12))).sum()).item()
    return {"std_ratio": std_ratio, "erank": erank}


# ----------------------------- supervised baselines ------------------------ #
class SupervisedGRU(nn.Module):
    """Plain neural forecasting baseline: per-day raw features -> GRU -> 7 outputs."""

    def __init__(self, cfg: ModelConfig, n_out: int = 7):
        super().__init__()
        d_in = N_TRAIN_FEATURES + 1 + N_WELL_FEATURES + 1
        self.gru = nn.GRU(d_in, cfg.d_model, batch_first=True)
        self.drop = nn.Dropout(cfg.dropout)
        self.head = nn.Linear(cfg.d_model, n_out)

    def forward(self, xt, mt, xw, mw, **_) -> Dict[str, torch.Tensor]:
        x = torch.cat([xt, mt.float().unsqueeze(-1), xw, mw.float().unsqueeze(-1)], dim=-1)
        _, h = self.gru(x)
        return {"h": h[-1], "y": self.head(self.drop(h[-1]))}


class SupervisedBackbone(nn.Module):
    """Same backbone as JEPA, trained end-to-end on the targets. Isolates the
    value of the JEPA *objective* from the value of the *architecture*."""

    def __init__(self, cfg: ModelConfig, n_out: int = 7):
        super().__init__()
        self.backbone = ContextBackbone(cfg)
        self.head = mlp_head(cfg.d_model, cfg.pred_hidden, n_out, cfg.dropout)

    def forward(self, xt, mt, xw, mw, **_) -> Dict[str, torch.Tensor]:
        out = self.backbone(xt, mt, xw, mw)
        out["y"] = self.head(out["h"])
        return out
