"""M1 = V2-INC (V1FinalArm "final") + a third modality "fitbit" (protocol §4.2). V2 code is imported, never modified.

- Input [B, 14, 39]: V2-INC's 27 channels, then F1..F6 standardized values (27-32) and masks (33-38).
- fitbit token: ModalityEncoder(12) + identity vector; present when any of the six masks is 1.
- Fusion generalised from 2 to K tokens (fusion_k); with K = 2 it is bit-identical to v1_front.Fusion.forward.
- Initialisation: V1FinalArm is built first, unchanged (same global RNG use as M0); the fitbit modules are then created
  inside torch.random.fork_rng() from manual_seed(FB_SEED_OFFSET + seed), a separate stream that leaves the global RNG
  state as M0 leaves it.
- Everything else (GRU, predictor, EMA target of the wellness encoder, aux head, aggregation "final") is M0's.
"""
import contextlib

import torch
from torch import nn

from v2.models import recipe
from v2.models.temporal import run_gru
from v2.models.v1_front import D, ModalityEncoder, V1FinalArm, to_inputs

FB_SEED_OFFSET = 10_000
WIDTH = 39


def fusion_k(f, tokens, presence, metadata):
    """v1_front.Fusion.forward with K = tokens.shape[2] modality tokens (same arithmetic, same order)."""
    batch, history, k = tokens.shape[:3]
    flat = torch.where(presence[..., None], tokens, 0.).reshape(-1, k, D)
    available, meta = presence.reshape(-1, k), metadata.reshape(-1, 6)
    active = available.any(dim=1)
    fused = f.empty_day.expand(batch * history, -1)
    idx = active.nonzero(as_tuple=True)[0]
    if len(idx):
        q = f.query.expand(len(idx), -1, -1)
        upd, _ = f.attention(f.query_norm(q), flat[active], flat[active],
                             key_padding_mask=~available[active], need_weights=False)
        st = q + f.attention_dropout(upd)
        st = st + f.ffn(f.ffn_norm(st))
        st = f.final_norm(st).squeeze(1)
        fused = fused.index_copy(0, idx, st)
    return f.daily_norm(fused + f.metadata_projection(meta)).reshape(batch, history, D)


class M1Arm(V1FinalArm):
    def __init__(self, seed, aggregation="final", aux=True, freeze_aggregation=False, baseline=None, freeze_baseline=False):
        if aggregation != "final" or baseline is not None:
            raise ValueError("M1 is V2-INC (final aggregation, no baseline inputs) + fitbit")
        super().__init__(aggregation, aux, freeze_aggregation, baseline, freeze_baseline)
        reg = self.model.backbone.registry
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(FB_SEED_OFFSET + int(seed))
            reg.encoders["modality_fitbit"] = ModalityEncoder(12)
            ident = nn.Parameter(torch.empty(D))
            nn.init.normal_(ident, std=.02)
            reg.identities["modality_fitbit"] = ident
        reg.names = ("training", "wellness", "fitbit")

    def forward(self, x):
        bb = self.model.backbone
        if x.ndim != 3 or x.shape[2] != WIDTH:
            raise ValueError(f"expected [B,H,{WIDTH}]")
        x26, meta, valid = bb.split(x[:, :, :27])
        fb = x[:, :, 27:39]
        if not torch.all((fb[:, :, 6:] == 0) | (fb[:, :, 6:] == 1)):
            raise ValueError("fitbit masks must be binary")
        tokens, presence = bb.registry({"training": x26[:, :, :6], "wellness": x26[:, :, 6:20], "fitbit": fb},
                                       {"training": meta[:, :, 0].bool(), "wellness": meta[:, :, 1].bool(),
                                        "fitbit": (fb[:, :, 6:] > .5).any(-1)})
        Z = fusion_k(bb.fusion, tokens, presence, meta)
        if bool(valid.all()):
            _, h = bb.gru(Z)
            context = h[-1]
        else:
            H, h_last = run_gru(bb.gru, Z, valid)
            observed = (meta[:, :, 0] > .5) | (meta[:, :, 1] > .5)
            context = self.aggregation(h_last, H, Z, valid, observed)
        return {"context": context, "prediction": self.model.predictor(context)}


@contextlib.contextmanager
def as_m1(seed, fitbit_for):
    """Run recipe.fit_v1_final as M1: the recipe builds M1Arm(seed) instead of V1FinalArm, and its inputs are V2-INC's
    27 channels + fitbit_for(ws) [N,14,12]. Restores the recipe module afterwards."""
    old_arm, old_inputs = recipe.V1FinalArm, recipe.to_inputs

    def inputs(ws, history=None, baseline=None):
        import numpy as np
        return np.concatenate([to_inputs(ws, history, baseline), fitbit_for(ws)], -1).astype(np.float32)

    recipe.V1FinalArm = lambda *a, **k: M1Arm(seed, *a, **k)
    recipe.to_inputs = inputs
    try:
        yield
    finally:
        recipe.V1FinalArm, recipe.to_inputs = old_arm, old_inputs
