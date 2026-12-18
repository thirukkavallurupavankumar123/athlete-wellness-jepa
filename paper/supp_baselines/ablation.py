"""Arm 4 (protocol §7): V2-INC with the training-load input removed by input ablation. No model code is changed."""
import contextlib

import numpy as np
import torch

from v2.models import recipe
from v2.models.temporal import run_gru
from v2.models.v1_front import to_inputs

from paper.pmdata.model_m1 import fusion_k

TRAIN_ZERO = (0, 1, 2, 3, 4, 5, 20, 22)     # training values, masks, training_observed, training_seen
TRAIN_GAP, UNSEEN = 24, 1.0                 # days-since-training gap -> unseen placeholder log1p(28)/log1p(28)


def ablate(x):
    x = np.array(x, dtype=np.float32, copy=True)
    x[..., list(TRAIN_ZERO)] = 0.0
    x[..., TRAIN_GAP] = UNSEEN
    return x


def ablated_inputs(ws, history=None, baseline=None):
    return ablate(to_inputs(ws, history, baseline))


@contextlib.contextmanager
def wellness_only():
    """recipe.fit_v1_final with ablated inputs; restores recipe.to_inputs afterwards."""
    old = recipe.to_inputs
    recipe.to_inputs = ablated_inputs
    try:
        yield
    finally:
        recipe.to_inputs = old


def k1_forward(arm, x):
    """The K = 1 model (wellness token only, generalised fusion) with arm's weights. -> (context, prediction)."""
    bb = arm.model.backbone
    x26, meta, valid = bb.split(x)
    reg = bb.registry
    pres = meta[:, :, 1].bool()
    tok = reg.encoders["modality_wellness"](torch.where(pres[..., None], x26[:, :, 6:20], 0.)) + reg.identities["modality_wellness"]
    tok = torch.where(pres[..., None], tok, 0.)
    Z = fusion_k(bb.fusion, tok[:, :, None, :], pres[:, :, None], meta)
    if bool(valid.all()):
        _, h = bb.gru(Z)
        ctx = h[-1]
    else:
        H, h_last = run_gru(bb.gru, Z, valid)
        observed = (meta[:, :, 0] > .5) | (meta[:, :, 1] > .5)
        ctx = arm.aggregation(h_last, H, Z, valid, observed)
    return ctx, arm.model.predictor(ctx)
