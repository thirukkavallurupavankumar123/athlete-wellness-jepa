"""Stage S (protocol v2/protocols/S.md): the V2 spec daily front end under the V2-INC recipe.

SpecArm has the V1FinalArm interface used by v2.models.recipe (model.predictor, model.target_encoder,
model.encode_target, model.online_wellness_encoder, model.update_ema, head, parameters_to_train, forward -> context and
prediction (L4)). Daily front end: feature-wise encoders with missing tokens, metadata encoder, FiLM per modality and
gated fusion (v2/models/blocks.py, assembled as V2Model.daily); GRU 64 final state with the not-yet-seen prefix skipped;
V1 predictor; aux head 64 -> 7. JEPA target: EMA of the spec online wellness encoder (unconditioned).

Input [B,H,27] from spec_inputs: train values 0-2, train masks 3-5, wellness values 6-12, wellness masks 13-19,
flags 20-23, gap_log 24-25 (log1p of capped integer days-since, DECISIONS 7), not-yet-seen 26.
"""
import copy

import numpy as np
import torch
from torch import nn

from .blocks import D, FiLM, GatedFusion, MetadataEncoder, ModalityEncoder
from .temporal import run_gru

WIDTH = 27


class PackedModalityEncoder(ModalityEncoder):
    """ModalityEncoder that also accepts one packed tensor [.., 2F] = [values, masks] (the JEPA future format)."""

    def forward(self, values, masks=None):
        if masks is None:
            values, masks = values.chunk(2, -1)
        return super().forward(values, masks)


class SpecJEPA(nn.Module):
    def __init__(self, film=True, gate=True):
        super().__init__()
        self.training_encoder = PackedModalityEncoder(3)
        self.wellness_encoder = PackedModalityEncoder(7)
        self.metadata = MetadataEncoder()
        self.use_film = film
        if film:
            self.film_training, self.film_wellness = FiLM(), FiLM()
        self.fusion = GatedFusion(gate)
        self.gru = nn.GRU(D, D, 1, batch_first=True)
        self.predictor = nn.Sequential(nn.Linear(D, D), nn.GELU(), nn.LayerNorm(D), nn.Dropout(.1), nn.Linear(D, D))
        self.target_encoder = None                        # created by SpecArm after the aux head (creation order)

    @property
    def online_wellness_encoder(self):
        return self.wellness_encoder

    def online_parameters(self):
        return [p for n, p in self.named_parameters() if p.requires_grad and not n.startswith("target_encoder.")]

    @torch.no_grad()
    def encode_target(self, future):
        if future.ndim != 2 or future.shape[1] != 14 or not torch.all(future[:, 7:] == 1):
            raise ValueError("future must be [B,14] with complete masks")
        self.target_encoder.eval()
        return self.target_encoder(future)

    @torch.no_grad()
    def update_ema(self):
        online = dict(self.wellness_encoder.named_parameters())
        for name, t in self.target_encoder.named_parameters():
            if t.requires_grad or t.grad is not None:
                raise ValueError("EMA target must stay frozen")
            t.mul_(0.99).add_(online[name], alpha=0.01)

    @staticmethod
    def split(x):
        if x.ndim != 3 or x.shape[2] != WIDTH or not torch.isfinite(x).all():
            raise ValueError(f"expected finite [B,H,{WIDTH}]")
        flags = x[..., 20:24]
        if not torch.all((flags == 0) | (flags == 1)):
            raise ValueError("flags must be binary")
        valid = x[..., 26] < .5
        if not torch.all(valid[:, -1]):
            raise ValueError("day u-1 cannot be not-yet-seen")
        return {"train_val": x[..., 0:3], "train_mask": x[..., 3:6], "well_val": x[..., 6:13], "well_mask": x[..., 13:20],
                "flags": flags, "gap_log": x[..., 24:26]}, valid

    def daily(self, b, record=None):
        flags = b["flags"]
        c = self.metadata(flags, b["gap_log"])
        z_t = self.training_encoder(b["train_val"], b["train_mask"])
        z_w = self.wellness_encoder(b["well_val"], b["well_mask"])
        if self.use_film:
            ft, fw = self.film_training(z_t, c), self.film_wellness(z_w, c)
            if record is not None:
                record["film_training"] = self.film_training.lin(c)
                record["film_wellness"] = self.film_wellness.lin(c)
            z_t, z_w = ft, fw
        a_t, a_w = flags[..., 0:1], flags[..., 1:2]
        if record is not None:
            record["gates"] = self.fusion.gates(a_t * z_t, a_w * z_w, c, a_t, a_w)
        return self.fusion(z_t, z_w, c, a_t, a_w)


class SpecArm(nn.Module):
    """S1: spec front end + GRU final state + V1 predictor (L4) + aux head on the context (L3)."""

    def __init__(self, film=True, gate=True):
        super().__init__()
        self.model = SpecJEPA(film, gate)
        self.head = nn.Linear(D, 7)
        self.model.target_encoder = copy.deepcopy(self.model.wellness_encoder)
        self.model.target_encoder.requires_grad_(False)
        self.model.target_encoder.eval()

    def parameters_to_train(self):
        return self.model.online_parameters() + list(self.head.parameters())

    def forward(self, x, record=None):
        b, valid = self.model.split(x)
        Z = self.model.daily(b, record)
        _, h_last = run_gru(self.model.gru, Z, valid)
        return {"context": h_last, "prediction": self.model.predictor(h_last)}

    def train(self, mode=True):
        super().train(mode)
        self.model.target_encoder.eval()
        return self


def spec_inputs(ws, history=None):
    """V2 WindowSet -> [N,H,27] float32 (layout in the module docstring). Values are 0 where masked (data layer)."""
    w = ws if history is None else ws.last(history)
    parts = [w.train_val, w.train_mask, w.well_val, w.well_mask, w.flags, w.gap_log, w.not_yet_seen[..., None].astype(np.float32)]
    return np.concatenate(parts, -1).astype(np.float32)


@torch.no_grad()
def block_usage(arm, x, batch=256):
    """Evaluation-window summaries (analysis only): FiLM mean |gamma - 1| and mean |beta| per modality over observed
    days of that modality; fusion gate mean and SD per modality over real days; share of missing-token positions per
    modality among observed days."""
    arm.eval()
    X = torch.as_tensor(np.asarray(x, np.float32))
    acc = {k: [] for k in ("gt", "gw", "film_t_scale", "film_t_shift", "film_w_scale", "film_w_shift")}
    for s in range(0, len(X), batch):
        rec = {}
        xb = X[s:s + batch]
        arm(xb, rec)
        b, valid = arm.model.split(xb)
        ot, ow = (b["flags"][..., 0] > .5) & valid, (b["flags"][..., 1] > .5) & valid
        acc["gt"].append(rec["gates"][..., 0][valid]); acc["gw"].append(rec["gates"][..., 1][valid])
        for m, obs in (("t", ot), ("w", ow)):
            key = "film_training" if m == "t" else "film_wellness"
            if key in rec:
                gamma, beta = rec[key].chunk(2, -1)
                acc[f"film_{m}_scale"].append((gamma - 1).abs().mean(-1)[obs]); acc[f"film_{m}_shift"].append(beta.abs().mean(-1)[obs])
    out = {}
    for k, v in acc.items():
        if v:
            t = torch.cat(v)
            out[k + "_mean"] = float(t.mean())
            if k in ("gt", "gw"):
                out[k + "_sd"] = float(t.std(correction=0))
    xs = X.numpy()
    valid = xs[..., 26] < .5
    for m, (vals, flag) in {"training": (slice(3, 6), 20), "wellness": (slice(13, 20), 21)}.items():
        obs = valid & (xs[..., flag] > .5)
        out[f"missing_token_share_{m}"] = float(1 - xs[..., vals][obs].mean()) if obs.any() else float("nan")
    return out


def parameter_counts(film=True, gate=True):
    a = SpecArm(film, gate)
    m = a.model
    n = lambda mod: sum(p.numel() for p in mod.parameters())  # noqa: E731
    parts = {"training_encoder": n(m.training_encoder), "wellness_encoder": n(m.wellness_encoder), "metadata_encoder": n(m.metadata),
             "film": (n(m.film_training) + n(m.film_wellness)) if film else 0, "fusion": n(m.fusion), "gru": n(m.gru),
             "predictor": n(m.predictor), "aux_head": n(a.head)}
    online = sum(parts.values())
    assert online == sum(p.numel() for p in a.parameters_to_train())
    return {"parts": parts, "online_trainable": online, "ema_target_stored": n(m.target_encoder)}
