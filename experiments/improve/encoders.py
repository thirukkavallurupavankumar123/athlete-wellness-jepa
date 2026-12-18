"""Idea 2: encoder objectives. 64D architecture unchanged (synth_v1.stage2.models.build_model, imported).

Arms
  control    the frozen Stage-2 JEPA loss, exactly (synth_v1.stage2.losses.training_loss)
  aux_<lam>  JEPA loss + lam * athlete-weighted MSE of a linear head on the GRU context -> 7 standardized targets
  magnitude  unnormalized MSE alignment to the EMA target latent + VICReg variance (std >= 1) on prediction and
             online-future latents + 0.04 * VICReg covariance on the prediction (magnitude-preserving)
Optimizer/EMA/clip/batch exactly as the frozen loop (AdamW 1e-3 / 1e-4, batch 128, clip 1, EMA 0.99 after each step).
Epoch selection: every 5 epochs, a Ridge probe on L4 fitted on inner-train and scored on the inner slice (patience 6
evaluations, max 100 epochs) - the frozen rule with the inner slice in place of validation. Final encoders are retrained
on all training targets for the selected number of epochs with the same seed.
"""
import copy
import random

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from synth_v0.calendar_baselines import athlete_weights, fit_ridge
from synth_v1.stage2 import losses as s2
from synth_v1.stage2.models import build_model

ARMS = {"control": ("jepa", 0.0), "aux_0.3": ("aux", 0.3), "aux_1.0": ("aux", 1.0), "magnitude": ("magnitude", 0.0)}


class ArmModel(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.kind = kind
        self.model = build_model(64, "both")
        self.head = nn.Linear(64, 7) if kind == "aux" else None

    def parameters_to_train(self):
        params = list(self.model.online_parameters())
        return params + (list(self.head.parameters()) if self.head is not None else [])


def _vic_var(z):
    return F.relu(1. - torch.sqrt(z.var(0) + 1e-4)).mean()


def _vic_cov(z):
    zc = z - z.mean(0)
    c = zc.T @ zc / (len(z) - 1)
    return (c - torch.diag(torch.diag(c))).pow(2).sum() / z.shape[1]


def loss(arm, lam, x, future, ystd, w):
    m = arm.model
    if arm.kind == "jepa":
        return s2.training_loss(m, x, future, w)[0]
    if arm.kind == "aux":
        cap = {}
        hook = m.register_forward_hook(lambda mod, i, o: cap.__setitem__("out", o))
        try:
            total, _ = s2.training_loss(m, x, future, w)
        finally:
            hook.remove()
        return total + lam * (w * ((arm.head(cap["out"]["context"]) - ystd) ** 2).mean(1)).mean()
    m.validate_future(future)
    out = m(x)
    target = m.encode_target(future)
    online_future = m.online_wellness_encoder(future)
    align = (w * ((out["prediction"] - target.detach()) ** 2).mean(1)).mean()
    return align + _vic_var(out["prediction"]) + _vic_var(online_future) + 0.04 * _vic_cov(out["prediction"])


def representations(arm, x, batch=128):
    """L4 prediction, L3 context and (aux arms) the head's standardized output, eval/no-grad."""
    m = arm.model
    m.eval()
    if arm.head is not None:
        arm.head.eval()
    out = {"L4": [], "L3": [], "head": []}
    with torch.no_grad():
        X = torch.as_tensor(x, dtype=torch.float32)
        for s in range(0, len(X), batch):
            r = m(X[s:s + batch])
            out["L4"].append(r["prediction"]); out["L3"].append(r["context"])
            if arm.head is not None:
                out["head"].append(arm.head(r["context"]))
    return {k: torch.cat(v).numpy().astype(float) for k, v in out.items() if v}


def probe_score(arm, mon):
    """Frozen-rule epoch monitor: Ridge on L4 (inner-train fit, inner-slice alpha) scored on the inner slice."""
    from diagnostics.lib import Standardizer
    zt, zv = representations(arm, mon["x_fit"])["L4"], representations(arm, mon["x_val"])["L4"]
    st = Standardizer(zt, mon["ids_fit"])
    r = fit_ridge(st(zt), mon["y_fit"], mon["ids_fit"], st(zv), mon["y_val"], mon["ids_val"], mon["sd"])
    return float(r.validation_scores.min(0).mean())


def train(arm_name, seed, x, future, ystd, ids, epochs=100, monitor=None, eval_every=5, patience=6, log=print):
    kind, lam = ARMS[arm_name]
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    arm = ArmModel(kind)
    params = arm.parameters_to_train()
    if {id(p) for p in params} & {id(p) for p in arm.model.target_encoder.parameters()}:
        raise ValueError("EMA target entered optimizer")
    opt = torch.optim.AdamW(params, lr=1e-3, weight_decay=1e-4)
    X, Fu, Y = (torch.as_tensor(np.asarray(a, np.float32)) for a in (x, future, ystd))
    W = torch.as_tensor(athlete_weights(np.asarray(ids, str)), dtype=torch.float32)
    best, best_score, best_epoch, stale, history = None, float("inf"), None, 0, []
    for epoch in range(1, epochs + 1):
        arm.model.train()
        if arm.head is not None:
            arm.head.train()
        total = 0.
        for rows in torch.randperm(len(X), generator=gen).split(128):
            opt.zero_grad(set_to_none=True)
            l = loss(arm, lam, X[rows], Fu[rows], Y[rows], W[rows])
            if not torch.isfinite(l):
                raise ValueError("Nonfinite loss")
            l.backward()
            if any(p.grad is not None for p in arm.model.target_encoder.parameters()):
                raise ValueError("Target branch received gradients")
            nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            opt.step()
            arm.model.update_ema()
            total += float(l.detach()) * len(rows)
        rec = {"epoch": epoch, "train_loss": total / len(X)}
        if monitor is not None and (epoch % eval_every == 0 or epoch == epochs):
            score = probe_score(arm, monitor)
            rec["inner_probe"] = score
            if score < best_score:
                best_score, best_epoch, best, stale = score, epoch, copy.deepcopy(arm.state_dict()), 0
            else:
                stale += 1
            log(f"  {arm_name} s{seed} epoch {epoch} loss {rec['train_loss']:.5f} inner-probe {score:.5f} best {best_score:.5f}@{best_epoch}")
        history.append(rec)
        if monitor is not None and stale >= patience:
            break
    if monitor is not None:
        arm.load_state_dict(best)
    arm.eval()
    return arm, {"best_epoch": best_epoch, "inner_probe": best_score, "epochs_run": len(history), "history": history}
