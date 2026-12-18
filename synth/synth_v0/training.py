"""Training loops (PyTorch).

Model selection for JEPA uses the *validation linear-probe score* (ridge probe
fit on train embeddings, scored on val), not the JEPA loss, per handoff §10/§16.
"""
from __future__ import annotations

import copy
import math
import time
from typing import Callable, Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F

from .config import ModelConfig, TrainConfig
from .data import WindowArrays
from .models import (
    JEPA,
    SupervisedBackbone,
    SupervisedGRU,
    collapse_stats,
    jepa_loss,
    variance_penalty,
)
from .probes import fit_linear_probe


def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)


class Tensors:
    def __init__(self, wa: WindowArrays, device: str):
        f = lambda a, dt=torch.float32: torch.as_tensor(a, dtype=dt, device=device)
        self.xt, self.xw = f(wa.xt), f(wa.xw)
        self.mt, self.mw = f(wa.mt, torch.bool), f(wa.mw, torch.bool)
        self.xw_target = f(wa.xw_target)
        self.y_z = f(wa.y_z)
        self.n = len(wa)

    def batch(self, idx) -> Dict[str, torch.Tensor]:
        idx = idx.to(self.xt.device)
        return {"xt": self.xt[idx], "mt": self.mt[idx], "xw": self.xw[idx], "mw": self.mw[idx],
                "xw_target": self.xw_target[idx], "y_z": self.y_z[idx]}


def _batches(n: int, bs: int, rng: Optional[np.random.Generator]):
    order = rng.permutation(n) if rng is not None else np.arange(n)
    for i in range(0, n, bs):
        yield torch.as_tensor(order[i:i + bs])


def _momentum(tc: TrainConfig, step: int, total: int) -> float:
    if tc.ema_momentum_final is None:
        return tc.ema_momentum
    frac = min(step / max(total, 1), 1.0)
    return tc.ema_momentum_final - (tc.ema_momentum_final - tc.ema_momentum) * (math.cos(math.pi * frac) + 1) / 2


@torch.no_grad()
def embed(model, T: Tensors, bs: int = 2048) -> Dict[str, np.ndarray]:
    model.eval()
    outs: Dict[str, List[np.ndarray]] = {}
    for idx in _batches(T.n, bs, None):
        b = T.batch(idx)
        o = model(b["xt"], b["mt"], b["xw"], b["mw"], xw_target=b["xw_target"]) if isinstance(model, JEPA) \
            else model(b["xt"], b["mt"], b["xw"], b["mw"])
        for k in ("h", "pred", "target", "y", "attn"):
            if k in o:
                outs.setdefault(k, []).append(o[k].cpu().numpy())
    return {k: np.concatenate(v) for k, v in outs.items()}


def train_jepa(tr: WindowArrays, va: WindowArrays, mc: ModelConfig, tc: TrainConfig,
               y_scale: np.ndarray, log: Callable[[str], None] = print):
    set_seed(tc.seed)
    rng = np.random.default_rng(tc.seed)
    model = JEPA(mc).to(tc.device)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=tc.lr, weight_decay=tc.weight_decay)
    Ttr, Tva = Tensors(tr, tc.device), Tensors(va, tc.device)
    steps_per_epoch = math.ceil(Ttr.n / tc.batch_size)
    total = steps_per_epoch * tc.epochs
    step, best, best_state, bad_rounds, history = 0, float("inf"), None, 0, []
    t0 = time.time()
    for epoch in range(1, tc.epochs + 1):
        model.train()
        ep_loss, ep_var = [], []
        for idx in _batches(Ttr.n, tc.batch_size, rng):
            b = Ttr.batch(idx)
            out = model(b["xt"], b["mt"], b["xw"], b["mw"], xw_target=b["xw_target"])
            loss = jepa_loss(out["pred"], out["target"])
            if tc.var_reg_weight > 0:
                # Regularise the online predictions and the online wellness
                # encoder on target-day inputs (the EMA target follows it).
                z_online = model.backbone.well_enc(b["xw_target"])
                vr = variance_penalty(out["pred"], tc.var_reg_gamma) + variance_penalty(z_online, tc.var_reg_gamma)
                loss = loss + tc.var_reg_weight * vr
                ep_var.append(vr.item())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, tc.grad_clip)
            opt.step()
            step += 1
            model.ema_update(_momentum(tc, step, total))
            ep_loss.append(loss.item())

        if epoch % tc.eval_every == 0 or epoch == tc.epochs:
            etr, eva = embed(model, Ttr), embed(model, Tva)
            val_loss = float(np.mean(1 - np.sum(_l2n(eva["pred"]) * _l2n(eva["target"]), axis=1)))
            probe = fit_linear_probe(etr["pred"], tr.y_raw, eva["pred"], va.y_raw, tc.probe_alphas, y_scale)
            val_score = float((np.abs(probe.predict(eva["pred"]) - va.y_raw).mean(0) / y_scale).mean())
            cs_t = collapse_stats(torch.as_tensor(eva["target"]))
            cs_p = collapse_stats(torch.as_tensor(eva["pred"]))
            rec = {"epoch": epoch, "train_loss": float(np.mean(ep_loss)), "val_jepa_loss": val_loss,
                   "val_probe_mae_std": val_score, "target_std_ratio": cs_t["std_ratio"],
                   "target_erank": cs_t["erank"], "pred_std_ratio": cs_p["std_ratio"], "pred_erank": cs_p["erank"],
                   "var_pen": float(np.mean(ep_var)) if ep_var else 0.0, "sec": time.time() - t0}
            history.append(rec)
            flag = "  <-- COLLAPSE WARNING" if min(cs_t["std_ratio"], cs_p["std_ratio"]) < 0.1 else ""
            log(f"[jepa/{mc.fusion}/s{tc.seed}] ep {epoch:3d} loss {rec['train_loss']:.4f} "
                f"val_jepa {val_loss:.4f} val_probe {val_score:.4f} "
                f"std_ratio(t/p) {cs_t['std_ratio']:.2f}/{cs_p['std_ratio']:.2f} "
                f"erank(t/p) {cs_t['erank']:.1f}/{cs_p['erank']:.1f}{flag}")
            if val_score < best - 1e-5:
                best, best_state, bad_rounds = val_score, copy.deepcopy(model.state_dict()), 0
            else:
                bad_rounds += 1
                if bad_rounds >= tc.patience:
                    log(f"[jepa] early stop at epoch {epoch}")
                    break
    model.load_state_dict(best_state)
    return model, history


def _l2n(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def train_supervised(kind: str, tr: WindowArrays, va: WindowArrays, mc: ModelConfig, tc: TrainConfig,
                     log: Callable[[str], None] = print):
    set_seed(tc.seed)
    rng = np.random.default_rng(tc.seed)
    model = (SupervisedGRU(mc) if kind == "gru" else SupervisedBackbone(mc)).to(tc.device)
    opt = torch.optim.AdamW(model.parameters(), lr=tc.lr, weight_decay=tc.weight_decay)
    Ttr, Tva = Tensors(tr, tc.device), Tensors(va, tc.device)
    best, best_state, bad_rounds, history = float("inf"), None, 0, []
    for epoch in range(1, tc.epochs + 1):
        model.train()
        losses = []
        for idx in _batches(Ttr.n, tc.batch_size, rng):
            b = Ttr.batch(idx)
            loss = F.mse_loss(model(b["xt"], b["mt"], b["xw"], b["mw"])["y"], b["y_z"])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), tc.grad_clip)
            opt.step()
            losses.append(loss.item())
        if epoch % tc.eval_every == 0 or epoch == tc.epochs:
            yv = embed(model, Tva)["y"]
            val = float(np.mean((yv - va.y_z) ** 2))
            history.append({"epoch": epoch, "train_mse_z": float(np.mean(losses)), "val_mse_z": val})
            log(f"[sup/{kind}/s{tc.seed}] ep {epoch:3d} train {np.mean(losses):.4f} val {val:.4f}")
            if val < best - 1e-5:
                best, best_state, bad_rounds = val, copy.deepcopy(model.state_dict()), 0
            else:
                bad_rounds += 1
                if bad_rounds >= tc.patience:
                    log(f"[sup/{kind}] early stop at epoch {epoch}")
                    break
    model.load_state_dict(best_state)
    return model, history
