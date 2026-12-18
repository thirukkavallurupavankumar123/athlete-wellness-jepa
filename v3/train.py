"""V3 objective and training (v3/DECISIONS.md 4-5; protocol v3/protocols/V3.md).

Loss per batch (w = athlete weights over the training set in use, mean 1):
    L = 1.0 * forecast MAE (standardized, athlete-balanced)
      + 0.1 * alignment (1 - cos(predictor output, stop-grad EMA target of day-u wellness), athlete-weighted)
      + 1.0 * var(predictor output) + 1.0 * var(online unconditioned wellness encoding of day u)      [V1 formulation]
AdamW 1e-3 / 1e-4, batch 64, clip 1.0, EMA 0.99 after every step, no dropout. Selection: inner fit -> inner-slice
rounded MAE every epoch, max 60, patience 10 (improvement > 1e-4), best epoch restored; then the same seed is retrained
from scratch on the whole training side for the best epoch count. Evaluation targets are never read here.
"""
import copy
import random

import numpy as np
import torch
from torch import nn

from v2.models import losses
from v2.models.readout import athlete_weights
from v2.stage_ri import frame as F

from . import model as M

LR, WD, BATCH, CLIP = 1e-3, 1e-4, 64, 1.0
MAX_EPOCHS, PATIENCE, MIN_DELTA = 60, 10, 1e-4
W_FORECAST, W_ALIGN, W_VAR = 1.0, 0.1, 1.0


def set_determinism():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)


def loss_terms(model, b, y_std, w):
    """(total, components) for one batch. y_std: day-u answers, standardized [B,7] (all observed by eligibility)."""
    out = model(b)
    ones = torch.ones_like(y_std)
    f = losses.forecast_mae(out["forecast_std"], y_std, w)
    a = losses.alignment(out["prediction"], model.encode_target(y_std, ones), w)
    pv = losses.variance_penalty(out["prediction"])
    fv = losses.variance_penalty(model.wellness_encoder(y_std, ones))
    total = W_FORECAST * f + W_ALIGN * a + W_VAR * (pv + fv)
    return total, {"forecast_mae": f, "alignment": a, "prediction_variance": pv, "online_future_variance": fv}


def to_raw(p_std, scaler):
    return np.asarray(p_std, float) * np.asarray(scaler.wellness_scale, float) + np.asarray(scaler.wellness_mean, float)


def inner_rounded_mae(model, b_inner, ws_inner, scaler, grids):
    from confirmation import metric
    p = F.round_to_answers(to_raw(M.predict_std(model, b_inner), scaler), grids)
    return float(metric.score(ws_inner.y_raw, p, ws_inner.athlete_id.astype(str), np.asarray(scaler.wellness_scale, float)))


def train(seed, ws, scaler, epochs, monitor=None, log=print):
    """Train a fresh V3 model (seed) on WindowSet `ws`. monitor = (WindowSet inner slice, grids) enables per-epoch
    selection with patience and restores the best epoch. Returns (model, info)."""
    random.seed(seed); np.random.seed(seed)
    model = M.build_model(seed)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    params = model.online_parameters()
    if {id(p) for p in params} & {id(p) for p in model.target_encoder.parameters()}:
        raise ValueError("EMA target entered the optimizer")
    opt = torch.optim.AdamW(params, lr=LR, weight_decay=WD)
    b_all = M.to_batch(ws)
    Y = torch.as_tensor(np.asarray(ws.y_std, np.float32))
    W = torch.as_tensor(athlete_weights(ws.athlete_id.astype(str)), dtype=torch.float32)
    if monitor is not None:
        ws_in, grids = monitor
        b_in = M.to_batch(ws_in)
    best, best_score, best_epoch, stale, history = None, float("inf"), None, 0, []
    for epoch in range(1, epochs + 1):
        model.train()
        sums, total = {}, 0.
        for rows in torch.randperm(len(Y), generator=gen).split(BATCH):
            opt.zero_grad(set_to_none=True)
            loss, parts = loss_terms(model, M.index(b_all, rows), Y[rows], W[rows])
            if not torch.isfinite(loss):
                raise ValueError("nonfinite loss")
            loss.backward()
            if any(p.grad is not None for p in model.target_encoder.parameters()):
                raise ValueError("target branch received gradients")
            nn.utils.clip_grad_norm_(params, CLIP, error_if_nonfinite=True)
            opt.step()
            model.update_ema()
            total += float(loss.detach()) * len(rows)
            for k, v in parts.items():
                sums[k] = sums.get(k, 0.) + float(v.detach()) * len(rows)
        rec = {"epoch": epoch, "train_loss": total / len(Y), "components": {k: v / len(Y) for k, v in sums.items()}}
        if monitor is not None:
            score = inner_rounded_mae(model, b_in, ws_in, scaler, grids)
            rec["inner_rounded_mae"] = score
            if score < best_score - MIN_DELTA:
                best_score, best_epoch, best, stale = score, epoch, copy.deepcopy(model.state_dict()), 0
            else:
                stale += 1
            log(f"  s{seed} epoch {epoch} loss {rec['train_loss']:.5f} inner {score:.5f} best {best_score:.5f}@{best_epoch}")
        history.append(rec)
        if monitor is not None and stale >= PATIENCE:
            break
    if monitor is not None:
        model.load_state_dict(best)
    model.eval()
    return model, {"best_epoch": best_epoch, "inner_rounded_mae": best_score if monitor is not None else None,
                   "epochs_run": len(history), "history": history}


def fit_v3(fd, seed, max_epochs=MAX_EPOCHS, log=print, inspect=True):
    """FoldData -> (evaluation predictions in raw units, inner-slice predictions of the selection model in raw units,
    metadata). Evaluation targets are not read."""
    grids = F.answer_grids(fd.train.y_raw)
    ws_fit, ws_in = fd.train.subset(fd.inner_fit), fd.train.subset(fd.inner_slice)
    sel, info = train(seed, ws_fit, fd.scaler, max_epochs, monitor=(ws_in, grids), log=log)
    p_inner = to_raw(M.predict_std(sel, M.to_batch(ws_in)), fd.scaler)
    log(f"final model on all {len(fd.train)} training-side windows for {info['best_epoch']} epochs")
    fin, info_f = train(seed, fd.train, fd.scaler, info["best_epoch"], log=log)
    b_ev = M.to_batch(fd.eval)
    p = to_raw(M.predict_std(fin, b_ev), fd.scaler)
    meta = {"best_epoch": info["best_epoch"], "epochs_run": info["epochs_run"], "inner_rounded_mae": info["inner_rounded_mae"],
            "selection_history": info["history"], "final_history": info_f["history"]}
    if inspect:
        meta["inspect"] = M.inspect(fin, b_ev)
    return p, p_inner, meta
