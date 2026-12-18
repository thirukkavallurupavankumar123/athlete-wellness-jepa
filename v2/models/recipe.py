"""The V1 final recipe on V2 data (stage-T engine; DECISIONS 5, 6, 11).

Encoder: V1FinalArm (aux head, lam 0.3), AdamW 1e-3/1e-4, batch 128, clip 1, EMA 0.99 after every step. Epoch count
chosen on the inner slice: every 5 epochs a Ridge probe on L4 (fit on inner fit, alpha and score on the inner slice),
patience 6 evaluations, max 100 epochs; then a fresh encoder (same seed) is trained on the whole training side for
that many epochs. Readout: MLP on L4 with per-target 7-day blend, chosen with the selection encoder on the inner
slice and refit on the final encoder's training-side representations.
"""
import copy
import random

import numpy as np
import torch
from torch import nn

from . import losses
from .readout import athlete_weights, mlp_blend_readout, ridge_probe_score
from .spec_front import SpecArm, spec_inputs
from .v1_front import V1FinalArm, to_inputs

LAM = 0.3
BATCH, EVAL_EVERY, PATIENCE, MAX_EPOCHS = 128, 5, 6, 100


def set_determinism():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)


def representations(arm, x, batch=BATCH):
    arm.eval()
    out = {"L4": [], "L3": []}
    with torch.no_grad():
        X = torch.as_tensor(x, dtype=torch.float32)
        for s in range(0, len(X), batch):
            r = arm(X[s:s + batch])
            out["L4"].append(r["prediction"]); out["L3"].append(r["context"])
    return {k: torch.cat(v).numpy().astype(float) for k, v in out.items()}


OBJECTIVES = ("v1", "hybrid", "supervised")


def loss_parts(arm, x, future, ystd, w, lam=LAM, objective="v1"):
    """(total, components) for stage-L objectives; the default V1 path returns (total, {})."""
    out = arm(x)
    if objective == "hybrid":                       # stage L1
        return losses.l1_hybrid_mse(arm.model, arm.head, out, future, ystd, w)
    if objective == "supervised":                   # stage L2
        return losses.l2_supervised(arm.head, out, ystd, w)
    total, _ = losses.jepa_v1(arm.model, out, future, w)
    if arm.head is not None:
        total = total + lam * losses.aux_mse(arm.head, out["context"], ystd, w)
    return total, {}


def loss_fn(arm, x, future, ystd, w, lam=LAM, objective="v1"):
    return loss_parts(arm, x, future, ystd, w, lam, objective)[0]


def train_encoder(seed, x, future, ystd, ids, epochs=MAX_EPOCHS, monitor=None, aggregation="final", lam=LAM, log=print,
                  freeze_aggregation=False, baseline=None, freeze_baseline=False, objective="v1", layer="L4", front="v1"):
    if objective not in OBJECTIVES or layer not in ("L4", "L3") or front not in ("v1", "spec"):
        raise ValueError((objective, layer, front))
    if front == "spec" and (aggregation != "final" or baseline is not None):
        raise ValueError("the spec front end (stage S) uses the final state and no baseline inputs")
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    if front == "spec":                             # stage S1
        arm = SpecArm()
    else:
        arm = V1FinalArm(aggregation, freeze_aggregation=freeze_aggregation, baseline=baseline, freeze_baseline=freeze_baseline)
    params = arm.parameters_to_train()
    if {id(p) for p in params} & {id(p) for p in arm.model.target_encoder.parameters()}:
        raise ValueError("EMA target entered the optimizer")
    opt = torch.optim.AdamW(params, lr=1e-3, weight_decay=1e-4)
    X, Fu, Y = (torch.as_tensor(np.asarray(a, np.float32)) for a in (x, future, ystd))
    W = torch.as_tensor(athlete_weights(np.asarray(ids, str)), dtype=torch.float32)
    best, best_score, best_epoch, stale, history = None, float("inf"), None, 0, []
    for epoch in range(1, epochs + 1):
        arm.train()
        total, comps = 0., {}
        for rows in torch.randperm(len(X), generator=gen).split(BATCH):
            opt.zero_grad(set_to_none=True)
            l, parts = loss_parts(arm, X[rows], Fu[rows], Y[rows], W[rows], lam, objective)
            for k, v in parts.items():
                comps[k] = comps.get(k, 0.) + float(v.detach()) * len(rows)
            if not torch.isfinite(l):
                raise ValueError("nonfinite loss")
            l.backward()
            if any(p.grad is not None for p in arm.model.target_encoder.parameters()):
                raise ValueError("target branch received gradients")
            nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            opt.step()
            if objective != "supervised":           # L2 has no EMA target
                arm.model.update_ema()
            total += float(l.detach()) * len(rows)
        rec = {"epoch": epoch, "train_loss": total / len(X)}
        if comps:                                   # stage-L objectives only (default history unchanged)
            rec["components"] = {k: v / len(X) for k, v in comps.items()}
        if monitor is not None and (epoch % EVAL_EVERY == 0 or epoch == epochs):
            zt = representations(arm, monitor["x_fit"])[layer]
            zv = representations(arm, monitor["x_val"])[layer]
            score = ridge_probe_score(zt, monitor["y_fit"], monitor["ids_fit"], zv, monitor["y_val"], monitor["ids_val"], monitor["sd"])
            rec["inner_probe"] = score
            if score < best_score:
                best_score, best_epoch, best, stale = score, epoch, copy.deepcopy(arm.state_dict()), 0
            else:
                stale += 1
            log(f"  s{seed} epoch {epoch} loss {rec['train_loss']:.5f} inner-probe {score:.5f} best {best_score:.5f}@{best_epoch}")
        history.append(rec)
        if monitor is not None and stale >= PATIENCE:
            break
    if monitor is not None:
        arm.load_state_dict(best)
    arm.eval()
    return arm, {"best_epoch": best_epoch, "inner_probe": best_score, "epochs_run": len(history), "history": history}


def fit_v1_final(fd, history, seed, aggregation="final", max_epochs=MAX_EPOCHS, log=print, in_sample=False,
                 freeze_aggregation=False, inspect=None, baseline=None, freeze_baseline=False, capture=None,
                 objective="v1", layer="L4", inner_hook=None, front="v1"):
    """FoldData -> (evaluation predictions in raw units, metadata). No evaluation target is read here.
    in_sample=True adds the in-sample inner-fit and training-side scores (train-inner gap); other outputs unchanged.
    inspect(arm_final, x_eval) -> dict is stored in meta["inspect"] (analysis summaries only; outputs unchanged).
    capture(sel, fin) receives the readout inputs (L4 latents, targets, IDs, 7-day mean) before the readout (stage D);
    outputs unchanged. objective ("v1" | "hybrid" | "supervised") and layer ("L4" | "L3", probe and readout input) are
    the stage-L options; inner_hook(p_inner) receives the inner-slice readout predictions. front="spec" is the stage-S
    arm S1 (V2 spec daily front end). Defaults: unchanged."""
    if front == "spec":
        xtr, xev = spec_inputs(fd.train, history), spec_inputs(fd.eval, history)
    else:
        xtr, xev = to_inputs(fd.train, history, baseline), to_inputs(fd.eval, history, baseline)
    it, iv = fd.inner_fit, fd.inner_slice
    ytr, ystd = fd.train.y_raw, fd.train.y_std
    fut = np.concatenate([ystd, np.ones_like(ystd)], 1)
    ids = fd.train.athlete_id.astype(str)
    sd = np.asarray(fd.scaler.wellness_scale, float)
    mon = {"x_fit": xtr[it], "x_val": xtr[iv], "y_fit": ytr[it], "y_val": ytr[iv], "ids_fit": ids[it], "ids_val": ids[iv], "sd": sd}
    arm_sel, info = train_encoder(seed, xtr[it], fut[it], ystd[it], ids[it], max_epochs, monitor=mon, aggregation=aggregation, log=log,
                                 freeze_aggregation=freeze_aggregation, baseline=baseline, freeze_baseline=freeze_baseline,
                                 objective=objective, layer=layer, front=front)
    log(f"final encoder on all {len(xtr)} training-side windows for {info['best_epoch']} epochs")
    arm_fin, _ = train_encoder(seed, xtr, fut, ystd, ids, epochs=info["best_epoch"], aggregation=aggregation, log=log,
                               freeze_aggregation=freeze_aggregation, baseline=baseline, freeze_baseline=freeze_baseline,
                               objective=objective, layer=layer, front=front)
    rs = representations(arm_sel, xtr)[layer]
    rf_tr, rf_ev = representations(arm_fin, xtr)[layer], representations(arm_fin, xev)[layer]
    sel = {"Z_fit": rs[it], "y_fit": ytr[it], "ids_fit": ids[it], "Z_eval": rs[iv], "y_eval": ytr[iv], "ids_eval": ids[iv],
           "b_eval": fd.train.baseline_raw[iv], "b_fit": fd.train.baseline_raw[it]}
    fin = {"Z_fit": rf_tr, "y_fit": ytr, "ids_fit": ids, "Z_eval": rf_ev, "b_eval": fd.eval.baseline_raw,
           "b_fit": fd.train.baseline_raw}
    if capture is not None:
        capture(sel, fin)
    if inner_hook is None:
        inner, hp, p = mlp_blend_readout(sel, fin, sd, in_sample=in_sample)
    else:
        inner, hp, p, p_in = mlp_blend_readout(sel, fin, sd, in_sample=in_sample, return_inner=True)
        inner_hook(p_in)
    meta = {"history": history, "aggregation": aggregation, "encoder_best_epoch": info["best_epoch"],
            "encoder_epochs_run": info["epochs_run"], "encoder_inner_probe": info["inner_probe"],
            "readout_stop_epoch": hp["stop_epoch"], "blend_weights": hp["blend_weights"], "inner_score": inner,
            "encoder_history": info["history"]}
    if objective != "v1" or layer != "L4":         # stage L only (default metadata unchanged)
        meta["objective"], meta["layer"] = objective, layer
    if front != "v1":                               # stage S only
        meta["front"] = front
    if in_sample:
        meta["inner_fit_score"], meta["train_score"] = hp["inner_fit_score"], hp["train_score"]
        meta["train_inner_gap"] = inner - hp["inner_fit_score"]
    if inspect is not None:
        meta["inspect"] = inspect(arm_fin, xev)
    return p, meta
