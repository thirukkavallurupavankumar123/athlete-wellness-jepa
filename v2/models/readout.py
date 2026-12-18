"""Readouts and selection numerics (V2 re-implementation of the V1 final recipe's readout path).

- athlete_weights: inverse athlete frequency, mean one.
- Standardizer: athlete-weighted mean/SD (SD < 1e-6 -> 1).
- ridge_fit: unpenalized intercept, athlete-weighted ridge via eigendecomposition; per-variable alpha by
  equal-athlete MAE / SD on a validation set (smallest alpha on ties).
- train_mlp: D -> 32 -> 7 MLP, AdamW 1e-3/1e-4, batch 128, clip 1, athlete-weighted MSE on standardized targets;
  optional early stopping on the equal-athlete MAE (patience 15).
- mlp_blend_readout: stopping epoch chosen on the inner slice, per-target blend weight toward the 7-day mean
  w in {0, 0.1, ..., 1} chosen on the inner slice, then the MLP refit on all training targets for that epoch count.
Tests check every function against the frozen V1 implementation (v2/tests/test_models_v1_fidelity.py).
"""
import copy
import random

import numpy as np
import torch
from torch import nn

from confirmation import metric

RIDGE_ALPHAS = (0.01, 0.1, 1., 10., 100., 1000.)
BLEND_GRID = np.round(np.arange(0, 1.01, 0.1), 2)
MLP_HIDDEN, MLP_PATIENCE, MLP_MAX_EPOCHS, BATCH = 32, 15, 100, 128


def athlete_weights(ids):
    _, inv, counts = np.unique(np.asarray(ids, str), return_inverse=True, return_counts=True)
    if not len(counts):
        raise ValueError("no athletes")
    return len(inv) / (len(counts) * counts[inv])


def equal_athlete_mae(y, pred, ids):
    """Per-variable MAE, mean within athlete, athletes weighted equally (raw units) -> [7]."""
    ids = np.asarray(ids)
    return np.mean([np.abs(pred[ids == a] - y[ids == a]).mean(0) for a in np.unique(ids)], axis=0)


class Standardizer:
    def __init__(self, x, ids):
        w = athlete_weights(ids)
        self.mean = np.average(x, axis=0, weights=w)
        sd = np.sqrt(np.average((x - self.mean) ** 2, axis=0, weights=w))
        self.scale = np.where(sd >= 1e-6, sd, 1.)

    def __call__(self, x):
        return (x - self.mean) / self.scale


def ridge_fit(x, y, ids, vx, vy, vids, y_scale, alphas=RIDGE_ALPHAS):
    """Returns (coef [D,7], intercept [7], chosen alphas [7], validation scores [n_alpha, 7])."""
    x, y, vx = (np.asarray(a, float) for a in (x, y, vx))
    alphas = np.asarray(alphas, float)
    w = athlete_weights(ids)
    xm, ym = np.average(x, 0, weights=w), np.average(y, 0, weights=w)
    xc, yc = x - xm, y - ym
    gram = xc.T @ (w[:, None] * xc)
    rhs = xc.T @ (w[:, None] * yc)
    ev, vec = np.linalg.eigh(gram)
    ev = np.maximum(ev, 0.)
    proj = vec.T @ rhs
    coefs, scores = [], []
    for a in alphas:
        beta = vec @ (proj / (ev[:, None] + a))
        scores.append(equal_athlete_mae(vy, (vx - xm) @ beta + ym, vids) / y_scale)
        coefs.append(beta)
    scores = np.asarray(scores)
    best = np.argmin(scores, axis=0)
    coef = np.stack(coefs)[best, :, np.arange(7)].T
    return coef, ym - xm @ coef, alphas[best], scores


def ridge_probe_score(z_fit, y_fit, ids_fit, z_val, y_val, ids_val, sd):
    """Encoder epoch monitor: Ridge on standardized latents, per-variable alpha on the inner slice; mean of best scores."""
    st = Standardizer(z_fit, ids_fit)
    *_, scores = ridge_fit(st(z_fit), y_fit, ids_fit, st(z_val), y_val, ids_val, sd)
    return float(scores.min(0).mean())


def _mlp(d):
    return nn.Sequential(nn.Linear(d, MLP_HIDDEN), nn.GELU(), nn.Linear(MLP_HIDDEN, 7))


def predict_mlp(model, x, mean, sd):
    model.eval()
    with torch.no_grad():
        out = torch.cat([model(torch.as_tensor(np.asarray(x[i:i + BATCH], np.float32))) for i in range(0, len(x), BATCH)])
    return out.numpy().astype(float) * sd + mean


def train_mlp(x, y, w, seed, epochs, monitor=None):
    """monitor = (x_val, y_val_raw, ids_val, target_mean, target_sd): early stopping, best state restored."""
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    model = _mlp(x.shape[1])
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4, betas=(.9, .999), eps=1e-8, foreach=False)
    X, Y, W = (torch.as_tensor(np.asarray(a, np.float32)) for a in (x, y, w))
    best, best_score, best_epoch, stale = None, float("inf"), 0, 0
    for epoch in range(1, epochs + 1):
        model.train()
        for idx in torch.randperm(len(X), generator=gen).split(BATCH):
            opt.zero_grad(set_to_none=True)
            loss = (W[idx] * ((model(X[idx]) - Y[idx]) ** 2).mean(1)).mean()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
        if monitor is not None:
            xm, ym, idm, mean, sd = monitor
            score = metric.score(ym, predict_mlp(model, xm, mean, sd), idm, sd)
            if score < best_score:
                best_score, best_epoch, best, stale = score, epoch, copy.deepcopy(model.state_dict()), 0
            else:
                stale += 1
                if stale >= MLP_PATIENCE:
                    break
    if monitor is not None:
        model.load_state_dict(best)
    model.eval()
    return model, best_epoch


def _mlp_fitter(x, y, ids, sd, seed, epochs, monitor_xy=None):
    st = Standardizer(x, ids)
    w = athlete_weights(ids)
    tm = np.average(y, 0, weights=w)
    mon = None
    if monitor_xy is not None:
        xv, yv, idv = monitor_xy
        mon = (st(xv), yv, idv, tm, sd)
    model, ep = train_mlp(st(x), (y - tm) / sd, w, seed, epochs, monitor=mon)
    return ep, (lambda z: predict_mlp(model, st(z), tm, sd))


def blend_weights(p, base, y, ids):
    """Per target, w in BLEND_GRID minimizing the equal-athlete MAE of (1-w) p + w base (first minimum on ties)."""
    ids = np.asarray(ids)
    w = np.zeros(7)
    for v in range(7):
        errs = [np.mean([np.abs(((1 - g) * p[:, v] + g * base[:, v] - y[:, v])[ids == a]).mean() for a in np.unique(ids)])
                for g in BLEND_GRID]
        w[v] = BLEND_GRID[int(np.argmin(errs))]
    return w


def mlp_blend_readout(sel, fin, sd, seed=0, max_epochs=MLP_MAX_EPOCHS, blend=True, in_sample=False, return_inner=False):
    """sel: Z_fit, y_fit, ids_fit, Z_eval, y_eval, ids_eval, b_eval (inner-fit -> inner slice, selection encoder).
    fin: Z_fit, y_fit, ids_fit, Z_eval, b_eval (whole training side -> evaluation, final encoder).
    Returns (inner score, {stop_epoch, blend_weights}, evaluation predictions in raw units).
    in_sample=True (needs b_fit in sel and fin) also returns, in the dict, "inner_fit_score" and "train_score": the fitted
    selection / final readouts + blend applied to their own fitting windows (no refitting; other outputs unchanged)."""
    ep, fn = _mlp_fitter(sel["Z_fit"], sel["y_fit"], sel["ids_fit"], sd, seed, max_epochs,
                         (sel["Z_eval"], sel["y_eval"], sel["ids_eval"]))
    p_in = fn(sel["Z_eval"])
    w = blend_weights(p_in, sel["b_eval"], sel["y_eval"], sel["ids_eval"]) if blend else np.zeros(7)
    p_in = (1 - w) * p_in + w * sel["b_eval"]
    inner = float(metric.score(sel["y_eval"], p_in, sel["ids_eval"], sd))
    _, fnf = _mlp_fitter(fin["Z_fit"], fin["y_fit"], fin["ids_fit"], sd, seed, ep)
    p = fnf(fin["Z_eval"])
    p = (1 - w) * p + w * fin["b_eval"]
    hp = {"stop_epoch": int(ep), "blend_weights": w.tolist() if blend else None}
    if in_sample:
        q = fn(sel["Z_fit"])
        hp["inner_fit_score"] = float(metric.score(sel["y_fit"], (1 - w) * q + w * sel["b_fit"], sel["ids_fit"], sd))
        q = fnf(fin["Z_fit"])
        hp["train_score"] = float(metric.score(fin["y_fit"], (1 - w) * q + w * fin["b_fit"], fin["ids_fit"], sd))
    if return_inner:           # stage RI: the blended inner-slice predictions behind `inner` (other outputs unchanged)
        return inner, hp, p, p_in
    return inner, hp, p


# ---------------------------------------------------------------- stage D: gated residual readout (protocol D, E1-E4)
GATE_LR = 3e-2   # amendment E4: fixed by decision, not tuned


class GatedReadout(nn.Module):
    """y_s = b_s + sigmoid(s) * (direct(z) - b_s) in standardized target space. direct is D0's MLP (created first, so under
    the same seed its starting weights equal D0's); s = 0 at the start (alpha = 0.5, amendment E1)."""

    def __init__(self, d):
        super().__init__()
        self.direct = _mlp(d)
        self.s = nn.Parameter(torch.zeros(7))

    def alpha(self):
        return torch.sigmoid(self.s)

    def forward(self, z, b):
        return b + self.alpha() * (self.direct(z) - b)


def gated_optimizer(model):
    """E2: s excluded from weight decay; E4: s has its own lr GATE_LR; the direct head as D0's AdamW."""
    return torch.optim.AdamW([{"params": list(model.direct.parameters()), "weight_decay": 1e-4},
                              {"params": [model.s], "weight_decay": 0.0, "lr": GATE_LR}],
                             lr=1e-3, betas=(.9, .999), eps=1e-8, foreach=False)


def gated_loss(pred, y, w, loss):
    """Athlete-weighted per-window mean over targets: squared error (D1) or absolute error (D2), standardized units."""
    err = (pred - y) ** 2 if loss == "mse" else (pred - y).abs()
    return (w * err.mean(1)).mean()


def predict_gated(model, x, b_s, mean, sd):
    model.eval()
    with torch.no_grad():
        out = torch.cat([model(torch.as_tensor(np.asarray(x[i:i + BATCH], np.float32)),
                               torch.as_tensor(np.asarray(b_s[i:i + BATCH], np.float32))) for i in range(0, len(x), BATCH)])
    return out.numpy().astype(float) * sd + mean


def train_gated(x, b_s, y, w, seed, epochs, loss="mse", monitor=None):
    """As train_mlp, for GatedReadout. monitor = (x_val, b_s_val, y_val_raw, ids_val, target_mean, target_sd): early stopping
    on the equal-athlete MAE (patience 15), best state restored. Returns (model, best_epoch, {inner_curve, alpha_curve})."""
    if loss not in ("mse", "mae"):
        raise ValueError(loss)
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    model = GatedReadout(x.shape[1])
    opt = gated_optimizer(model)
    X, B, Y, W = (torch.as_tensor(np.asarray(a, np.float32)) for a in (x, b_s, y, w))
    best, best_score, best_epoch, stale = None, float("inf"), 0, 0
    curve, alphas = [], []
    for epoch in range(1, epochs + 1):
        model.train()
        for idx in torch.randperm(len(X), generator=gen).split(BATCH):
            opt.zero_grad(set_to_none=True)
            lv = gated_loss(model(X[idx], B[idx]), Y[idx], W[idx], loss)
            if not torch.isfinite(lv):
                raise RuntimeError("non-finite loss")
            lv.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
        alphas.append(model.alpha().detach().numpy().astype(float).tolist())
        if monitor is not None:
            xm, bm, ym, idm, mean, sd = monitor
            score = metric.score(ym, predict_gated(model, xm, bm, mean, sd), idm, sd)
            curve.append(float(score))
            if score < best_score:
                best_score, best_epoch, best, stale = score, epoch, copy.deepcopy(model.state_dict()), 0
            else:
                stale += 1
                if stale >= MLP_PATIENCE:
                    break
    if monitor is not None:
        model.load_state_dict(best)
    model.eval()
    return model, best_epoch, {"inner_curve": curve, "alpha_curve": alphas}


def _gated_fitter(x, y, b, ids, sd, seed, epochs, loss, monitor_xby=None):
    st = Standardizer(x, ids)
    w = athlete_weights(ids)
    tm = np.average(y, 0, weights=w)
    to_s = lambda v: (np.asarray(v, float) - tm) / sd  # noqa: E731
    mon = None
    if monitor_xby is not None:
        xv, bv, yv, idv = monitor_xby
        mon = (st(xv), to_s(bv), yv, idv, tm, sd)
    model, ep, info = train_gated(st(x), to_s(b), to_s(y), w, seed, epochs, loss, monitor=mon)
    info["alpha"] = model.alpha().detach().numpy().astype(float).tolist()
    return ep, (lambda z, bb: predict_gated(model, st(z), to_s(bb), tm, sd)), info


def gated_readout(sel, fin, sd, seed=0, loss="mse", max_epochs=MLP_MAX_EPOCHS, return_inner=False):
    """Stage D arms D1 (loss="mse") and D2 (loss="mae"). sel / fin as mlp_blend_readout, plus b_fit in both.
    Stopping epoch on the inner slice; refit on all training-side windows for that many epochs; no post-hoc blend.
    Returns (inner score, {stop_epoch, alpha_selection, alpha_final, inner_curve, alpha_curve_selection,
    alpha_curve_final}, evaluation predictions in raw units)."""
    ep, fn, info_s = _gated_fitter(sel["Z_fit"], sel["y_fit"], sel["b_fit"], sel["ids_fit"], sd, seed, max_epochs, loss,
                                   (sel["Z_eval"], sel["b_eval"], sel["y_eval"], sel["ids_eval"]))
    p_in = fn(sel["Z_eval"], sel["b_eval"])
    inner = float(metric.score(sel["y_eval"], p_in, sel["ids_eval"], sd))
    _, fnf, info_f = _gated_fitter(fin["Z_fit"], fin["y_fit"], fin["b_fit"], fin["ids_fit"], sd, seed, ep, loss)
    p = fnf(fin["Z_eval"], fin["b_eval"])
    hp = {"stop_epoch": int(ep), "alpha_selection": info_s["alpha"], "alpha_final": info_f["alpha"],
          "inner_curve": info_s["inner_curve"], "alpha_curve_selection": info_s["alpha_curve"],
          "alpha_curve_final": info_f["alpha_curve"]}
    if return_inner:           # stage RI: the inner-slice predictions behind `inner` (other outputs unchanged)
        return inner, hp, p, p_in
    return inner, hp, p
