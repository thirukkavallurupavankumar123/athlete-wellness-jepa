"""Diagnostics library: frozen data/inference reuse, stage extraction, inner-slice probes, statistics.

Read-only reuse by import: confirmation.inference (runtime lock, guard, date-filtered calendar, frozen config,
normalizer path, Stage-2 run directory), synth_v0 builders/gather, frozen encoders (reload_checkpoint), frozen
readouts (FrozenProbe, CapacityMLP, predict_probe), synth_v0.calendar_baselines.fit_ridge/athlete_weights,
confirmation.metric / confirmation.bootstrap. Nothing frozen is copied or modified.
Data rule: fit on training-period targets (<= 2021-06-30) only; evaluate on validation (2021-07-08..09-30) only;
rows dated after 2021-09-30 are discarded as text before parsing (confirmation.inference.dev_calendar).
"""
import copy
import json
import random
import sys

import numpy as np

sys.dont_write_bytecode = True

from confirmation import bootstrap as bs  # noqa: E402
from confirmation import inference, metric  # noqa: E402
from confirmation._frozen import WELLNESS, frozen_target_sd  # noqa: E402

# cloud-dev: data lives in the date-filtered data_dev/ copy (devdata redirects the frozen data paths; guard included).
import devdata  # noqa: E402
devdata.activate()
PACK_DIR = devdata.PACKS

TRAIN_END = np.datetime64("2021-06-30")
VAL_START, VAL_END = np.datetime64("2021-07-08"), np.datetime64("2021-09-30")
INNER_VAL_START = np.datetime64("2021-05-20")        # last 6 weeks (42 days) of the training period
INNER_TRAIN_END = np.datetime64("2021-05-12")        # 1-week purge before the inner slice
BOOT_DRAWS, BOOT_SEED = 2000, 1729
MAX_EPOCHS = 100
DIAG_ALPHAS = (0.01, 0.1, 1., 10., 100., 1000., 1e4, 1e5)   # frozen ALPHAS + two larger values (edge hits in quick run)


# ------------------------------------------------------------------ data
def load_data():
    import pandas as pd
    from synth_v0.calendar_features import CalendarWindows, DayStandardizer, gather_windows
    from synth_v0.calendar_pipeline import build_window_manifest
    day, read_info = inference.dev_calendar()
    assert day.date.max() <= pd.Timestamp("2021-09-30"), "test-period rows loaded"
    cfg = inference.frozen_cfg()
    manifest = build_window_manifest(day, cfg)
    tr = manifest[manifest.cohort_inclusive & manifest.split.eq("train")].reset_index(drop=True)
    va = manifest[manifest.cohort_inclusive & manifest.split.eq("val")].reset_index(drop=True)
    scaler = DayStandardizer.from_dict(json.loads(inference.NORMALIZER.read_text()))
    train, val = gather_windows(day, tr, scaler, cfg), gather_windows(day, va, scaler, cfg)
    td, vd = train.target_date.astype("datetime64[D]"), val.target_date.astype("datetime64[D]")
    assert td.max() <= TRAIN_END and vd.min() >= VAL_START and vd.max() <= VAL_END, "split dates violated"
    checks = {**read_info, "train_windows": len(td), "val_windows": len(vd),
              "train_athletes": int(len(np.unique(train.athlete_id))), "val_athletes": int(len(np.unique(val.athlete_id))),
              "train_dates": [str(td.min()), str(td.max())], "val_dates": [str(vd.min()), str(vd.max())]}
    for name, w, pack, man in (("train", train, "train_tensors.npz", "train_window_manifest.csv"),
                               ("val", val, "validation_tensors.npz", "validation_window_manifest.csv")):
        ids = pd.read_csv(PACK_DIR / man, usecols=["window_id"]).window_id.to_numpy(str)
        with np.load(PACK_DIR / pack, allow_pickle=False) as z:
            same = all(np.array_equal(getattr(w, k), z[k], equal_nan=np.issubdtype(z[k].dtype, np.floating))
                       for k in CalendarWindows.__dataclass_fields__)
        checks[f"{name}_equals_frozen_pack"] = bool(same and np.array_equal(w.window_id, ids))
        if not checks[f"{name}_equals_frozen_pack"]:
            raise RuntimeError(f"{name} windows differ from the frozen development pack")
    gap = day.days_since_wellness.to_numpy()[va.history_07_day_index.to_numpy()] + 1   # days since last report, as of D
    meta = {"n_wellness_days": va.n_wellness_days.to_numpy(int), "n_training_days": va.n_training_days.to_numpy(int),
            "gap_wellness_days": np.asarray(gap, float), "weekday": pd.to_datetime(va.target_date).dt.dayofweek.to_numpy(int)}
    return train, val, scaler, meta, checks


def inputs(windows):
    from synth_v0.supervised_attention import prepare_inputs
    return prepare_inputs(windows, "both")


# ------------------------------------------------------------------ frozen models and stage extraction
def load_encoder(width, seed):
    from synth_v0 import jepa_training as v0_train
    from synth_v1.stage2 import training as s2_train
    path = inference.RUN / f"d{width}" / "both" / f"encoder_seed_{seed}" / "best_checkpoint.pt"
    model, _ = (v0_train if width == 16 else s2_train).reload_checkpoint(path, "both")
    model.eval()
    return model


def extract_stages(model, x, future, batch=128):
    """All ladder stages from one frozen forward pass (eval, no_grad, forward hooks only)."""
    import torch
    model.eval()
    reg, metap, fus = [], [], []
    hooks = [model.backbone.registry.register_forward_hook(lambda m, i, o: reg.append(o[0].detach().clone())),
             model.backbone.fusion.metadata_projection.register_forward_hook(lambda m, i, o: metap.append(o.detach().clone())),
             model.backbone.fusion.register_forward_hook(lambda m, i, o: fus.append(o.detach().clone()))]
    out = {k: [] for k in ("L1", "L2", "L2b", "L3", "L4", "L5", "G3", "G1")}
    try:
        with torch.no_grad():
            X, F = torch.as_tensor(x, dtype=torch.float32), torch.as_tensor(future, dtype=torch.float32)
            for s in range(0, len(X), batch):
                xb = X[s:s + batch]
                r = model(xb)
                tokens, mp, states = reg[-1], metap[-1], fus[-1]
                b, d = xb.shape[0], states.shape[-1]
                out["L1"].append(torch.cat([tokens.reshape(b, 7, 2 * d), mp.reshape(b, 7, d)], -1).reshape(b, -1))
                out["L2"].append(states.reshape(b, -1))
                out["L2b"].append(states[:, -1])
                _, h7 = model.backbone.gru(states)
                if not torch.equal(h7[-1], r["context"]):
                    raise RuntimeError("GRU replay differs from the frozen context")
                out["L3"].append(r["context"])
                out["L4"].append(r["prediction"])
                out["L5"].append(model.encode_target(F[s:s + batch]))
                out["G3"].append(model.backbone.gru(states[:, -3:])[1][-1])
                out["G1"].append(model.backbone.gru(states[:, -1:])[1][-1])
                reg.clear(); metap.clear(); fus.clear()
    finally:
        for h in hooks:
            h.remove()
    return {k: torch.cat(v).numpy().astype(float) for k, v in out.items()}


def frozen_readouts(width, seed, z, scaler):
    """Frozen Stage-2 Ridge + 3 MLP readouts on L4 representations (the actual pipeline under diagnosis)."""
    import torch
    from synth_v1.stage2.probes import CapacityMLP, FrozenProbe, predict_probe
    base = inference.RUN / f"d{width}" / "both" / f"encoder_seed_{seed}"
    ridge = FrozenProbe.load(base / "selected_prediction_probe.npz")
    preds = {"ridge": ridge.predict(z)}
    zx = (z - ridge.feature_mean) / ridge.feature_scale
    for p in (0, 1, 2):
        sel = torch.load(base / f"probe_seed_{p}" / "selected_mlp.pt", map_location="cpu", weights_only=True)
        mlp = CapacityMLP(width)
        mlp.load_state_dict(sel["model_state"], strict=True)
        mlp.requires_grad_(False)
        mlp.eval()
        preds[f"mlp_p{p}"] = predict_probe(mlp, zx, scaler.wellness_mean, scaler.wellness_scale)
    return preds


# ------------------------------------------------------------------ diagnostic probes (training-period fits only)
class Standardizer:
    def __init__(self, x, ids):
        from synth_v0.calendar_baselines import athlete_weights
        w = athlete_weights(np.asarray(ids, str))
        self.mean = np.average(x, axis=0, weights=w)
        sd = np.sqrt(np.average((x - self.mean) ** 2, axis=0, weights=w))
        self.scale = np.where(sd >= 1e-6, sd, 1.)

    def __call__(self, x):
        return (x - self.mean) / self.scale


def inner_masks(dates):
    d = np.asarray(dates).astype("datetime64[D]")
    assert d.max() <= TRAIN_END
    return d <= INNER_TRAIN_END, d >= INNER_VAL_START


def ridge_probe(Xtr, ytr, idtr, dtr, Xva, sd):
    """Per-variable alpha chosen on the inner slice (frozen fit_ridge), then refit on all training targets."""
    from synth_v0.calendar_baselines import fit_ridge
    it, iv = inner_masks(dtr)
    s1 = Standardizer(Xtr[it], idtr[it])
    sel = fit_ridge(s1(Xtr[it]), ytr[it], idtr[it], s1(Xtr[iv]), ytr[iv], idtr[iv], sd, alphas=DIAG_ALPHAS)
    s2 = Standardizer(Xtr, idtr)
    xs, coef, intercept = s2(Xtr), np.zeros((Xtr.shape[1], 7)), np.zeros(7)
    for a in np.unique(sel.alphas):
        r = fit_ridge(xs, ytr, idtr, s2(Xtr[iv]), ytr[iv], idtr[iv], sd, alphas=[a])
        cols = sel.alphas == a
        coef[:, cols], intercept[cols] = r.coefficients[:, cols], r.intercept[cols]
    return s2(Xva) @ coef + intercept, {"alphas": sel.alphas.tolist()}


def _mlp(d):
    from torch import nn
    return nn.Sequential(nn.Linear(d, 32), nn.GELU(), nn.Linear(32, 7))


def _train_mlp(x, y, w, seed, epochs, monitor=None):
    """Mirror of the frozen Stage-2 probe trainer (AdamW 1e-3, wd 1e-4, batch 128, clip 1, athlete-weighted MSE),
    generalized to any input width. monitor=(xm, ym_raw, idm, mean, sd): early stopping (patience 15, max epochs)."""
    import torch
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    model = _mlp(x.shape[1])
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4, betas=(.9, .999), eps=1e-8, foreach=False)
    X, Y, W = (torch.as_tensor(np.asarray(a, np.float32)) for a in (x, y, w))
    best, best_score, best_epoch, stale = None, float("inf"), 0, 0
    for epoch in range(1, epochs + 1):
        model.train()
        for idx in torch.randperm(len(X), generator=gen).split(128):
            opt.zero_grad(set_to_none=True)
            loss = (W[idx] * ((model(X[idx]) - Y[idx]) ** 2).mean(1)).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
        if monitor is not None:
            xm, ym, idm, mean, sd = monitor
            score = metric.score(ym, _predict(model, xm, mean, sd), idm, sd)
            if score < best_score:
                best_score, best_epoch, best, stale = score, epoch, copy.deepcopy(model.state_dict()), 0
            else:
                stale += 1
                if stale >= 15:
                    break
    if monitor is not None:
        model.load_state_dict(best)
    model.eval()
    return model, best_epoch


def _predict(model, x, mean, sd):
    import torch
    model.eval()
    with torch.no_grad():
        out = torch.cat([model(torch.as_tensor(np.asarray(x[i:i + 128], np.float32))) for i in range(0, len(x), 128)])
    return out.numpy().astype(float) * sd + mean


def mlp_probe(Xtr, ytr, idtr, dtr, Xva, tmean, tsd, seed=0):
    """Stopping epoch chosen on the inner slice; then retrained on all training targets for that many epochs."""
    from synth_v0.calendar_baselines import athlete_weights
    it, iv = inner_masks(dtr)
    s1 = Standardizer(Xtr[it], idtr[it])
    _, best_epoch = _train_mlp(s1(Xtr[it]), (ytr[it] - tmean) / tsd, athlete_weights(idtr[it]), seed, MAX_EPOCHS,
                               monitor=(s1(Xtr[iv]), ytr[iv], idtr[iv], tmean, tsd))
    s2 = Standardizer(Xtr, idtr)
    model, _ = _train_mlp(s2(Xtr), (ytr - tmean) / tsd, athlete_weights(idtr), seed, best_epoch)
    return _predict(model, s2(Xva), tmean, tsd), {"best_epoch": int(best_epoch)}


# ------------------------------------------------------------------ statistics
def scores(y, p, ids, sd):
    a, comp = metric.athlete_composites(y, p, ids, sd)
    return {"score": float(metric.score(y, p, ids, sd)), "athletes": a, "composite": comp,
            "per_variable": metric.per_variable(y, p, ids, sd)}


def multiplicities(n):
    return bs.athlete_multiplicities(n, BOOT_DRAWS, BOOT_SEED)


def ci(per_athlete, mult, present=None):
    """Paired athlete-bootstrap 95% CI of an equal-athlete mean (optionally over present athletes only)."""
    v = np.asarray(per_athlete, float)
    m = mult.astype(float)
    if present is not None:
        m = m * np.asarray(present, float)[None, :]
        v = np.where(present, v, 0.)
    draws = (m @ v) / np.where(m.sum(1) > 0, m.sum(1), np.nan)
    return bs.interval(draws)


def health(z):
    z = np.asarray(z, float)
    zc = z - z.mean(0)
    var = zc.var(0)
    eig = np.clip(np.linalg.eigvalsh(np.cov(zc, rowvar=False, bias=True)), 0, None)[::-1]
    tot = eig.sum()
    p = eig[eig > 0] / tot
    live = var >= 1e-4
    if live.sum() > 1:
        c = np.corrcoef(zc[:, live], rowvar=False)
        off = np.abs(c[~np.eye(len(c), dtype=bool)])
        mcorr = float(np.nanmean(off))
    else:
        mcorr = float("nan")
    return {"dims": int(z.shape[1]), "effective_rank": float(np.exp(-(p * np.log(p)).sum())),
            "effective_rank_fraction": float(np.exp(-(p * np.log(p)).sum()) / z.shape[1]),
            "top1_share": float(eig[:1].sum() / tot), "top3_share": float(eig[:3].sum() / tot),
            "top5_share": float(eig[:5].sum() / tot), "near_dead_dims": int((~live).sum()),
            "mean_abs_corr": mcorr}


def window_composite(y, p, sd):
    return metric.window_composites(y, p, sd)


def per_athlete_mean(values, ids, athletes, mask=None):
    """Per-athlete mean of window values (within mask); returns (values[A], present[A])."""
    ids = np.asarray(ids, str)
    mask = np.ones(len(ids), bool) if mask is None else mask
    out, present = np.zeros(len(athletes)), np.zeros(len(athletes), bool)
    for i, a in enumerate(athletes):
        sel = mask & (ids == a)
        if sel.any():
            out[i], present[i] = float(np.mean(values[sel])), True
    return out, present


# ------------------------------------------------------------------ SVG charts (no plotting library in the locked env)
def svg_lines(path, title, xlabels, series, refs, ylabel="Validation MAE (standardized)"):
    W, H, L, R, T, B = 760, 420, 70, 190, 40, 60
    vals = [v for _, ys, _ in series for v in ys if v is not None] + [v for _, v, _ in refs]
    lo, hi = min(vals), max(vals)
    pad = (hi - lo) * 0.08 or 0.01
    lo, hi = lo - pad, hi + pad
    X = lambda i: L + (W - L - R) * i / max(1, len(xlabels) - 1)
    Y = lambda v: T + (H - T - B) * (hi - v) / (hi - lo)
    s = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" font-family="sans-serif" font-size="12">',
         f'<rect width="{W}" height="{H}" fill="white"/>', f'<text x="{W/2}" y="22" text-anchor="middle" font-size="14">{title}</text>']
    for k in range(6):
        v = lo + (hi - lo) * k / 5
        s.append(f'<line x1="{L}" x2="{W-R}" y1="{Y(v):.1f}" y2="{Y(v):.1f}" stroke="#e5e5e5"/>'
                 f'<text x="{L-6}" y="{Y(v)+4:.1f}" text-anchor="end">{v:.3f}</text>')
    for i, lab in enumerate(xlabels):
        s.append(f'<text x="{X(i):.1f}" y="{H-B+18}" text-anchor="middle">{lab}</text>')
    s.append(f'<text x="16" y="{(H-B+T)/2}" transform="rotate(-90 16 {(H-B+T)/2})" text-anchor="middle">{ylabel}</text>')
    for name, v, color in refs:
        s.append(f'<line x1="{L}" x2="{W-R}" y1="{Y(v):.1f}" y2="{Y(v):.1f}" stroke="{color}" stroke-dasharray="6 4"/>'
                 f'<text x="{W-R+6}" y="{Y(v)+4:.1f}" fill="{color}">{name} {v:.4f}</text>')
    for j, (name, ys, color) in enumerate(series):
        pts = [(X(i), Y(v)) for i, v in enumerate(ys) if v is not None]
        s.append(f'<polyline fill="none" stroke="{color}" stroke-width="2" points="{" ".join(f"{a:.1f},{b:.1f}" for a, b in pts)}"/>')
        s += [f'<circle cx="{a:.1f}" cy="{b:.1f}" r="3.5" fill="{color}"/>' for a, b in pts]
        s.append(f'<text x="{W-R+6}" y="{T+16+16*j}" fill="{color}">{name}</text>')
    s.append("</svg>")
    path.write_text("\n".join(s), encoding="utf-8")


def svg_bars(path, title, groups, series, ylabel):
    """groups: labels; series: [(name, values, color)]; values may be negative."""
    W, H, L, R, T, B = 760, 400, 70, 170, 40, 70
    vals = [v for _, ys, _ in series for v in ys] + [0.]
    lo, hi = min(vals), max(vals)
    pad = (hi - lo) * 0.1 or 0.01
    lo, hi = lo - pad, hi + pad
    Y = lambda v: T + (H - T - B) * (hi - v) / (hi - lo)
    gw = (W - L - R) / len(groups)
    bw = gw * 0.8 / len(series)
    s = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" font-family="sans-serif" font-size="12">',
         f'<rect width="{W}" height="{H}" fill="white"/>', f'<text x="{W/2}" y="22" text-anchor="middle" font-size="14">{title}</text>',
         f'<line x1="{L}" x2="{W-R}" y1="{Y(0):.1f}" y2="{Y(0):.1f}" stroke="#444"/>']
    for k in range(6):
        v = lo + (hi - lo) * k / 5
        s.append(f'<text x="{L-6}" y="{Y(v)+4:.1f}" text-anchor="end">{v:.3f}</text>')
    for g, lab in enumerate(groups):
        s.append(f'<text x="{L+gw*g+gw/2:.1f}" y="{H-B+18}" text-anchor="middle">{lab}</text>')
        for j, (_, ys, color) in enumerate(series):
            x0, v = L + gw * g + gw * 0.1 + bw * j, ys[g]
            s.append(f'<rect x="{x0:.1f}" y="{min(Y(v), Y(0)):.1f}" width="{bw:.1f}" height="{abs(Y(v)-Y(0)):.1f}" fill="{color}"/>')
    for j, (name, _, color) in enumerate(series):
        s.append(f'<rect x="{W-R+8}" y="{T+8+18*j}" width="10" height="10" fill="{color}"/><text x="{W-R+24}" y="{T+17+18*j}">{name}</text>')
    s.append(f'<text x="16" y="{(H-B+T)/2}" transform="rotate(-90 16 {(H-B+T)/2})" text-anchor="middle">{ylabel}</text>')
    s.append("</svg>")
    path.write_text("\n".join(s), encoding="utf-8")
