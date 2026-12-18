"""Frozen latent ridge probes with explicit train-only fitting and key guards."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from synth_v0.calendar_baselines import ALPHAS, athlete_weights, fit_ridge
from synth_v0.soccermon import WELLNESS


def check_keys(windows, manifest, split):
    if split not in ("train", "validation"):
        raise ValueError("Final test keys cannot enter a JEPA probe")
    label = "train" if split == "train" else "val"
    if not len(windows.window_id) or not manifest.split.eq(label).all() or not np.array_equal(windows.window_id, manifest.window_id.to_numpy(str)) or manifest.window_id.duplicated().any():
        raise ValueError("Probe requires the matching train/validation forecast manifest")
    dates = windows.target_date.astype("datetime64[D]")
    bounds = ("2020-01-01", "2021-06-30") if split == "train" else ("2021-07-08", "2021-09-30")
    if not np.all((dates >= np.datetime64(bounds[0])) & (dates <= np.datetime64(bounds[1]))):
        raise ValueError("Forbidden final-test or mismatched split dates in probe")
    if not np.array_equal(windows.athlete_id, manifest.athlete_id.to_numpy(str)) or not np.array_equal(dates, pd.to_datetime(manifest.target_date).to_numpy(dtype="datetime64[D]")):
        raise ValueError("Probe athlete/date keys differ from manifest")


@dataclass
class FrozenProbe:
    feature_mean: np.ndarray
    feature_scale: np.ndarray
    coefficients: np.ndarray
    intercept: np.ndarray
    alphas: np.ndarray
    validation_scores: np.ndarray
    fit_window_sha256: str
    fit_rows: int

    def predict(self, x):
        x = np.asarray(x, dtype=float)
        if x.ndim != 2 or x.shape[1] != len(self.feature_mean) or not np.isfinite(x).all():
            raise ValueError("Probe needs finite frozen16D representations")
        return ((x-self.feature_mean)/self.feature_scale) @ self.coefficients + self.intercept

    def save(self, path):
        np.savez_compressed(path, **vars(self))

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as saved:
            fields = {name: saved[name].copy() for name in cls.__dataclass_fields__}
        fields["fit_rows"] = int(fields["fit_rows"])
        fields["fit_window_sha256"] = str(fields["fit_window_sha256"])
        return cls(**fields)


def fit_probe(train_z, train, train_manifest, val_z, val, val_manifest, scale,
              train_offset=None, val_offset=None, alphas=ALPHAS):
    check_keys(train, train_manifest, "train")
    check_keys(val, val_manifest, "validation")
    if set(train.window_id) & set(val.window_id):
        raise ValueError("Probe training and validation keys overlap")
    x, vx = np.asarray(train_z, float), np.asarray(val_z, float)
    dimension = x.shape[1] if x.ndim == 2 else 0
    if dimension not in (16, 64):
        raise ValueError("Unapproved probe dimension")
    if x.shape != (len(train.window_id), dimension) or vx.shape != (len(val.window_id), dimension) or not np.isfinite(x).all() or not np.isfinite(vx).all():
        raise ValueError("Probe representations must match manifest rows and be finite")
    if (train_offset is None) != (val_offset is None):
        raise ValueError("Demeaned probe needs both permitted train-mean offsets")
    y, vy = train.y_raw.copy(), val.y_raw.copy()
    if train_offset is not None:
        if train_offset.shape != y.shape or val_offset.shape != vy.shape or not np.isfinite(train_offset).all() or not np.isfinite(val_offset).all():
            raise ValueError("Invalid train-mean offsets")
        y -= train_offset; vy -= val_offset
    weights = athlete_weights(train.athlete_id)
    mean = np.average(x, axis=0, weights=weights)
    sd = np.sqrt(np.average((x-mean)**2, axis=0, weights=weights))
    feature_scale = np.where(sd >= 1e-6, sd, 1.)
    ridge = fit_ridge((x-mean)/feature_scale, y, train.athlete_id,
                      (vx-mean)/feature_scale, vy, val.athlete_id, scale, alphas)
    fingerprint = hashlib.sha256("\n".join(train.window_id).encode()).hexdigest()
    return FrozenProbe(mean, feature_scale, ridge.coefficients, ridge.intercept,
                       ridge.alphas, ridge.validation_scores, fingerprint, len(x))



# Fixed Stage-1 MLP fitting algorithm, generalized only at its input layer.
import copy
import random
from dataclasses import dataclass, asdict

import numpy as np
import torch
from torch import nn

from synth_v1.stage1_metrics import score_matched_forecasts


@dataclass(frozen=True)
class Stage2ProbeConfig:
    input_dim: int = 16
    hidden_dim: int = 32
    output_dim: int = 7
    learning_rate: float = .001
    weight_decay: float = .0001
    batch_size: int = 128
    max_epochs: int = 100
    patience: int = 15
    gradient_clip: float = 1.


class CapacityMLP(nn.Module):
    """The latents are frozen; the MLP remains trainable until selection."""
    def __init__(self, dimension=16):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(dimension, 32), nn.GELU(), nn.Linear(32, 7))

    def forward(self, x):
        return self.net(x)


def athlete_weights(ids):
    _, inverse, counts = np.unique(np.asarray(ids, str), return_inverse=True, return_counts=True)
    return len(ids)/(len(counts)*counts[inverse].astype(float))


def weighted_mse(prediction, truth, weights):
    # Global mean-one weights; do not renormalize inside minibatches.
    return (weights*((prediction-truth)**2).mean(1)).mean()


def predict_probe(model, standardized_latents, target_mean, target_scale, batch_size=128):
    model.eval()
    x = torch.as_tensor(np.asarray(standardized_latents, np.float32))
    with torch.no_grad():
        out = torch.cat([model(x[i:i+batch_size]) for i in range(0, len(x), batch_size)])
    return out.numpy().astype(float)*target_scale+target_mean


def train_probe(train_x, train_y, train_ids, validation_x, validation_y, validation_ids,
                target_mean, target_scale, config, probe_seed):
    if config.input_dim not in (16,64) or (config.hidden_dim, config.output_dim) != (32,7):
        raise ValueError("Stage 2 only supports D -> 32 -> 7 for D in 16,64")
    if min(config.batch_size, config.max_epochs, config.patience) < 1:
        raise ValueError("Training counts must be positive")
    for x, y, ids in [(train_x, train_y, train_ids), (validation_x, validation_y, validation_ids)]:
        if x.shape != (len(ids), config.input_dim) or y.shape != (len(ids), 7) or not len(ids) or not np.isfinite(x).all() or not np.isfinite(y).all():
            raise ValueError("Invalid probe data")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    random.seed(probe_seed)
    np.random.seed(probe_seed)
    torch.manual_seed(probe_seed)
    shuffle = torch.Generator(device="cpu").manual_seed(probe_seed)
    model = CapacityMLP(config.input_dim)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate,
                                 weight_decay=config.weight_decay, betas=(.9, .999),
                                 eps=1e-8, amsgrad=False, foreach=False)
    x = torch.as_tensor(np.asarray(train_x, np.float32))
    y = torch.as_tensor(np.asarray((train_y-target_mean)/target_scale, np.float32))
    weights = torch.as_tensor(athlete_weights(train_ids), dtype=torch.float32)
    history, best, best_score, stale = [], None, float("inf"), 0
    for epoch in range(1, config.max_epochs+1):
        model.train()
        order = torch.randperm(len(x), generator=shuffle)
        loss_sum = 0.
        for indices in order.split(config.batch_size):
            optimizer.zero_grad(set_to_none=True)
            loss = weighted_mse(model(x[indices]), y[indices], weights[indices])
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite training loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.gradient_clip, error_if_nonfinite=True)
            optimizer.step()
            loss_sum += float(loss.detach())*len(indices)
        pred = predict_probe(model, validation_x, target_mean, target_scale, config.batch_size)
        score = score_matched_forecasts(validation_y, pred, validation_ids, target_scale)
        history.append({"epoch": epoch, "weighted_training_mse": loss_sum/len(x),
                        "validation_equal_athlete_standardized_mae": score})
        if score < best_score:
            best_score, stale = score, 0
            best = {"model_state": copy.deepcopy(model.state_dict()),
                    "optimizer_state": copy.deepcopy(optimizer.state_dict()),
                    "torch_rng_state": torch.get_rng_state().clone(),
                    "shuffle_rng_state": shuffle.get_state().clone(),
                    "python_rng_state": random.getstate(),
                    "numpy_rng_state": {"algorithm": np.random.get_state()[0],
                                        "keys": np.random.get_state()[1].tolist(),
                                        "position": np.random.get_state()[2],
                                        "has_gauss": np.random.get_state()[3],
                                        "cached_gaussian": np.random.get_state()[4]},
                    "epoch": epoch, "validation_score": score,
                    "probe_seed": probe_seed, "config": asdict(config)}
        else:
            stale += 1
        if stale >= config.patience:
            break
    model.load_state_dict(best["model_state"])
    model.requires_grad_(False)
    model.eval()
    return model, best, history
