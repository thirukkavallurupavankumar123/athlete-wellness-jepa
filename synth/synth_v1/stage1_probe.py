"""A fixed supervised nonlinear probe on immutable predicted-future latents."""
from __future__ import annotations

import copy
import random
from dataclasses import dataclass, asdict

import numpy as np
import torch
from torch import nn

from .stage1_metrics import score_matched_forecasts


@dataclass(frozen=True)
class Stage1ProbeConfig:
    input_dim: int = 16
    hidden_dim: int = 32
    output_dim: int = 7
    learning_rate: float = .001
    weight_decay: float = .0001
    batch_size: int = 128
    max_epochs: int = 100
    patience: int = 15
    gradient_clip: float = 1.


class FrozenLatentMLP(nn.Module):
    """The latents are frozen; the MLP remains trainable until selection."""
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(16, 32), nn.GELU(), nn.Linear(32, 7))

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
    if (config.input_dim, config.hidden_dim, config.output_dim) != (16, 32, 7):
        raise ValueError("Stage 1 only supports the approved 16 -> 32 -> 7 probe")
    if min(config.batch_size, config.max_epochs, config.patience) < 1:
        raise ValueError("Training counts must be positive")
    for x, y, ids in [(train_x, train_y, train_ids), (validation_x, validation_y, validation_ids)]:
        if x.shape != (len(ids), 16) or y.shape != (len(ids), 7) or not len(ids) or not np.isfinite(x).all() or not np.isfinite(y).all():
            raise ValueError("Invalid probe data")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    random.seed(probe_seed)
    np.random.seed(probe_seed)
    torch.manual_seed(probe_seed)
    shuffle = torch.Generator(device="cpu").manual_seed(probe_seed)
    model = FrozenLatentMLP()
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
