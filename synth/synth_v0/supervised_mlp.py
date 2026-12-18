"""Only the reviewed supervised tabular MLP; no legacy model imports."""
from __future__ import annotations

import random
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .calendar_baselines import athlete_weights, equal_athlete_mae


@dataclass(frozen=True)
class MLPTrainingConfig:
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    gradient_clip: float = 1.0
    batch_size: int = 128
    max_epochs: int = 100
    patience: int = 15

    def __post_init__(self):
        for name in ["learning_rate", "weight_decay", "gradient_clip"]:
            value = getattr(self, name)
            if not np.isfinite(value) or value < 0 or (name != "weight_decay" and value == 0):
                raise ValueError(f"Invalid {name}")
        for name in ["batch_size", "max_epochs", "patience"]:
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"Invalid {name}")


class SupervisedTabularMLP(nn.Module):
    """Input [B,182], predicting seven standardized next-day wellness items."""

    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(182, 16), nn.GELU(), nn.LayerNorm(16),
                                    nn.Dropout(0.1), nn.Linear(16, 7))

    def forward(self, x):
        if x.ndim != 2 or x.shape[1] != 182:
            raise ValueError("MLP input must be [B,182]; flatten [B,7,26] before forward")
        if not torch.isfinite(x).all():
            raise ValueError("MLP input contains nonfinite values")
        return self.layers(x)


def prepare_inputs(windows, variant):
    if variant not in ["both", "wellness_only"]:
        raise ValueError("Only both and strict wellness_only MLP variants are permitted")
    x = windows.flat_features(variant).astype(np.float32)
    if x.shape != (len(windows.window_id), 182) or not np.isfinite(x).all():
        raise ValueError("Expected finite H7 flattened input [N,182]")
    if variant == "wellness_only":
        daily = x.reshape(-1, 7, 26)
        # No source availability/presence array or identity is passed separately.
        if np.any(daily[:, :, :6]) or np.any(daily[:, :, [20, 22, 24]]):
            raise ValueError("Strict wellness-only still contains training information")
    return x


def weighted_standardized_mse(prediction, target, weights):
    if prediction.shape != target.shape or weights.shape != (len(target),):
        raise ValueError("Weighted loss requires aligned row weights")
    return (torch.square(prediction - target).mean(dim=1) * weights).mean()


def primary_score(y_standardized, prediction, athlete_ids):
    return float(equal_athlete_mae(y_standardized, prediction, athlete_ids).mean())


@torch.no_grad()
def predict_standardized(model, inputs, batch_size=128):
    model.eval()
    x = torch.as_tensor(inputs, dtype=torch.float32, device="cpu")
    if len(x) == 0:
        raise ValueError("No prediction inputs")
    prediction = torch.cat([model(x[start:start+batch_size]) for start in range(0, len(x), batch_size)]).numpy()
    if prediction.shape != (len(x), 7) or not np.isfinite(prediction).all():
        raise ValueError("Nonfinite or incorrectly shaped predictions")
    return prediction


def reload_checkpoint(path, expected_variant=None, expected_data_fingerprint=None):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint["version"] != "supervised-mlp-h7-v1":
        raise ValueError("Unsupported MLP checkpoint")
    if expected_variant is not None and checkpoint["variant"] != expected_variant:
        raise ValueError("Checkpoint variant mismatch")
    if expected_data_fingerprint is not None and checkpoint["data_fingerprint"] != expected_data_fingerprint:
        raise ValueError("Checkpoint data fingerprint mismatch")
    model = SupervisedTabularMLP()
    model.load_state_dict(checkpoint["model_state"], strict=True)
    model.eval()
    return model, checkpoint


def train_mlp(train_x, train_y, train_ids, validation_x, validation_y, validation_ids,
              checkpoint_path, seed, variant, data_fingerprint, config=None, progress=None):
    config = config or MLPTrainingConfig()
    if variant not in ["both", "wellness_only"]:
        raise ValueError("Unknown MLP variant")
    for x, y, ids in [(train_x, train_y, train_ids), (validation_x, validation_y, validation_ids)]:
        if x.shape != (len(ids), 182) or y.shape != (len(ids), 7) or not len(ids):
            raise ValueError("MLP needs aligned nonempty [N,182]/[N,7] arrays")
        if not np.isfinite(x).all() or not np.isfinite(y).all():
            raise ValueError("Nonfinite MLP training or validation data")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    model = SupervisedTabularMLP().cpu()
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    x, y = torch.as_tensor(train_x, dtype=torch.float32), torch.as_tensor(train_y, dtype=torch.float32)
    weights = torch.as_tensor(athlete_weights(train_ids), dtype=torch.float32)
    checkpoint_path = Path(checkpoint_path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    best_score, best_prediction, no_improvement, history = float("inf"), None, 0, []
    best_epoch = None
    for epoch in range(1, config.max_epochs + 1):
        model.train()
        order = torch.randperm(len(x), generator=generator)
        loss_sum, maximum_grad_norm = 0., 0.
        for start in range(0, len(x), config.batch_size):
            batch = order[start:start+config.batch_size]
            optimizer.zero_grad(set_to_none=True)
            prediction = model(x[batch])
            loss = weighted_standardized_mse(prediction, y[batch], weights[batch])
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite training loss")
            loss.backward()
            if any(p.grad is None or not torch.isfinite(p.grad).all() for p in model.parameters()):
                raise ValueError("Missing or nonfinite parameter gradients")
            norm = nn.utils.clip_grad_norm_(model.parameters(), config.gradient_clip, error_if_nonfinite=True)
            maximum_grad_norm = max(maximum_grad_norm, float(norm))
            optimizer.step()
            loss_sum += float(loss.detach()) * len(batch)
        validation_prediction = predict_standardized(model, validation_x, config.batch_size)
        # Float64 original standardized labels retain the verified endpoint.
        score = primary_score(validation_y, validation_prediction, validation_ids)
        if not np.isfinite(score):
            raise ValueError("Nonfinite validation metric")
        improved = score < best_score
        if improved:
            best_score, best_epoch = score, epoch
            best_prediction = validation_prediction.copy()
            no_improvement = 0
            torch.save({"version": "supervised-mlp-h7-v1", "seed": seed, "variant": variant,
                        "epoch": epoch, "validation_primary_score": score,
                        "config": asdict(config), "data_fingerprint": data_fingerprint,
                        "model_state": model.state_dict(), "optimizer_state": optimizer.state_dict(),
                        "torch_rng_state": torch.get_rng_state(), "batch_rng_state": generator.get_state()}, checkpoint_path)
        else:
            no_improvement += 1
        history.append({"epoch": epoch, "training_weighted_standardized_MSE": loss_sum/len(x),
                        "validation_primary_MAE": score, "best_so_far_MAE": best_score,
                        "selected_checkpoint_updated": improved, "maximum_preclip_grad_norm": maximum_grad_norm})
        if progress is not None and (epoch == 1 or epoch % 10 == 0 or no_improvement >= config.patience):
            progress(f"{variant} seed={seed} epoch={epoch} val={score:.6f} best={best_score:.6f} at={best_epoch}")
        if no_improvement >= config.patience:
            break
    restored, checkpoint = reload_checkpoint(checkpoint_path, variant, data_fingerprint)
    prediction = predict_standardized(restored, validation_x, config.batch_size)
    if not np.array_equal(prediction, best_prediction):
        raise ValueError("Best checkpoint reload does not reproduce validation predictions exactly")
    if checkpoint["epoch"] != best_epoch or checkpoint["validation_primary_score"] != best_score:
        raise ValueError("Reload selected a different checkpoint")
    return restored, prediction, history, {"variant": variant, "seed": seed, "best_epoch": best_epoch,
        "epochs_run": len(history), "stopped_early": len(history) < config.max_epochs,
        "validation_primary_MAE": best_score, "checkpoint_reload_exact": True,
        "parameters": sum(p.numel() for p in restored.parameters())}
