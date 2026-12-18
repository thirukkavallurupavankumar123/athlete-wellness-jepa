"""Fixed H7 supervised GRU control, sharing the reviewed MLP loss/protocol."""
from __future__ import annotations

import random
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .calendar_baselines import athlete_weights
from .supervised_mlp import (
    MLPTrainingConfig as GRUTrainingConfig, predict_standardized, primary_score,
    weighted_standardized_mse,
)


class SupervisedGRU(nn.Module):
    """Seven calendar steps -> final hidden16 -> dropout0.1 -> seven targets."""

    def __init__(self):
        super().__init__()
        self.gru = nn.GRU(input_size=26, hidden_size=16, num_layers=1, batch_first=True)
        self.dropout = nn.Dropout(0.1)
        self.head = nn.Linear(16, 7)

    def final_hidden(self, x):
        if x.ndim != 3 or tuple(x.shape[1:]) != (7, 26):
            raise ValueError("GRU input must be [B,7,26]; do not flatten the sequence")
        if not torch.isfinite(x).all():
            raise ValueError("GRU input contains nonfinite values")
        # No supplied or cached h0: each independent window begins at zero.
        _, hidden = self.gru(x)
        return hidden[-1]  # [B,16], one unidirectional layer

    def forward(self, x):
        return self.head(self.dropout(self.final_hidden(x)))


def prepare_daily_inputs(windows, variant):
    if variant not in ["both", "wellness_only"]:
        raise ValueError("Only both and strict wellness_only GRU variants are permitted")
    x = np.concatenate([windows.training, windows.wellness, windows.metadata], axis=2).astype(np.float32)
    if x.shape != (len(windows.window_id), 7, 26) or not np.isfinite(x).all():
        raise ValueError("Expected finite H7 daily input [N,7,26]")
    if variant == "wellness_only":
        x[:, :, :6] = 0.
        x[:, :, [20, 22, 24]] = 0.
    return x


def reload_gru_checkpoint(path, expected_variant=None, expected_data_fingerprint=None):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint["version"] != "supervised-gru-h7-v1":
        raise ValueError("Unsupported GRU checkpoint")
    if expected_variant is not None and checkpoint["variant"] != expected_variant:
        raise ValueError("Checkpoint variant mismatch")
    if expected_data_fingerprint is not None and checkpoint["data_fingerprint"] != expected_data_fingerprint:
        raise ValueError("Checkpoint data fingerprint mismatch")
    model = SupervisedGRU()
    model.load_state_dict(checkpoint["model_state"], strict=True)
    model.eval()
    return model, checkpoint


def train_gru(train_x, train_y, train_ids, validation_x, validation_y, validation_ids,
              checkpoint_path, seed, variant, data_fingerprint, config=None, progress=None):
    config = config or GRUTrainingConfig()
    if variant not in ["both", "wellness_only"] or seed not in [0, 1, 2] or isinstance(seed, bool):
        raise ValueError("GRU permits explicit seeds0/1/2 and the two fixed variants")
    for x, y, ids in [(train_x, train_y, train_ids), (validation_x, validation_y, validation_ids)]:
        if x.shape != (len(ids), 7, 26) or y.shape != (len(ids), 7) or not len(ids):
            raise ValueError("GRU needs aligned nonempty [N,7,26]/[N,7] arrays")
        if not np.isfinite(x).all() or not np.isfinite(y).all():
            raise ValueError("Nonfinite GRU training or validation data")
        if variant == "wellness_only" and (np.any(x[:, :, :6]) or np.any(x[:, :, [20, 22, 24]])):
            raise ValueError("Strict wellness-only contains training-derived fields")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    model = SupervisedGRU().cpu()
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    x, y = torch.as_tensor(train_x, dtype=torch.float32), torch.as_tensor(train_y, dtype=torch.float32)
    weights = torch.as_tensor(athlete_weights(train_ids), dtype=torch.float32)
    checkpoint_path = Path(checkpoint_path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    best_score, best_prediction, no_improvement, history = float("inf"), None, 0, []
    best_epoch, stop_reason = None, "maximum_epochs"
    for epoch in range(1, config.max_epochs + 1):
        model.train()
        order = torch.randperm(len(x), generator=generator)
        loss_sum, maximum_grad_norm = 0., 0.
        for start in range(0, len(x), config.batch_size):
            batch = order[start:start+config.batch_size]
            # Permute windows along N only: the seven positions stay ordered.
            optimizer.zero_grad(set_to_none=True)
            loss = weighted_standardized_mse(model(x[batch]), y[batch], weights[batch])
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
        score = primary_score(validation_y, validation_prediction, validation_ids)
        if not np.isfinite(score):
            raise ValueError("Nonfinite validation metric")
        improved = score < best_score
        if improved:
            best_score, best_epoch = score, epoch
            best_prediction = validation_prediction.copy()
            no_improvement = 0
            torch.save({"version": "supervised-gru-h7-v1", "seed": seed, "variant": variant,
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
            progress(f"GRU {variant} seed={seed} epoch={epoch} val={score:.6f} best={best_score:.6f} at={best_epoch}")
        if no_improvement >= config.patience:
            stop_reason = "validation_patience"
            break
    restored, checkpoint = reload_gru_checkpoint(checkpoint_path, variant, data_fingerprint)
    prediction = predict_standardized(restored, validation_x, config.batch_size)
    if not np.array_equal(prediction, best_prediction):
        raise ValueError("Best GRU checkpoint reload does not reproduce predictions exactly")
    if checkpoint["epoch"] != best_epoch or checkpoint["validation_primary_score"] != best_score:
        raise ValueError("Reload selected a different GRU checkpoint")
    return restored, prediction, history, {"variant": variant, "seed": seed, "best_epoch": best_epoch,
        "epochs_run": len(history), "stop_reason": stop_reason,
        "validation_primary_MAE": best_score, "checkpoint_reload_exact": True,
        "parameters": sum(p.numel() for p in restored.parameters())}
