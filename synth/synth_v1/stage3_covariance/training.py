"""Fixed JEPA optimizer/EMA loop, selected only by a train-fitted future probe."""
from __future__ import annotations

import random
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

from synth_v0.calendar_baselines import athlete_weights, equal_athlete_mae
from synth_v1.stage2.models import build_model
from .losses import training_loss, extract_representations, latent_diagnostics
from synth_v1.stage2.probes import fit_probe, check_keys
from synth_v0.supervised_attention import prepare_inputs
from synth_v0.supervised_mlp import MLPTrainingConfig


@dataclass(frozen=True)
class JEPATrainingConfig(MLPTrainingConfig):
    patience: int = 6  # evaluations, not epochs
    evaluation_every: int = 5

    def __post_init__(self):
        super().__post_init__()
        if not isinstance(self.evaluation_every, int) or isinstance(self.evaluation_every, bool) or self.evaluation_every < 1:
            raise ValueError("Invalid JEPA evaluation cadence")


def reload_checkpoint(path, variant=None, fingerprint=None):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint["version"] != "stage3-covariance-v1" or (variant is not None and checkpoint["variant"] != variant) or (fingerprint is not None and checkpoint["data_fingerprint"] != fingerprint):
        raise ValueError("JEPA checkpoint version/variant/data fingerprint mismatch")
    model = build_model(checkpoint["dimension"], checkpoint["variant"])
    model.load_state_dict(checkpoint["model_state"], strict=True)
    model.eval()
    if any(p.grad is not None or p.requires_grad for p in model.target_encoder.parameters()):
        raise ValueError("Restored target must remain frozen")
    return model, checkpoint


def train_generalized(train, val, train_manifest, val_manifest, scale, checkpoint_path, seed,
               variant, fingerprint, config=None, progress=None, dimension=64, covariance_coefficient=.01, audit_snapshots=True):
    if dimension != 64 or covariance_coefficient not in (0., .01):
        raise ValueError("Stage-3A only permits64D and approved coefficient")
    from .artifacts import guard_checkpoint_path
    guard_checkpoint_path(checkpoint_path)
    config = config or JEPATrainingConfig()
    if seed not in (0, 1, 2) or isinstance(seed, bool) or variant not in ("both", "wellness_only"):
        raise ValueError("JEPA requires explicit seeds0/1/2 and the two frozen variants")
    check_keys(train, train_manifest, "train"); check_keys(val, val_manifest, "validation")
    tx, vx = prepare_inputs(train, variant), prepare_inputs(val, variant)
    for windows in [train, val]:
        if not np.array_equal(windows.target_wellness[:, :7], windows.y_standardized) or not np.all(windows.target_wellness[:, 7:] == 1):
            raise ValueError("Future wellness must use the unchanged target14 contract")
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.set_num_threads(1); torch.use_deterministic_algorithms(True)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    model = build_model(dimension, variant).cpu()
    optimizer = torch.optim.AdamW(model.online_parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    optimizer_ids = {id(p) for group in optimizer.param_groups for p in group["params"]}
    if optimizer_ids & {id(p) for p in model.target_encoder.parameters()}:
        raise ValueError("EMA target entered optimizer")
    x = torch.as_tensor(tx); future = torch.as_tensor(train.target_wellness, dtype=torch.float32)
    weights = torch.as_tensor(athlete_weights(train.athlete_id), dtype=torch.float32)
    checkpoint_path = Path(checkpoint_path); checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    history, diagnostics, best, best_epoch, stale = [], [], float("inf"), None, 0
    best_representations, best_probe = None, None
    stop_reason, step_count = "maximum_epochs", 0
    for epoch in range(1, config.max_epochs+1):
        model.train(); order = torch.randperm(len(x), generator=generator)
        totals = {}; maximum_norm = 0.; actual_batch_sizes = []
        for start in range(0, len(x), config.batch_size):
            rows = order[start:start+config.batch_size]
            actual_batch_sizes.append(len(rows))
            optimizer.zero_grad(set_to_none=True)
            loss, parts = training_loss(model, x[rows], future[rows], weights[rows], covariance_coefficient)
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite JEPA loss")
            loss.backward()
            if any(p.grad is not None or p.requires_grad for p in model.target_encoder.parameters()):
                raise ValueError("Target branch received gradients")
            if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.online_parameters()):
                raise ValueError("Nonfinite JEPA online gradients")
            required = [*model.backbone.gru.parameters(), *model.predictor.parameters(), *model.online_wellness_encoder.parameters()]
            if any(p.grad is None for p in required):
                raise ValueError("JEPA online path disconnected")
            norm = nn.utils.clip_grad_norm_(list(model.online_parameters()), config.gradient_clip, error_if_nonfinite=True)
            maximum_norm = max(maximum_norm, float(norm))
            optimizer.step(); model.update_ema(); step_count += 1
            for name, value in parts.items():
                totals[name] = totals.get(name, 0.) + float(value.detach()) * len(rows)
        record = {"epoch": epoch, **{f"training_{name}": total/len(x) for name, total in totals.items()},
                  "maximum_preclip_grad_norm": maximum_norm, "optimizer_steps": step_count,
                  "validation_evaluated": False, "actual_batch_sizes": actual_batch_sizes}
        if epoch % config.evaluation_every == 0 or epoch == config.max_epochs:
            if audit_snapshots:
                audit = checkpoint_path.parent/"audit_states"
                audit.mkdir(exist_ok=True)
                torch.save(model.state_dict(), audit/f"epoch_{epoch:03d}.pt")
            tr = extract_representations(model, tx, train.target_wellness, config.batch_size)
            va = extract_representations(model, vx, val.target_wellness, config.batch_size)
            probe = fit_probe(tr["prediction"], train, train_manifest, va["prediction"], val, val_manifest, scale)
            raw_prediction = probe.predict(va["prediction"])
            score = float((equal_athlete_mae(val.y_raw, raw_prediction, val.athlete_id)/scale).mean())
            if not np.isfinite(score):
                raise ValueError("Nonfinite JEPA validation probe")
            for split, representations in [("train", tr), ("validation", va)]:
                for latent, values in representations.items():
                    diagnostics.append({"epoch": epoch, "split": split, "latent": latent, **latent_diagnostics(values)})
            record.update(validation_evaluated=True, validation_primary_MAE=score,
                          probe_alphas=probe.alphas.tolist(), selected_checkpoint_updated=score < best)
            if score < best:
                best, best_epoch, stale = score, epoch, 0
                best_representations = {"train": tr, "validation": va}
                best_probe = probe
                torch.save({"covariance_coefficient": covariance_coefficient, "dimension": dimension, "version": "stage3-covariance-v1", "variant": variant, "seed": seed,
                            "epoch": epoch, "validation_primary_MAE": best, "config": asdict(config),
                            "data_fingerprint": fingerprint, "model_state": model.state_dict(),
                            "optimizer_state": optimizer.state_dict(), "torch_rng_state": torch.get_rng_state(),
                            "batch_rng_state": generator.get_state(), "optimizer_steps": step_count}, checkpoint_path)
                probe.save(checkpoint_path.with_name("selected_prediction_probe.npz"))
            else:
                stale += 1
            if progress:
                progress(f"JEPA {variant} seed={seed} epoch={epoch} probe={score:.6f} best={best:.6f} at={best_epoch} align={record['training_alignment']:.5f}")
        history.append(record)
        if stale >= config.patience:
            stop_reason = "validation_probe_patience"
            break
    restored, checkpoint = reload_checkpoint(checkpoint_path, variant, fingerprint)
    representations = {"train": extract_representations(restored, tx, train.target_wellness, config.batch_size),
                       "validation": extract_representations(restored, vx, val.target_wellness, config.batch_size)}
    for split in representations:
        for latent in representations[split]:
            if not np.array_equal(representations[split][latent], best_representations[split][latent]):
                raise ValueError("JEPA restored representations are not exact")
    if checkpoint["epoch"] != best_epoch:
        raise ValueError("JEPA restored the wrong checkpoint")
    from synth_v1.stage2.probes import FrozenProbe
    saved_probe = FrozenProbe.load(checkpoint_path.with_name("selected_prediction_probe.npz"))
    if not np.array_equal(saved_probe.predict(representations["validation"]["prediction"]), best_probe.predict(best_representations["validation"]["prediction"])):
        raise ValueError("JEPA restored probe predictions are not exact")
    return restored, representations, saved_probe, history, diagnostics, {
        "variant": variant, "seed": seed, "best_epoch": best_epoch, "epochs_run": len(history),
        "evaluations_run": sum(row["validation_evaluated"] for row in history),
        "stop_reason": stop_reason, "validation_primary_MAE": best, "checkpoint_reload_exact": True,
        "representations_reload_exact": True, "target_gradients_remained_none": True,
        "optimizer_steps_run": step_count, "selected_optimizer_steps": checkpoint["optimizer_steps"]}

