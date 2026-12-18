"""V0 equations/extraction generalized only to the two approved dimensions."""
import math
import numpy as np
import torch
from torch.nn import functional as F

def variance_penalty(z):
    if z.ndim != 2 or z.shape[1] not in (16, 64) or not len(z) or not torch.isfinite(z).all():
        raise ValueError("Variance penalty needs finite [B,16]")
    normalized = F.normalize(z, dim=-1)
    std = torch.sqrt(normalized.var(dim=0, correction=0) + 1e-4)
    return F.relu(0.5 / math.sqrt(z.shape[1]) - std).mean()


def training_loss(model, history, future, weights):
    model.validate_future(future)
    if len(history) != len(future) or weights.shape != (len(history),) or not torch.isfinite(weights).all() or not torch.all(weights > 0):
        raise ValueError("Training future and positive athlete weights must align")
    out = model(history)
    target = model.encode_target(future)
    # This future-only online call is a training regularizer, never context.
    online_future = model.online_wellness_encoder(future)
    prediction_normalized = F.normalize(out["prediction"], dim=-1)
    target_normalized = F.normalize(target.detach(), dim=-1)
    alignment = ((1. - (prediction_normalized * target_normalized).sum(-1)) * weights).mean()
    prediction_variance = variance_penalty(out["prediction"])
    future_variance = variance_penalty(online_future)
    total = alignment + prediction_variance + future_variance
    components = {"alignment": alignment, "prediction_variance": prediction_variance,
                  "online_future_variance": future_variance, "total": total,
                  "prediction_l2_norm": out["prediction"].norm(dim=-1).mean().detach(),
                  "target_l2_norm": target.norm(dim=-1).mean().detach()}
    return total, components


@torch.no_grad()
def extract_representations(model, history, future=None, batch_size=128):
    model.eval()
    x = torch.as_tensor(history, dtype=torch.float32)
    if not len(x):
        raise ValueError("Cannot extract empty representation set")
    arrays = {"context": [], "prediction": []}
    if future is not None:
        future = torch.as_tensor(future, dtype=torch.float32)
        if len(future) != len(x):
            raise ValueError("Diagnostic target rows must align")
        arrays["target"] = []
    for start in range(0, len(x), batch_size):
        out = model(x[start:start+batch_size])
        for name in ["context", "prediction"]:
            arrays[name].append(out[name].cpu().numpy())
        if future is not None:
            arrays["target"].append(model.encode_target(future[start:start+batch_size]).cpu().numpy())
    result = {name: np.concatenate(chunks) for name, chunks in arrays.items()}
    if any(value.shape != (len(x), model.predictor[-1].out_features) or not np.isfinite(value).all() for value in result.values()):
        raise ValueError("Nonfinite or malformed representations")
    return result


def latent_diagnostics(z):
    z = np.asarray(z, dtype=float)
    if z.ndim != 2 or z.shape[1] not in (16, 64) or len(z) < 2 or not np.isfinite(z).all():
        raise ValueError("Latent diagnostics need finite [N>=2,16]")
    norms = np.linalg.norm(z, axis=1)
    normalized = z / np.maximum(norms[:, None], 1e-12)
    def spectrum_and_rank(values):
        centered = values - values.mean(0)
        spectrum = np.maximum(np.linalg.eigvalsh(centered.T @ centered / len(values)), 0.)[::-1]
        trace = spectrum.sum()
        if trace <= 1e-12:
            return spectrum, 0.
        probabilities = spectrum[spectrum > 0.] / trace
        return spectrum, float(np.exp(-(probabilities * np.log(probabilities)).sum()))
    raw_spectrum, raw_rank = spectrum_and_rank(z)
    spectrum, rank = spectrum_and_rank(normalized)
    pairwise = ((normalized.sum(0) ** 2).sum() - (normalized ** 2).sum()) / (len(z) * (len(z)-1))
    return {"rows": len(z), "mean_l2_norm": float(norms.mean()),
            "raw_coordinate_std": z.std(0, ddof=0).tolist(),
            "normalized_coordinate_std": normalized.std(0, ddof=0).tolist(),
            "normalized_mean_std_ratio": float(normalized.std(0, ddof=0).mean() * math.sqrt(z.shape[1])),
            "covariance_eigenvalues": spectrum.tolist(), "raw_covariance_eigenvalues": raw_spectrum.tolist(),
            "centered_effective_rank": rank, "effective_rank_fraction": rank/z.shape[1], "raw_centered_effective_rank": raw_rank,
            "mean_pairwise_cosine": float(np.clip(pairwise, -1., 1.)),
            "constant_screen": rank == 0.}
