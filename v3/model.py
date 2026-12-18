"""V3 model: the V2 spec model (v2.models.v2_model.V2Model) in the one configuration of v3/DECISIONS.md 1-2.

Feature-wise encoders with missing tokens (training 27->32->64, wellness 63->32->64), metadata encoder 6->12->16, two
FiLM heads (identity init), independent gated fusion (gate 146->16->2, 1 + tanh, zero-init; interaction 146->64->64),
GRU over the 28-day history keeping all hidden states (not-yet-seen prefix skipped), multi-scale residual attention
(3/7/14/28 days, zero-init queries and projection), projected residual predictor (64->64 + 64->128->64), PLAIN
residual decoder (64->32->7, zero-init output) on the masked 7-day mean b (V1 fallbacks), EMA target = unconditioned
wellness encoder (0.99). 94,217 trainable parameters + 4,832 EMA. Nothing in v2/ is modified.

`inspect` computes analysis-only summaries (gates, FiLM, attention by lag, decoder correction); it never changes outputs.
"""
import numpy as np
import torch

from v2.models import v2_model
from v2.models.v2_model import V2Model

HISTORY = 28
CONFIG = {"aggregation": "attention", "decoder": "plain", "film": True, "gate": True, "zero_init_correction": False}
SPEC_ONLINE, SPEC_EMA = 94217, 4832


def build_model(seed):
    """A fresh V3 model; its initial values depend only on `seed`."""
    torch.manual_seed(seed)
    return V2Model(**CONFIG)


def parameter_counts():
    return v2_model.parameter_counts(**CONFIG)


def to_batch(ws, rows=None):
    """WindowSet -> V2Model input dict over the 28-day history (no targets)."""
    return v2_model.batch(ws, rows, history=HISTORY)


def index(b, rows):
    return {k: v[rows] for k, v in b.items()}


@torch.no_grad()
def predict_std(model, b, batch=512):
    """Standardized forecasts [N,7] in evaluation mode."""
    model.eval()
    n = len(b["baseline_std"])
    return torch.cat([model(index(b, slice(s, s + batch)))["forecast_std"] for s in range(0, n, batch)]).numpy().astype(float)


@torch.no_grad()
def inspect(model, b, batch=512):
    """Evaluation-window summaries (analysis only).

    - gates: mean / SD of g_training, g_wellness over real (not-yet-seen excluded) days, and over days the modality is
      observed;
    - film: mean |gamma - 1| and mean |beta| per modality over days the modality is observed;
    - attention: mean weight per slice (3/7/14/28) and lag (1 = day u-1 ... 28 = day u-28) over evaluation windows;
    - decoder: mean |y_hat - b| per target in training-SD units (the decoder's correction of the 7-day mean).
    """
    model.eval()
    n = len(b["baseline_std"])
    acc = {k: [] for k in ("gt", "gw", "gt_obs", "gw_obs", "film_t_scale", "film_t_shift", "film_w_scale", "film_w_shift")}
    att, corr = [], []
    agg = model.aggregation
    for s in range(0, n, batch):
        x = index(b, slice(s, s + batch))
        flags = x["flags"]
        valid = ~x["not_yet_seen"]
        c = model.metadata(flags, x["gap_log"])
        z_t = model.training_encoder(x["train_val"], x["train_mask"])
        z_w = model.wellness_encoder(x["well_val"], x["well_mask"])
        ft, fw = model.film_training.lin(c).chunk(2, -1), model.film_wellness.lin(c).chunk(2, -1)
        zt2, zw2 = ft[0] * z_t + ft[1], fw[0] * z_w + fw[1]
        a_t, a_w = flags[..., 0:1], flags[..., 1:2]
        g = model.fusion.gates(a_t * zt2, a_w * zw2, c, a_t, a_w)
        ot, ow = (flags[..., 0] > .5) & valid, (flags[..., 1] > .5) & valid
        acc["gt"].append(g[..., 0][valid]); acc["gw"].append(g[..., 1][valid])
        acc["gt_obs"].append(g[..., 0][ot]); acc["gw_obs"].append(g[..., 1][ow])
        acc["film_t_scale"].append((ft[0] - 1).abs().mean(-1)[ot]); acc["film_t_shift"].append(ft[1].abs().mean(-1)[ot])
        acc["film_w_scale"].append((fw[0] - 1).abs().mean(-1)[ow]); acc["film_w_shift"].append(fw[1].abs().mean(-1)[ow])
        agg.record = []
        out = model(x)
        att.append(agg.record[0])                                        # [B, 4, T]
        agg.record = None
        corr.append((out["forecast_std"] - x["baseline_std"]).abs())
    out = {}
    for k, v in acc.items():
        t = torch.cat(v)
        out[k + "_mean"] = float(t.mean())
        if k.startswith("g"):
            out[k + "_sd"] = float(t.std(correction=0))
    A = torch.cat(att).mean(0).numpy()                                   # [4, T], position T-1 = lag 1
    out["attention_by_lag"] = {str(sc): A[i, ::-1][:sc].tolist() for i, sc in enumerate(agg.scales)}
    out["decoder_correction_per_target"] = torch.cat(corr).mean(0).tolist()
    return out


def attention_summary(by_lag):
    """Share of attention on the most recent 3 / 7 days per slice (from inspect()['attention_by_lag'])."""
    return {sc: {"lag1": w[0], "first3": float(np.sum(w[:3])), "first7": float(np.sum(w[:7]))} for sc, w in by_lag.items()}
