"""V2 spec blocks (PDF sections 03-11), written from scratch. Not used by stage T (which runs the V1 recipe);
assembled in v2_model.V2Model for later stages.

Shapes: B windows, T days. Per-day modality inputs are values [.., F] (standardized, finite placeholder where
missing) and masks [.., F] (1 observed).
"""
import math

import torch
from torch import nn
from torch.nn import functional as F

D = 64


def _linear_init_(w, b, fan_in):
    """nn.Linear's default initialisation for a weight/bias of the given fan-in (kaiming-uniform a=sqrt(5))."""
    bound = 1 / math.sqrt(fan_in)
    nn.init.uniform_(w, -bound, bound)
    nn.init.uniform_(b, -bound, bound)


class FeatureBlock(nn.Module):
    """Independent per-feature 1 -> 8 -> 8 MLP (GELU) + learned 8D missing token + appended mask.
    e_i = m_i f_i(x_i) + (1 - m_i) u_i;  v_i = [e_i, m_i]  ->  output [.., F * 9]. 96 parameters per feature."""

    def __init__(self, n_features, width=8):
        super().__init__()
        F_, W = n_features, width
        self.w1, self.b1 = nn.Parameter(torch.empty(F_, W)), nn.Parameter(torch.empty(F_, W))
        self.w2, self.b2 = nn.Parameter(torch.empty(F_, W, W)), nn.Parameter(torch.empty(F_, W))
        self.missing = nn.Parameter(torch.empty(F_, W))
        for i in range(F_):
            _linear_init_(self.w1[i], self.b1[i], 1)
            _linear_init_(self.w2[i], self.b2[i], W)
        nn.init.normal_(self.missing, std=.02)
        self.n_features, self.width = F_, W

    def forward(self, values, masks):
        m = masks.to(values.dtype)
        x = torch.where(masks.bool(), values, torch.zeros_like(values))          # finite placeholder 0
        h = F.gelu(x[..., None] * self.w1 + self.b1)                              # [.., F, W]
        f = torch.einsum("...fi,fji->...fj", h, self.w2) + self.b2               # W2[f] is [out, in]
        e = m[..., None] * f + (1 - m[..., None]) * self.missing
        return torch.cat([e, m[..., None]], -1).flatten(-2)                       # [.., F*9]


class ModalityEncoder(nn.Module):
    """Feature blocks -> concat (9F) -> Linear 9F->32 -> GELU -> Linear 32->64. No output activation/norm."""

    def __init__(self, n_features):
        super().__init__()
        self.features = FeatureBlock(n_features)
        self.mlp = nn.Sequential(nn.Linear(9 * n_features, 32), nn.GELU(), nn.Linear(32, D))

    def forward(self, values, masks):
        return self.mlp(self.features(values, masks))


class MetadataEncoder(nn.Module):
    """4 binary flags kept as is + two gap embeddings log1p(days) -> Linear 1->4 -> GELU, multiplied by the seen flag
    (unseen gap: finite placeholder, embedding zeroed); concat 12 -> Linear 12->16 -> GELU = context c (16D)."""

    def __init__(self):
        super().__init__()
        self.gap_training, self.gap_wellness = nn.Linear(1, 4), nn.Linear(1, 4)
        self.proj = nn.Linear(12, 16)

    def forward(self, flags, gap_log):
        # flags: [.., 4] training_observed, wellness_observed, training_seen, wellness_seen; gap_log: [.., 2]
        gt = F.gelu(self.gap_training(gap_log[..., 0:1])) * flags[..., 2:3]
        gw = F.gelu(self.gap_wellness(gap_log[..., 1:2])) * flags[..., 3:4]
        return F.gelu(self.proj(torch.cat([flags, gt, gw], -1)))


class FiLM(nn.Module):
    """16 -> 128 = 64 scale + 64 shift; identity at init (zero weights, scale bias 1, shift bias 0)."""

    def __init__(self, c=16):
        super().__init__()
        self.lin = nn.Linear(c, 2 * D)
        nn.init.zeros_(self.lin.weight)
        with torch.no_grad():
            self.lin.bias.copy_(torch.cat([torch.ones(D), torch.zeros(D)]))

    def forward(self, z, c):
        gamma, beta = self.lin(c).chunk(2, -1)
        return gamma * z + beta


class GatedFusion(nn.Module):
    """h = a z'; q = MLP(concat(h, h_w, c, a, a_w)); g = 1 + tanh(q) (zero-init last layer -> g = 1);
    z_daily = MLP(concat(g h, g_w h_w, c, a, a_w)). gate=False gives the masked-concatenation baseline."""

    def __init__(self, gate=True):
        super().__init__()
        n = 2 * D + 16 + 2
        self.use_gate = gate
        if gate:
            self.gate = nn.Sequential(nn.Linear(n, 16), nn.GELU(), nn.Linear(16, 2))
            nn.init.zeros_(self.gate[2].weight); nn.init.zeros_(self.gate[2].bias)
        self.interaction = nn.Sequential(nn.Linear(n, D), nn.GELU(), nn.Linear(D, D))

    def gates(self, h_t, h_w, c, a_t, a_w):
        if not self.use_gate:
            return torch.ones(*h_t.shape[:-1], 2, dtype=h_t.dtype)
        return 1 + torch.tanh(self.gate(torch.cat([h_t, h_w, c, a_t, a_w], -1)))

    def forward(self, z_t, z_w, c, a_t, a_w):
        h_t, h_w = a_t * z_t, a_w * z_w                                           # hard masks after FiLM
        g = self.gates(h_t, h_w, c, a_t, a_w)
        return self.interaction(torch.cat([g[..., :1] * h_t, g[..., 1:] * h_w, c, a_t, a_w], -1))


class ProjectedResidualPredictor(nn.Module):
    """z_hat = W_b z + b_b + W_2 GELU(W_1 z + b_1) + b_2 (64->64 plus 64->128->64)."""

    def __init__(self, zero_init_correction=False):
        super().__init__()
        self.base = nn.Linear(D, D)
        self.correction = nn.Sequential(nn.Linear(D, 128), nn.GELU(), nn.Linear(128, D))
        if zero_init_correction:
            nn.init.zeros_(self.correction[2].weight); nn.init.zeros_(self.correction[2].bias)

    def forward(self, z):
        return self.base(z) + self.correction(z)


class GatedResidualDecoder(nn.Module):
    """y_hat = b + alpha_k (direct - b), direct = Linear 32->7 (GELU (Linear 64->32 z_hat)), standardized space.
    alpha (7, one per target) initialised to 0 -> the forecast starts exactly at the 7-day mean b.
    alpha is unconstrained (a learned per-target blend; values outside [0, 1] are allowed and logged)."""

    def __init__(self):
        super().__init__()
        self.direct = nn.Sequential(nn.Linear(D, 32), nn.GELU(), nn.Linear(32, 7))
        self.alpha = nn.Parameter(torch.zeros(7))

    def forward(self, z_hat, b):
        return b + self.alpha * (self.direct(z_hat) - b)


class PlainResidualDecoder(nn.Module):
    """PDF section 11: y_hat = b + Linear 32->7 (GELU (Linear 64->32 z_hat)), output layer zero-initialised."""

    def __init__(self):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(D, 32), nn.GELU(), nn.Linear(32, 7))
        nn.init.zeros_(self.mlp[2].weight); nn.init.zeros_(self.mlp[2].bias)

    def forward(self, z_hat, b):
        return b + self.mlp(z_hat)


DECODERS = {"gated": GatedResidualDecoder, "plain": PlainResidualDecoder}
