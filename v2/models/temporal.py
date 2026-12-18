"""Temporal blocks: GRU that skips "not yet seen" prefix days, and aggregation modules.

Not-yet-seen (NYS) positions are always a prefix of the history (v2.data.windows). The GRU starts at the first
real day with h0 = 0, which is exactly the GRU run on the shorter real sequence; NYS positions contribute nothing.
Real missing days (after the first record) are processed as ordinary (metadata-only) days.

Aggregation modules map (final state h_last [B,64], hidden states H [B,T,64], daily fused states Z [B,T,64],
valid mask [B,T] (not NYS), observed mask [B,T] (any modality observed)) -> context [B,64]:
- FinalState: h_last (V1 behaviour).
- MultiScaleAttention (spec section 08): nested slices of the last 3/7/14/28 days of H; shared keys
  tanh(Linear 64->16); one query per slice (zero-init -> uniform weights over valid days); concat 4x64 ->
  Linear 256->64 (zero-init); context = h_last + projection. Real missing days included, NYS excluded.
- WindowMeans: masked means of the daily fused states Z over the last 3/7/14/28 OBSERVED days-in-slice (NYS and
  days with no observed modality excluded; empty slice -> zero mean), represented as the long-window level and
  short-minus-long contrasts [m28, m3-m28, m7-m28, m14-m28] plus the observed fraction of each slice (4);
  Linear 260->64 (zero-init); context = h_last + projection.
  Note: under a linear projection, [m28, ms - m28] spans exactly the same space as the raw means [m3, m7, m14, m28];
  the contrast form is a reparametrization (it changes only the weight-decay geometry), so a separate "raw means"
  arm would add no new function class. It is therefore one module, not two.
- MeansAndAttention: h_last + both residual projections (stage-A arm A3).
"""
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

SCALES = (3, 7, 14, 28)


def run_gru(gru, states, valid):
    """states [B,T,D], valid [B,T] bool with invalid positions forming a prefix. Returns (H [B,T,D] with zeros at
    invalid positions, h_last [B,D]). Without invalid positions this is exactly gru(states)."""
    B, T, _ = states.shape
    if bool(valid.all()):
        out, h = gru(states)
        return out, h[-1]
    lengths = valid.sum(1)
    if bool((lengths == 0).any()):
        raise ValueError("a window without any real day")
    start = T - lengths                                           # first real position per row
    t = torch.arange(T)
    src = (start[:, None] + t[None, :]).clamp(max=T - 1)          # left-align real days
    seq = torch.gather(states, 1, src[..., None].expand(-1, -1, states.shape[2]))
    packed = pack_padded_sequence(seq, lengths.cpu(), batch_first=True, enforce_sorted=False)
    out_p, h = gru(packed)
    out_l, _ = pad_packed_sequence(out_p, batch_first=True, total_length=T)   # [B,T,D] left-aligned
    back = (t[None, :] - start[:, None]).clamp(min=0)            # original position -> aligned index
    out = torch.gather(out_l, 1, back[..., None].expand(-1, -1, out_l.shape[2]))
    out = torch.where(valid[..., None], out, torch.zeros_like(out))
    return out, h[-1]


class FinalState(nn.Module):
    n_params_note = "no parameters"

    def forward(self, h_last, H, Z, valid, observed):
        return h_last


class MultiScaleAttention(nn.Module):
    def __init__(self, d=64, k=16, scales=SCALES):
        super().__init__()
        self.scales = scales
        self.keys = nn.Linear(d, k)
        self.queries = nn.Parameter(torch.zeros(len(scales), k))
        self.proj = nn.Linear(len(scales) * d, d)
        nn.init.zeros_(self.proj.weight); nn.init.zeros_(self.proj.bias)
        self.record = None          # analysis only: set to a list to collect the attention weights [B,T] per slice

    def delta(self, h_last, H, Z, valid, observed):
        B, T, D = H.shape
        keys = torch.tanh(self.keys(H))                           # [B,T,k]
        pooled, weights = [], []
        for i, s in enumerate(self.scales):
            in_slice = torch.zeros(T, dtype=torch.bool)
            in_slice[max(T - s, 0):] = True
            m = valid & in_slice[None, :]
            e = keys @ self.queries[i]                            # [B,T]
            e = e.masked_fill(~m, float("-inf"))
            a = torch.softmax(e, 1)
            a = torch.where(m, a, torch.zeros_like(a))
            pooled.append((a[..., None] * H).sum(1))
            weights.append(a.detach())
        if self.record is not None:
            self.record.append(torch.stack(weights, 1))           # [B, n_scales, T]
        return self.proj(torch.cat(pooled, -1))

    def forward(self, h_last, H, Z, valid, observed):
        return h_last + self.delta(h_last, H, Z, valid, observed)


class WindowMeans(nn.Module):
    def __init__(self, d=64, scales=SCALES):
        super().__init__()
        self.scales = scales
        self.proj = nn.Linear(len(scales) * d + len(scales), d)
        nn.init.zeros_(self.proj.weight); nn.init.zeros_(self.proj.bias)

    @staticmethod
    def means(Z, mask, scales=SCALES):
        B, T, D = Z.shape
        ms, fr = [], []
        for s in scales:
            in_slice = torch.zeros(T, dtype=torch.bool)
            in_slice[max(T - s, 0):] = True
            m = (mask & in_slice[None, :]).to(Z.dtype)
            n = m.sum(1, keepdim=True)
            ms.append((m[..., None] * Z).sum(1) / n.clamp(min=1))
            fr.append(n / min(s, T))
        return ms, fr

    def delta(self, h_last, H, Z, valid, observed):
        ms, fr = self.means(Z, valid & observed, self.scales)
        long = ms[-1]
        feats = [long] + [m - long for m in ms[:-1]] + fr
        return self.proj(torch.cat(feats, -1))

    def forward(self, h_last, H, Z, valid, observed):
        return h_last + self.delta(h_last, H, Z, valid, observed)


class MeansAndAttention(nn.Module):
    """Stage-A arm A3: h_last + the WindowMeans projection + the MultiScaleAttention projection (both zero-init)."""

    def __init__(self, d=64, scales=SCALES):
        super().__init__()
        self.means = WindowMeans(d, scales)
        self.attention = MultiScaleAttention(d, scales=scales)

    def forward(self, h_last, H, Z, valid, observed):
        return h_last + self.means.delta(h_last, H, Z, valid, observed) + self.attention.delta(h_last, H, Z, valid, observed)


AGGREGATIONS = {"final": FinalState, "attention": MultiScaleAttention, "means": WindowMeans, "means+attention": MeansAndAttention}
