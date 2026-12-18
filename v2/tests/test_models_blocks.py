"""Unit tests of the V2 model code (no scoring): initialisation, masking, leakage, EMA target, temporal blocks and
parameter counts recomputed from the configs (v2/models/README.md)."""
import math

import numpy as np
import pytest
import torch

from v2.data import calendar as C
from v2.data.normalize import FoldScaler
from v2.data.windows import build
from v2.models import blocks, losses, recipe, temporal, v1_front, v2_model
from v2.models.v1_front import V1FinalArm, to_inputs
from v2.models.v2_model import V2Model

from .conftest import make_calendar

AGGS = ("final", "attention", "means", "means+attention")
LOG28 = math.log1p(28)


@pytest.fixture(scope="module", autouse=True)
def determinism():
    recipe.set_determinism()


# ---------------------------------------------------------------- synthetic batches
def random_batch(B=12, T=28, seed=0, nys_max=20):
    """A consistent random input batch: not-yet-seen prefix per row, random missingness, values 0 where masked,
    observed flags = any mask of the modality, seen flags 0 before a modality's first record, unseen gaps = 28."""
    g = np.random.default_rng(seed)
    nys = np.zeros((B, T), bool)
    for i in range(B):
        nys[i, :g.integers(0, nys_max + 1)] = True
    tm = (g.random((B, T, 1)) < .7) & (g.random((B, T, 3)) < .9)
    wm = (g.random((B, T, 1)) < .6) & (g.random((B, T, 7)) < .85)
    wm[:, -1] = True                                                    # keep u-1 a real, observed day
    tm[nys], wm[nys] = False, False
    seen_t, seen_w = np.cumsum(tm.any(-1), 1) > 0, np.cumsum(wm.any(-1), 1) > 0
    flags = np.stack([tm.any(-1), wm.any(-1), seen_t, seen_w], -1).astype(np.float32)
    days = g.integers(0, 29, (B, T, 2))
    gaps = np.where(flags[..., 2:] > 0, days, 28)
    b = {"train_val": np.where(tm, g.normal(size=tm.shape), 0), "train_mask": tm,
         "well_val": np.where(wm, g.normal(size=wm.shape), 0), "well_mask": wm,
         "flags": flags, "gap_log": np.log1p(gaps), "not_yet_seen": nys, "baseline_std": g.normal(size=(B, 7))}
    return {k: torch.as_tensor(v) if v.dtype == bool else torch.as_tensor(np.asarray(v, np.float32)) for k, v in b.items()}


def v1_x(b):
    """The same batch in the V1-arm layout [B,T,27] (gaps already bounded: log1p(d)/log1p(28))."""
    f = lambda k: b[k].float()  # noqa: E731
    return torch.cat([f("train_val"), f("train_mask"), f("well_val"), f("well_mask"), f("flags"),
                      f("gap_log") / LOG28, f("not_yet_seen")[..., None]], -1)


def clone(b):
    return {k: v.clone() for k, v in b.items()}


def v2(seed=0, **kw):
    torch.manual_seed(seed)
    return V2Model(**kw).eval()


def v1(agg, seed=0):
    torch.manual_seed(seed)
    return V1FinalArm(agg).eval()


def outputs_v2(m, b):
    with torch.no_grad():
        return m(b)


def outputs_v1(a, x):
    with torch.no_grad():
        return a(x)


def same(a, b):
    return all(torch.equal(a[k], b[k]) for k in a)


# ---------------------------------------------------------------- initialisation
@pytest.mark.parametrize("decoder", ["gated", "plain"])
@pytest.mark.parametrize("agg", AGGS)
def test_decoder_initialises_exactly_to_7day_mean(decoder, agg):
    m = v2(1, aggregation=agg, decoder=decoder)
    b = random_batch(seed=1)
    assert torch.equal(outputs_v2(m, b)["forecast_std"], b["baseline_std"])
    d = blocks.DECODERS[decoder]()
    z, base = torch.randn(50, 64) * 10, torch.randn(50, 7)
    assert torch.equal(d(z, base), base)


def test_film_initialises_to_identity():
    f = blocks.FiLM()
    z, c = torch.randn(40, 28, 64), torch.randn(40, 28, 16) * 5
    assert torch.equal(f(z, c), z)
    m = v2(2)
    b = random_batch(seed=2)
    with torch.no_grad():
        c = m.metadata(b["flags"], b["gap_log"])
        zt, zw = m.training_encoder(b["train_val"], b["train_mask"]), m.wellness_encoder(b["well_val"], b["well_mask"])
        no_film = m.fusion(zt, zw, c, b["flags"][..., 0:1], b["flags"][..., 1:2])
        assert torch.equal(m.daily(b), no_film)


def test_fusion_gates_initialise_to_one():
    torch.manual_seed(3)
    gated = blocks.GatedFusion(True)
    plain = blocks.GatedFusion(False)
    plain.interaction.load_state_dict(gated.interaction.state_dict())
    zt, zw, c = torch.randn(30, 64), torch.randn(30, 64), torch.randn(30, 16)
    at, aw = (torch.rand(30, 1) < .5).float(), (torch.rand(30, 1) < .5).float()
    assert torch.equal(gated.gates(zt * at, zw * aw, c, at, aw), torch.ones(30, 2))
    assert torch.equal(gated(zt, zw, c, at, aw), plain(zt, zw, c, at, aw))


@pytest.mark.parametrize("agg", ["attention", "means", "means+attention"])
def test_aggregation_projection_initialises_to_final_state(agg):
    m = v2(4, aggregation=agg)
    b = random_batch(seed=4)
    with torch.no_grad():
        _, h_last = temporal.run_gru(m.gru, m.daily(b), ~b["not_yet_seen"])
        assert torch.equal(m(b)["context"], h_last)
    a = v1(agg, 4)
    x = v1_x(b)
    with torch.no_grad():
        bb = a.model.backbone
        x26, meta, valid = bb.split(x)
        _, h_last = temporal.run_gru(bb.gru, bb.daily_states(x26, meta), valid)
        assert torch.equal(a(x)["context"], h_last)


def test_v1_arm_aggregation_does_not_change_v1_initial_values():
    """The aggregation module is created last, so the V1 modules and aux head start identical across arms."""
    s = {k: v1(k, 7).state_dict() for k in AGGS}
    for k in AGGS[1:]:
        for name, t in s["final"].items():
            assert torch.equal(t, s[k][name]), name


def test_aggregation_init_leaves_global_rng_unchanged():
    """B3: modules are initialised from a separate fixed generator, so the dropout stream is identical across arms."""
    draws = {}
    for k in AGGS:
        torch.manual_seed(11)
        V1FinalArm(k)
        draws[k] = torch.rand(5)
    assert all(torch.equal(draws["final"], d) for d in draws.values())
    a, b = V1FinalArm("attention"), V1FinalArm("attention")                 # fixed generator: same module init
    assert torch.equal(a.aggregation.keys.weight, b.aggregation.keys.weight)


def test_means_and_attention_is_the_sum_of_both_projections():
    torch.manual_seed(18)
    m = temporal.MeansAndAttention().double()
    with torch.no_grad():
        for p in (m.means.proj.weight, m.attention.proj.weight):
            p.copy_(torch.randn_like(p) * .1)
    b = random_batch(seed=18)
    valid, observed = ~b["not_yet_seen"], (b["flags"][..., 0] > 0) | (b["flags"][..., 1] > 0)
    H, Z, h = (torch.randn(12, 28, 64, dtype=torch.float64), torch.randn(12, 28, 64, dtype=torch.float64),
               torch.randn(12, 64, dtype=torch.float64))
    exp = h + (m.means(h, H, Z, valid, observed) - h) + (m.attention(h, H, Z, valid, observed) - h)
    torch.testing.assert_close(m(h, H, Z, valid, observed), exp)


def test_attention_recorder_leaves_outputs_identical():
    b = random_batch(seed=19)
    x = v1_x(b)
    for agg in ("attention", "means+attention"):
        a = v1(agg, 19)
        ref = outputs_v1(a, x)
        att = a.aggregation if agg == "attention" else a.aggregation.attention
        att.record = []
        assert same(ref, outputs_v1(a, x))
        w = att.record[0]
        assert w.shape == (12, 4, 28)
        valid = ~b["not_yet_seen"]
        torch.testing.assert_close(w.sum(-1), torch.ones(12, 4))
        assert torch.all(w[~valid[:, None, :].expand(-1, 4, -1)] == 0)


# ---------------------------------------------------------------- masking: NYS and missing positions
def _perturb_masked(b, seed):
    g = torch.Generator().manual_seed(seed)
    p = clone(b)
    for v, m in (("train_val", "train_mask"), ("well_val", "well_mask")):
        noise = torch.randn(p[v].shape, generator=g) * 3
        p[v] = torch.where(p[m], p[v], noise)                         # only masked (missing) values change
    for k, s in ((0, 2), (1, 3)):                                     # gaps of an unseen modality (incl. NYS)
        noise = torch.rand(p["gap_log"][..., k].shape, generator=g) * 4
        p["gap_log"][..., k] = torch.where(p["flags"][..., s] > 0, p["gap_log"][..., k], noise)
    return p


def _perturb_nys(b, seed):
    """Everything at not-yet-seen positions: values, masks, flags and gaps (kept binary / finite)."""
    g = torch.Generator().manual_seed(seed)
    p = clone(b)
    nys = p["not_yet_seen"]
    for k in ("train_val", "well_val", "gap_log"):
        p[k] = torch.where(nys[..., None], torch.randn(p[k].shape, generator=g) * 3, p[k])
    for k in ("train_mask", "well_mask"):
        p[k] = torch.where(nys[..., None], torch.rand(p[k].shape, generator=g) < .5, p[k])
    p["flags"] = torch.where(nys[..., None], (torch.rand(p["flags"].shape, generator=g) < .5).float(), p["flags"])
    return p


@pytest.mark.parametrize("agg", AGGS)
def test_v2_missing_and_nys_positions_act_only_through_tokens_and_flags(agg):
    m = v2(5, aggregation=agg)
    b = random_batch(seed=5)
    ref = outputs_v2(m, b)
    assert same(ref, outputs_v2(m, _perturb_masked(b, 1)))
    assert same(ref, outputs_v2(m, _perturb_nys(b, 2)))
    # sanity: the masks and flags themselves do matter
    q = clone(b); q["well_mask"][:, -1, 0] = ~q["well_mask"][:, -1, 0]
    assert not torch.equal(ref["prediction"], outputs_v2(m, q)["prediction"])


@pytest.mark.parametrize("agg", AGGS)
def test_v1_arm_nys_and_absent_modality_positions_act_only_through_flags(agg):
    """V1 front end: a NYS day, and the whole feature block of an absent modality, never reach the output. (Within a
    PRESENT modality, V1 reads a missing feature as value 0 + mask 0; the data layer guarantees the 0 placeholder,
    tested in test_data_synthetic.test_missing_vs_real_zero; kept as is for V1 fidelity.)"""
    a = v1(agg, 6)
    b = random_batch(seed=6)
    x = v1_x(b)
    ref = outputs_v1(a, x)
    p = v1_x(_perturb_nys(b, 3))
    p[..., 20:26] = torch.where(b["not_yet_seen"][..., None], p[..., 20:26], x[..., 20:26])
    torch.testing.assert_close(outputs_v1(a, p), ref, rtol=0, atol=1e-6)
    q = x.clone()
    g = torch.Generator().manual_seed(4)
    absent_t, absent_w = b["flags"][..., 0] == 0, b["flags"][..., 1] == 0
    q[..., 0:6] = torch.where(absent_t[..., None], torch.randn(q[..., 0:6].shape, generator=g), q[..., 0:6])
    q[..., 6:20] = torch.where(absent_w[..., None], torch.randn(q[..., 6:20].shape, generator=g), q[..., 6:20])
    assert same(ref, outputs_v1(a, q))


# ---------------------------------------------------------------- no day-u leakage
def test_model_inputs_never_read_targets(real_day):
    days = [{"train": (1, 60, 5), "well": tuple(np.random.default_rng(i).integers(1, 10, 7))} for i in range(40)]
    day = make_calendar({"TeamA-a": days})
    w = build(day, [30, 35], FoldScaler.fit(day, np.datetime64("2021-09-30")))
    b0, x0 = v2_model.batch(w), to_inputs(w)
    w.y_raw[:] = 1e6; w.y_std[:] = -1e6
    assert same(b0, v2_model.batch(w)) and np.array_equal(x0, to_inputs(w))
    assert not any(k.startswith("y_") for k in v2_model.KEYS)


@pytest.mark.parametrize("agg", AGGS)
def test_no_day_u_leakage_end_to_end(agg):
    """Changing day u and every later day (all values) changes no model output, for V2 and the V1 arm, H = 7..28."""
    g = np.random.default_rng(8)
    days = [{"train": tuple(g.integers(1, 9, 3)), "well": tuple(g.integers(1, 10, 7))} for _ in range(45)]
    day = make_calendar({"TeamA-a": days})
    sc = FoldScaler.fit(day, np.datetime64("2021-09-30"))
    m, a = v2(9, aggregation=agg), v1(agg, 9)
    for u in (12, 30, 40):
        day2 = day.copy()
        for v in C.VALUES:
            day2.loc[u:, v] = day2.loc[u:, v] + 2.5
        w1, w2 = build(day, [u], sc), build(day2, [u], sc)
        assert not np.array_equal(w1.y_raw, w2.y_raw)
        for h in (7, 14, 28):
            assert same(outputs_v2(m, v2_model.batch(w1, history=h)), outputs_v2(m, v2_model.batch(w2, history=h)))
            x1, x2 = (torch.as_tensor(to_inputs(w, h)) for w in (w1, w2))
            assert same(outputs_v1(a, x1), outputs_v1(a, x2))


@pytest.mark.parametrize("agg", AGGS)
def test_rows_are_independent_in_eval(agg):
    """No block mixes windows: a row's output does not depend on the other rows of the batch."""
    b, other = random_batch(seed=10), random_batch(seed=11)
    m, a = v2(10, aggregation=agg), v1(agg, 10)
    mix = {k: torch.cat([b[k][:6], other[k][6:]]) for k in b}
    r1, r2 = outputs_v2(m, b), outputs_v2(m, mix)
    for k in r1:
        torch.testing.assert_close(r1[k][:6], r2[k][:6], rtol=0, atol=1e-6)
    x, xm = v1_x(b), v1_x(mix)
    s1, s2 = outputs_v1(a, x), outputs_v1(a, xm)
    for k in s1:
        torch.testing.assert_close(s1[k][:6], s2[k][:6], rtol=0, atol=1e-6)


def test_gru_is_causal_within_the_window():
    torch.manual_seed(12)
    gru = torch.nn.GRU(64, 64, 1, batch_first=True)
    b = random_batch(seed=12)
    valid = ~b["not_yet_seen"]
    s = torch.randn(12, 28, 64)
    H, _ = temporal.run_gru(gru, s, valid)
    s2 = s.clone(); s2[:, 22:] += 5
    H2, _ = temporal.run_gru(gru, s2, valid)
    assert torch.equal(H[:, :22], H2[:, :22]) and not torch.equal(H[:, 22:], H2[:, 22:])


# ---------------------------------------------------------------- EMA target
def test_v2_ema_target_is_unconditioned_wellness_encoder_and_gets_no_gradient():
    m = v2(13)
    sd_t, sd_w = m.target_encoder.state_dict(), m.wellness_encoder.state_dict()
    assert list(sd_t) == list(sd_w) and all(torch.equal(sd_t[k], sd_w[k]) for k in sd_t)
    assert isinstance(m.target_encoder, blocks.ModalityEncoder)          # no FiLM / metadata inside
    y = torch.randn(20, 7)
    t = m.encode_target(y)
    assert torch.equal(t, m.wellness_encoder(y, torch.ones_like(y))) and t.grad_fn is None
    ids = {id(p) for p in m.target_encoder.parameters()}
    assert not ids & {id(p) for p in m.online_parameters()}
    assert all(not p.requires_grad for p in m.target_encoder.parameters())
    # a training step: gradients reach the online wellness encoder, never the target
    m.train()
    b = random_batch(seed=13)
    out = m(b)
    w = torch.ones(len(y[:12]))
    tgt = m.encode_target(torch.randn(12, 7))
    loss = losses.alignment(out["prediction"], tgt, w) + losses.variance_penalty(out["prediction"]) \
        + losses.forecast_mae(out["forecast_std"], torch.randn(12, 7), w)
    loss.backward()
    assert all(p.grad is None for p in m.target_encoder.parameters())
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in m.wellness_encoder.parameters())
    # update rule: theta_t <- 0.99 theta_t + 0.01 theta_online (literal constants)
    with torch.no_grad():
        for p in m.wellness_encoder.parameters():
            p.add_(torch.randn_like(p))
    before = {k: v.clone() for k, v in m.target_encoder.state_dict().items()}
    m.update_ema()
    online = m.wellness_encoder.state_dict()
    for k, v in m.target_encoder.state_dict().items():
        assert torch.equal(v, before[k].clone().mul_(0.99).add_(online[k], alpha=0.01))
    assert m.target_encoder.training is False


def test_v1_ema_target_and_training_step_get_no_gradient():
    a = v1("final", 14)
    model = a.model
    assert all(not p.requires_grad for p in model.target_encoder.parameters())
    assert not {id(p) for p in model.target_encoder.parameters()} & {id(p) for p in a.parameters_to_train()}
    fut = torch.cat([torch.randn(12, 7), torch.ones(12, 7)], 1)
    assert model.encode_target(fut).grad_fn is None
    a.train()
    x = v1_x(random_batch(seed=14))
    recipe.loss_fn(a, x, fut, torch.randn(12, 7), torch.ones(12)).backward()
    assert all(p.grad is None for p in model.target_encoder.parameters())
    with pytest.raises(ValueError):
        model.encode_target(torch.randn(12, 14))                        # incomplete future masks are refused


# ---------------------------------------------------------------- temporal blocks
def test_run_gru_equals_gru_on_the_real_days():
    torch.manual_seed(15)
    gru = torch.nn.GRU(64, 64, 1, batch_first=True)
    b = random_batch(seed=15)
    valid = ~b["not_yet_seen"]
    s = torch.randn(12, 28, 64)
    H, h = temporal.run_gru(gru, s, valid)
    for i in range(12):
        n0 = int((~valid[i]).sum())
        o, hi = gru(s[i:i + 1, n0:])
        torch.testing.assert_close(H[i, n0:], o[0], rtol=0, atol=1e-6)
        torch.testing.assert_close(h[i], hi[-1, 0], rtol=0, atol=1e-6)
        assert torch.all(H[i, :n0] == 0)
    full = torch.ones(12, 28, dtype=torch.bool)
    o, hh = gru(s)
    H2, h2 = temporal.run_gru(gru, s, full)
    assert torch.equal(H2, o) and torch.equal(h2, hh[-1])


def test_window_means_and_contrasts():
    b = random_batch(seed=16)
    valid, observed = ~b["not_yet_seen"], (b["flags"][..., 0] > 0) | (b["flags"][..., 1] > 0)
    Z = torch.randn(12, 28, 64, dtype=torch.float64)
    ms, fr = temporal.WindowMeans.means(Z, valid & observed)
    keep = (valid & observed).numpy()
    for i in range(12):
        for j, s in enumerate(temporal.SCALES):
            sel = np.flatnonzero(keep[i, 28 - s:]) + 28 - s
            exp = Z[i, sel].mean(0) if len(sel) else torch.zeros(64, dtype=Z.dtype)
            torch.testing.assert_close(ms[j][i], exp)
            assert float(fr[j][i]) == len(sel) / s
    mod = temporal.WindowMeans().double()
    with torch.no_grad():
        mod.proj.weight.copy_(torch.randn_like(mod.proj.weight))
    H, h_last = torch.randn(12, 28, 64, dtype=torch.float64), torch.randn(12, 64, dtype=torch.float64)
    long = ms[-1]
    feats = torch.cat([long] + [m - long for m in ms[:-1]] + fr, -1)
    torch.testing.assert_close(mod(h_last, H, Z, valid, observed), h_last + mod.proj(feats))
    # Z at NYS or unobserved days never matters
    Z2 = torch.where(torch.as_tensor(keep)[..., None], Z, Z + 100)
    torch.testing.assert_close(mod(h_last, H, Z2, valid, observed), mod(h_last, H, Z, valid, observed), rtol=0, atol=0)


def test_attention_starts_uniform_over_valid_days_including_missing_days():
    att = temporal.MultiScaleAttention().double()
    with torch.no_grad():
        att.proj.weight.copy_(torch.eye(64).repeat(1, 4))              # context = h_last + sum of the 4 pools
    b = random_batch(seed=17)
    valid = ~b["not_yet_seen"]
    observed = torch.zeros_like(valid)                                 # observed must not matter
    H, h_last = torch.randn(12, 28, 64, dtype=torch.float64), torch.zeros(12, 64, dtype=torch.float64)
    ctx = att(h_last, H, H, valid, observed)
    for i in range(12):
        exp = sum(H[i, 28 - s:][valid[i, 28 - s:]].mean(0) for s in temporal.SCALES)
        torch.testing.assert_close(ctx[i], exp)


# ---------------------------------------------------------------- parameter counts from configs
def _lin(i, o):
    return i * o + o


def expected_v2(aggregation="attention", decoder="gated", film=True, gate=True):
    feat = 8 + 8 + 8 * 8 + 8 + 8                                         # 1->8, 8->8, missing token
    enc = lambda F: F * feat + _lin(9 * F, 32) + _lin(32, 64)  # noqa: E731
    n = 2 * 64 + 16 + 2
    parts = {"training_encoder": enc(3), "wellness_encoder": enc(7),
             "metadata_encoder": 2 * _lin(1, 4) + _lin(12, 16),
             "film": 2 * _lin(16, 128) if film else 0,
             "fusion": (_lin(n, 16) + _lin(16, 2) if gate else 0) + _lin(n, 64) + _lin(64, 64),
             "gru": 3 * (64 * 64 + 64 * 64 + 64 + 64),
             "aggregation": {"final": 0, "attention": _lin(64, 16) + 4 * 16 + _lin(256, 64), "means": _lin(260, 64)}[aggregation],
             "predictor": _lin(64, 64) + _lin(64, 128) + _lin(128, 64),
             "decoder": _lin(64, 32) + _lin(32, 7) + (7 if decoder == "gated" else 0)}
    return parts


CONFIGS = [dict(), dict(decoder="plain"), dict(aggregation="means"), dict(aggregation="final"), dict(film=False), dict(gate=False)]
PINNED = [94224, 94217, 93376, 76672, 89872, 91838]                    # v2/models/README.md


@pytest.mark.parametrize("cfg,pinned", list(zip(CONFIGS, PINNED)))
def test_v2_parameter_counts_recomputed_from_config(cfg, pinned):
    got = v2_model.parameter_counts(**cfg)
    exp = expected_v2(**cfg)
    assert got["parts"] == exp and got["online_trainable"] == sum(exp.values()) == pinned
    assert got["ema_target_stored"] == exp["wellness_encoder"] == 4832
    assert got["total_stored"] == pinned + 4832


def test_v2_plain_decoder_matches_the_spec_total():
    """The spec's 94,217 is the plain-decoder configuration; the gated default adds the 7 alpha parameters."""
    assert v2_model.parameter_counts(decoder="plain")["online_trainable"] == 94217
    assert v2_model.parameter_counts()["online_trainable"] - 94217 == 7


@pytest.mark.parametrize("agg,pinned", [("final", 73351), ("attention", 90903), ("means", 90055), ("means+attention", 107607)])
def test_v1_arm_parameter_counts_recomputed_from_config(agg, pinned):
    ln = 2 * 64
    reg = sum(_lin(n, 32) + 2 * 32 + _lin(32, 64) for n in (6, 14)) + 2 * 64
    fus = 64 + _lin(6, 64) + ln + 64 + ln + (3 * 64 * 64 + 3 * 64 + _lin(64, 64)) + ln + _lin(64, 128) + _lin(128, 64) + ln
    exp = {"registry": reg, "fusion": fus, "gru": 3 * (2 * 64 * 64 + 2 * 64), "predictor": _lin(64, 64) + ln + _lin(64, 64),
           "aux_head": _lin(64, 7), "baseline": 0,
           "aggregation": {"final": 0, "attention": _lin(64, 16) + 64 + _lin(256, 64), "means": _lin(260, 64),
                           "means+attention": _lin(64, 16) + 64 + _lin(256, 64) + _lin(260, 64)}[agg]}
    got = v1_front.parameter_counts(agg)
    assert got["parts"] == exp and got["online_trainable"] == pinned
    assert got["ema_target_stored"] == _lin(14, 32) + 64 + _lin(32, 64) == 2656
