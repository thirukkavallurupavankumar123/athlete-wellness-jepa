"""V3 unit tests (synthetic data only; nothing is scored): parameter counts, identity / zero initialisations, masking and
missing tokens, not-yet-seen positions, no day-u leakage, EMA target without gradients, decoder starting at b, the
objective's weights, and the training / selection mechanics."""
import math

import numpy as np
import pytest
import torch

from v2.data import calendar as C
from v2.data.normalize import FoldScaler
from v2.data.windows import build
from v2.models import losses, temporal
from v2.tests.conftest import make_calendar
from v2.tests.test_models_blocks import _perturb_masked, _perturb_nys, clone, random_batch, same
from v3 import model as M
from v3 import train as TR


@pytest.fixture(scope="module", autouse=True)
def determinism():
    TR.set_determinism()


def fresh(seed=0):
    return M.build_model(seed).eval()


def out(m, b):
    with torch.no_grad():
        return m(b)


# ---------------------------------------------------------------- configuration and parameter counts
def test_configuration_is_the_spec_model():
    m = fresh()
    assert type(m.aggregation).__name__ == "MultiScaleAttention" and m.aggregation.scales == (3, 7, 14, 28)
    assert type(m.decoder).__name__ == "PlainResidualDecoder" and m.film and m.fusion.use_gate
    assert [l.in_features for l in m.fusion.gate if hasattr(l, "in_features")] == [146, 16]
    assert [l.out_features for l in m.fusion.gate if hasattr(l, "out_features")] == [16, 2]
    assert [(l.in_features, l.out_features) for l in m.fusion.interaction if hasattr(l, "in_features")] == [(146, 64), (64, 64)]
    assert [(l.in_features, l.out_features) for l in m.training_encoder.mlp if hasattr(l, "in_features")] == [(27, 32), (32, 64)]
    assert [(l.in_features, l.out_features) for l in m.wellness_encoder.mlp if hasattr(l, "in_features")] == [(63, 32), (32, 64)]
    assert (m.metadata.proj.in_features, m.metadata.proj.out_features) == (12, 16)
    assert (m.film_training.lin.in_features, m.film_training.lin.out_features) == (16, 128)
    assert (m.predictor.base.in_features, m.predictor.base.out_features) == (64, 64)
    assert [(l.in_features, l.out_features) for l in m.predictor.correction if hasattr(l, "in_features")] == [(64, 128), (128, 64)]
    assert [(l.in_features, l.out_features) for l in m.decoder.mlp if hasattr(l, "in_features")] == [(64, 32), (32, 7)]
    assert (m.gru.input_size, m.gru.hidden_size, m.gru.num_layers) == (64, 64, 1)


def test_parameter_counts_match_the_spec():
    c = M.parameter_counts()
    assert c["online_trainable"] == M.SPEC_ONLINE == 94217
    assert c["ema_target_stored"] == M.SPEC_EMA == 4832
    m = fresh()
    assert sum(p.numel() for p in m.online_parameters()) == 94217
    assert sum(p.numel() for p in m.target_encoder.parameters()) == 4832


# ---------------------------------------------------------------- initialisation
def test_film_heads_start_at_identity():
    m = fresh(1)
    for film in (m.film_training, m.film_wellness):
        assert torch.equal(film.lin.weight, torch.zeros(128, 16))
        assert torch.equal(film.lin.bias, torch.cat([torch.ones(64), torch.zeros(64)]))
        z, c = torch.randn(5, 64), torch.randn(5, 16)
        assert torch.equal(film(z, c), z)


def test_fusion_gates_start_at_one():
    m = fresh(2)
    assert torch.equal(m.fusion.gate[2].weight, torch.zeros(2, 16)) and torch.equal(m.fusion.gate[2].bias, torch.zeros(2))
    h = torch.randn(6, 64)
    g = m.fusion.gates(h, h, torch.randn(6, 16), torch.ones(6, 1), torch.ones(6, 1))
    assert torch.equal(g, torch.ones(6, 2))


def test_attention_starts_uniform_and_context_equals_final_state():
    m = fresh(3)
    agg = m.aggregation
    assert torch.equal(agg.queries, torch.zeros(4, 16))
    assert torch.equal(agg.proj.weight, torch.zeros(64, 256)) and torch.equal(agg.proj.bias, torch.zeros(64))
    b = random_batch(seed=3)
    with torch.no_grad():
        Z = m.daily(b)
        H, h_last = temporal.run_gru(m.gru, Z, ~b["not_yet_seen"])
        assert torch.equal(out(m, b)["context"], h_last)
        agg.record = []
        m(b)
        w = agg.record[0]
        agg.record = None
    valid = ~b["not_yet_seen"]
    for i, s in enumerate((3, 7, 14, 28)):
        sl = valid.clone(); sl[:, :28 - s] = False
        expect = sl.float() / sl.float().sum(1, keepdim=True)
        torch.testing.assert_close(w[:, i], expect, rtol=0, atol=1e-6)


def test_decoder_is_zero_initialised_and_forecast_starts_at_b():
    m = fresh(4)
    assert torch.equal(m.decoder.mlp[2].weight, torch.zeros(7, 32)) and torch.equal(m.decoder.mlp[2].bias, torch.zeros(7))
    b = random_batch(seed=4)
    assert torch.equal(out(m, b)["forecast_std"], b["baseline_std"])
    assert np.array_equal(M.predict_std(m, b), b["baseline_std"].numpy().astype(float))


def test_build_model_is_deterministic_per_seed():
    a, b = M.build_model(7).state_dict(), M.build_model(7).state_dict()
    assert all(torch.equal(a[k], b[k]) for k in a)
    c = M.build_model(8).state_dict()
    assert not all(torch.equal(a[k], c[k]) for k in a)


# ---------------------------------------------------------------- masking, missing tokens, not-yet-seen
def test_masked_values_act_only_through_missing_tokens():
    m = fresh(5)
    b = random_batch(seed=5)
    ref = out(m, b)
    assert same(ref, out(m, _perturb_masked(b, 1)))
    # a missing feature is the learned token: the encoder output equals the token path for any value
    fb = m.wellness_encoder.features
    v, mask = torch.randn(3, 7), torch.zeros(3, 7, dtype=torch.bool)
    e = fb(v, mask).view(3, 7, 9)
    assert torch.equal(e[..., :8], fb.missing.expand(3, 7, 8)) and torch.equal(e[..., 8], torch.zeros(3, 7))


def test_absent_modality_is_hard_masked_after_film():
    m = fresh(6)
    with torch.no_grad():                         # move FiLM off identity so the shift would leak if not masked
        m.film_training.lin.bias.add_(torch.randn(128))
        m.film_wellness.lin.bias.add_(torch.randn(128))
    b = random_batch(seed=6)
    ref = out(m, b)
    p = clone(b)
    absent = p["flags"][..., 0] == 0
    p["train_val"] = torch.where(absent[..., None], torch.randn(p["train_val"].shape) * 3, p["train_val"])
    p["train_mask"] = torch.where(absent[..., None], torch.zeros_like(p["train_mask"]), p["train_mask"])
    # values of an absent modality are masked anyway; the encoder output is multiplied by a = 0 after FiLM
    assert same(ref, out(m, p))


def test_not_yet_seen_positions_never_reach_the_output():
    m = fresh(7)
    b = random_batch(seed=7)
    ref = out(m, b)
    assert same(ref, out(m, _perturb_nys(b, 2)))
    q = clone(b); q["well_mask"][:, -1, 0] = ~q["well_mask"][:, -1, 0]
    assert not torch.equal(ref["prediction"], out(m, q)["prediction"])


def test_day_u_minus_1_cannot_be_not_yet_seen():
    m = fresh(8)
    b = random_batch(seed=8)
    b["not_yet_seen"][0, :] = True
    with pytest.raises(ValueError):
        m(b)


# ---------------------------------------------------------------- no day-u leakage
def _calendar(seed=9, n=45):
    g = np.random.default_rng(seed)
    days = [{"train": tuple(g.integers(1, 9, 3)), "well": tuple(g.integers(1, 10, 7))} for _ in range(n)]
    return make_calendar({"TeamA-a": days})


def test_no_day_u_leakage_end_to_end():
    day = _calendar()
    sc = FoldScaler.fit(day, np.datetime64("2021-09-30"))
    m = fresh(9)
    for u in (12, 30, 40):
        day2 = day.copy()
        for v in C.VALUES:
            day2.loc[u:, v] = day2.loc[u:, v] + 2.5
        w1, w2 = build(day, [u], sc), build(day2, [u], sc)
        assert not np.array_equal(w1.y_raw, w2.y_raw)
        assert same(out(m, M.to_batch(w1)), out(m, M.to_batch(w2)))
        w3 = build(day, [u], sc)
        w3.y_raw[:] = 1e6; w3.y_std[:] = -1e6
        assert same(out(m, M.to_batch(w1)), out(m, M.to_batch(w3)))


def test_history_is_28_days_with_all_hidden_states():
    day = _calendar(10, 60)
    w = build(day, [40, 50], FoldScaler.fit(day, np.datetime64("2021-09-30")))
    b = M.to_batch(w)
    assert b["well_val"].shape == (2, 28, 7) and b["train_val"].shape == (2, 28, 3)
    m = fresh(10)
    with torch.no_grad():
        H, _ = temporal.run_gru(m.gru, m.daily(b), ~b["not_yet_seen"])
    assert H.shape == (2, 28, 64)


# ---------------------------------------------------------------- EMA target and objective
def test_ema_target_gets_no_gradient_and_follows_the_update_rule():
    m = M.build_model(11)
    m.train()
    b = random_batch(seed=11)
    y = torch.randn(12, 7)
    w = torch.ones(12)
    loss, parts = TR.loss_terms(m, b, y, w)
    loss.backward()
    assert all(p.grad is None and not p.requires_grad for p in m.target_encoder.parameters())
    assert not {id(p) for p in m.target_encoder.parameters()} & {id(p) for p in m.online_parameters()}
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in m.wellness_encoder.parameters())
    before = {k: v.clone() for k, v in m.target_encoder.state_dict().items()}
    with torch.no_grad():
        for p in m.wellness_encoder.parameters():
            p.add_(torch.randn_like(p))
    m.update_ema()
    on = m.wellness_encoder.state_dict()
    for k, v in m.target_encoder.state_dict().items():
        assert torch.equal(v, before[k].clone().mul_(0.99).add_(on[k], alpha=0.01))


def test_objective_weights_and_terms():
    m = M.build_model(12)
    m.train()
    b, y = random_batch(seed=12), torch.randn(12, 7)
    w = torch.rand(12) + .5
    torch.manual_seed(0)
    total, p = TR.loss_terms(m, b, y, w)
    o = m(b)
    ones = torch.ones_like(y)
    f = losses.forecast_mae(o["forecast_std"], y, w)
    a = losses.alignment(o["prediction"], m.encode_target(y, ones), w)
    pv, fv = losses.variance_penalty(o["prediction"]), losses.variance_penalty(m.wellness_encoder(y, ones))
    for k, v in (("forecast_mae", f), ("alignment", a), ("prediction_variance", pv), ("online_future_variance", fv)):
        torch.testing.assert_close(p[k], v, rtol=0, atol=1e-7)
    torch.testing.assert_close(total, 1.0 * f + 0.1 * a + 1.0 * (pv + fv), rtol=0, atol=1e-7)
    assert (TR.W_FORECAST, TR.W_ALIGN, TR.W_VAR) == (1.0, 0.1, 1.0)
    # V1 variance formulation: threshold 0.5 / sqrt(64) on L2-normalised latents; a collapsed batch is penalised fully
    collapsed = torch.ones(10, 64)
    assert math.isclose(float(losses.variance_penalty(collapsed)), 0.5 / 8 - math.sqrt(1e-4), rel_tol=1e-6)


def test_training_settings():
    assert (TR.LR, TR.WD, TR.BATCH, TR.CLIP, TR.MAX_EPOCHS, TR.PATIENCE, TR.MIN_DELTA) == (1e-3, 1e-4, 64, 1.0, 60, 10, 1e-4)


# ---------------------------------------------------------------- training mechanics (tiny synthetic fold)
def _tiny():
    g = np.random.default_rng(13)
    spec = {f"TeamA-{i}": [{"train": tuple(g.integers(1, 9, 3)), "well": tuple(g.integers(1, 6, 7))} for _ in range(70)] for i in range(4)}
    day = make_calendar(spec)
    sc = FoldScaler.fit(day, np.datetime64("2021-09-30"))
    rows = np.flatnonzero(day["pos"].to_numpy() >= 10)
    return build(day, rows, sc), sc


def test_training_is_deterministic_and_restores_the_best_epoch():
    from v2.stage_ri import frame as F
    ws, sc = _tiny()
    fit, val = ws.subset(np.arange(len(ws)) < 180), ws.subset(np.arange(len(ws)) >= 200)
    grids = F.answer_grids(ws.y_raw)
    logs = []
    m1, i1 = TR.train(0, fit, sc, 4, monitor=(val, grids), log=logs.append)
    m2, i2 = TR.train(0, fit, sc, 4, monitor=(val, grids), log=lambda *a: None)
    s1, s2 = m1.state_dict(), m2.state_dict()
    assert all(torch.equal(s1[k], s2[k]) for k in s1) and i1["history"] == i2["history"]
    scores = [r["inner_rounded_mae"] for r in i1["history"]]
    assert i1["inner_rounded_mae"] == min(scores) and scores[i1["best_epoch"] - 1] == min(scores)
    assert TR.inner_rounded_mae(m1, M.to_batch(val), val, sc, grids) == i1["inner_rounded_mae"]
    assert set(i1["history"][0]["components"]) == {"forecast_mae", "alignment", "prediction_variance", "online_future_variance"}


def test_patience_stops_training(monkeypatch):
    from v2.stage_ri import frame as F
    ws, sc = _tiny()
    fit, val = ws.subset(np.arange(len(ws)) < 180), ws.subset(np.arange(len(ws)) >= 200)
    seq = iter([0.5, 0.4, 0.39995, 0.41, 0.42] + [0.5] * 20)
    monkeypatch.setattr(TR, "inner_rounded_mae", lambda *a: next(seq))
    monkeypatch.setattr(TR, "PATIENCE", 3)
    _, info = TR.train(0, fit, sc, 20, monitor=(val, F.answer_grids(ws.y_raw)), log=lambda *a: None)
    assert info["best_epoch"] == 2 and info["epochs_run"] == 5          # 0.39995 is not an improvement > 1e-4


def test_inspect_summaries_at_init():
    m = fresh(14)
    b = random_batch(seed=14)
    r = M.inspect(m, b)
    assert r["gt_mean"] == 1.0 and r["gw_mean"] == 1.0 and r["film_t_scale_mean"] == 0.0 and r["film_w_shift_mean"] == 0.0
    assert r["decoder_correction_per_target"] == [0.0] * 7
    assert [len(r["attention_by_lag"][s]) for s in ("3", "7", "14", "28")] == [3, 7, 14, 28]
    assert same(out(m, b), out(fresh(14), b)) and m.aggregation.record is None
