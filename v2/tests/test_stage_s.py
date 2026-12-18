"""Stage S (protocol v2/protocols/S.md): the spec front end SpecArm. Identity / zero at init, frozen-at-identity
equivalence, masking and not-yet-seen invariances, missing tokens, EMA target, parameter counts, input layout,
default-path transparency, a reduced-fold run, the selection rule and the runner's analysis path on stand-in fits."""
import json

import numpy as np
import pytest
import torch

from confirmation import metric
from v2.models import blocks, recipe, spec_front
from v2.models.spec_front import SpecArm, spec_inputs
from v2.stage_ri import run_ri
from v2.stage_s import run_s
from v2.stage_t import run_t

from .test_models_blocks import random_batch
from .test_stage_d import small  # noqa: F401  (reduced 2020-Q4 fold fixture)

QUIET = lambda *a: None  # noqa: E731


@pytest.fixture(scope="module", autouse=True)
def determinism():
    recipe.set_determinism()


def x_of(b):
    """random_batch dict -> the spec_inputs layout [B,T,27] (gap_log unbounded)."""
    f = lambda k: b[k].float()  # noqa: E731
    return torch.cat([f("train_val"), f("train_mask"), f("well_val"), f("well_mask"), f("flags"), f("gap_log"),
                      f("not_yet_seen")[..., None]], -1)


def batch(n=24, seed=0):
    x = x_of(random_batch(n, 14, seed=seed, nys_max=8))
    g = torch.Generator().manual_seed(seed)
    fut = torch.cat([torch.randn(n, 7, generator=g), torch.ones(n, 7)], 1)
    return x, fut, torch.randn(n, 7, generator=g), torch.rand(n, generator=g) + .5


def arm(seed=0, **kw):
    torch.manual_seed(seed)
    return SpecArm(**kw)


def out(a, x):
    a.eval()
    with torch.no_grad():
        return a(x)


# ---------------------------------------------------------------- identity / zero at init
def test_film_identity_gate_one_and_target_copy_at_init():
    a = arm().eval()
    x, *_ = batch()
    m = a.model
    b, valid = m.split(x)
    with torch.no_grad():
        c = m.metadata(b["flags"], b["gap_log"])
        for enc, film, v, k in ((m.training_encoder, m.film_training, "train_val", "train_mask"),
                                (m.wellness_encoder, m.film_wellness, "well_val", "well_mask")):
            z = enc(b[v], b[k])
            assert torch.equal(film(z, c), z)
        rec = {}
        a(x, rec)
    assert torch.all(rec["gates"] == 1)
    t = m.target_encoder.state_dict()
    assert all(torch.equal(t[k], v) for k, v in m.wellness_encoder.state_dict().items())
    assert all(not p.requires_grad for p in m.target_encoder.parameters())
    assert not {id(p) for p in a.parameters_to_train()} & {id(p) for p in m.target_encoder.parameters()}


def test_frozen_at_identity_trains_like_the_ablated_model():
    """S1 with FiLM and the gate frozen at init == S1 without FiLM and gate (shared weights copied), bit for bit."""
    full, abl = arm(1), arm(2, film=False, gate=False)
    sd = full.state_dict()
    missing = abl.load_state_dict({k: v for k, v in sd.items() if k in abl.state_dict()}, strict=True)
    assert not missing.missing_keys
    for mod in (full.model.film_training, full.model.film_wellness, full.model.fusion.gate):
        mod.requires_grad_(False)
    x, fut, y, w = batch(64, 3)
    for a in (full, abl):
        a.train()
    opts = [torch.optim.AdamW(a.parameters_to_train(), lr=1e-3, weight_decay=1e-4) for a in (full, abl)]
    for step in range(4):
        rows = torch.arange(step * 16, step * 16 + 16)
        for a, opt in zip((full, abl), opts):
            torch.manual_seed(100 + step)          # same dropout stream (predictor)
            opt.zero_grad(set_to_none=True)
            l = recipe.loss_fn(a, x[rows], fut[rows], y[rows], w[rows])
            l.backward()
            torch.nn.utils.clip_grad_norm_(a.parameters_to_train(), 1.0)
            opt.step()
            a.model.update_ema()
    fs, ab = full.state_dict(), abl.state_dict()
    assert all(torch.equal(fs[k], ab[k]) for k in ab)
    assert torch.equal(out(full, x)["prediction"], out(abl, x)["prediction"])


# ---------------------------------------------------------------- invariances and missing tokens
def test_masked_values_nys_days_and_unseen_gaps_do_not_matter():
    a = arm(4)
    b = random_batch(16, 14, seed=7, nys_max=8)
    x = x_of(b)
    ref = out(a, x)
    x2 = x.clone()
    g = torch.Generator().manual_seed(1)
    noise = torch.randn(x.shape, generator=g)
    tv, tm, wv, wm = slice(0, 3), slice(3, 6), slice(6, 13), slice(13, 20)
    x2[..., tv] = torch.where(x[..., tm] > .5, x[..., tv], noise[..., tv])          # values at masked positions
    x2[..., wv] = torch.where(x[..., wm] > .5, x[..., wv], noise[..., wv])
    for k, flag in ((24, 22), (25, 23)):                                            # gaps of unseen modalities
        x2[..., k] = torch.where(x[..., flag] > .5, x[..., k], noise[..., k].abs())
    nys = x[..., 26] > .5                                                           # everything on NYS days except the flag
    x2[..., :26] = torch.where(nys[..., None], noise[..., :26].abs().round().clamp(max=1), x2[..., :26])
    for k, v in out(a, x2).items():
        assert torch.allclose(v, ref[k], atol=1e-6, rtol=0), k


def test_missing_feature_uses_its_token():
    a = arm(5)
    x = x_of(random_batch(16, 14, seed=8, nys_max=0))
    x[:, -1, 13] = 0.; x[:, -1, 6] = 0.                                             # wellness feature 0 missing on u-1
    x[:, -1, 21] = 1.
    ref = out(a, x)["prediction"]
    with torch.no_grad():
        a.model.wellness_encoder.features.missing[0] += 1.
    assert not torch.allclose(out(a, x)["prediction"], ref)
    x[..., 14] = 1.                                                                 # feature 1 observed on every day
    ref1 = out(a, x)["prediction"]
    with torch.no_grad():
        a.model.wellness_encoder.features.missing[1] += 1.
    assert torch.equal(out(a, x)["prediction"], ref1)                               # its token is never used


def test_target_encoder_gets_no_gradient_and_ema_moves():
    a = arm(6); a.train()
    x, fut, y, w = batch()
    l = recipe.loss_fn(a, x, fut, y, w)
    l.backward()
    assert all(p.grad is None for p in a.model.target_encoder.parameters())
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in a.model.film_training.parameters())
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in a.model.fusion.gate.parameters())
    torch.optim.SGD(a.parameters_to_train(), lr=.1).step()
    before = {k: v.clone() for k, v in a.model.target_encoder.state_dict().items()}
    online = a.model.wellness_encoder.state_dict()
    a.model.update_ema()
    after = a.model.target_encoder.state_dict()
    assert all(torch.allclose(after[k], .99 * before[k] + .01 * online[k]) for k in before)


# ---------------------------------------------------------------- counts, layout, options
def test_parameter_counts_by_hand():
    fb = lambda F_: F_ * (8 + 8 + 64 + 8 + 8)  # noqa: E731   1->8, 8->8, missing token
    enc = lambda F_: fb(F_) + (9 * F_ * 32 + 32) + (32 * 64 + 64)  # noqa: E731
    film = 2 * (16 * 128 + 128)
    fusion = (146 * 16 + 16) + (16 * 2 + 2) + (146 * 64 + 64) + (64 * 64 + 64)
    gru = 3 * (64 * 64 + 64 * 64 + 64 + 64)
    pred = (64 * 64 + 64) + 2 * 64 + (64 * 64 + 64)
    total = enc(3) + enc(7) + 224 + film + fusion + gru + pred + (64 * 7 + 7)
    c = spec_front.parameter_counts()
    assert c["online_trainable"] == total == 62521 and c["ema_target_stored"] == enc(7) == 4832
    assert spec_front.parameter_counts(False, False)["online_trainable"] == total - film - (146 * 16 + 16 + 16 * 2 + 2)


def test_spec_inputs_layout(small):  # noqa: F811
    w = small.train.last(14)
    x = spec_inputs(small.train, 14)
    assert x.shape == (len(w.train_val), 14, 27) and x.dtype == np.float32
    for sl, k in ((slice(0, 3), "train_val"), (slice(3, 6), "train_mask"), (slice(6, 13), "well_val"), (slice(13, 20), "well_mask"),
                  (slice(20, 24), "flags"), (slice(24, 26), "gap_log")):
        assert np.array_equal(x[..., sl], np.asarray(getattr(w, k), np.float32)), k
    assert np.array_equal(x[..., 26], w.not_yet_seen.astype(np.float32))
    assert np.all(x[..., 0:3][x[..., 3:6] == 0] == 0) and np.all(x[..., 6:13][x[..., 13:20] == 0] == 0)


def test_bad_options_rejected():
    z = (np.zeros((4, 14, 27)), np.zeros((4, 14)), np.zeros((4, 7)), np.array(["a"] * 4))
    with pytest.raises(ValueError):
        recipe.train_encoder(0, *z, front="other")
    with pytest.raises(ValueError):
        recipe.train_encoder(0, *z, front="spec", aggregation="attention")


def test_default_path_unchanged_and_spec_runs_on_reduced_fold(small):  # noqa: F811
    p0, m0 = recipe.fit_v1_final(small, 14, seed=0, max_epochs=5, log=QUIET, in_sample=True)
    p1, m1 = recipe.fit_v1_final(small, 14, seed=0, max_epochs=5, log=QUIET, in_sample=True, front="v1")
    assert np.array_equal(p0, p1) and m0 == m1 and "front" not in m0
    got = {}
    p, m = recipe.fit_v1_final(small, 14, seed=0, max_epochs=5, log=QUIET, in_sample=True, front="spec",
                               inner_hook=lambda pi: got.setdefault("p", pi),
                               inspect=lambda a, x: {"block_usage": spec_front.block_usage(a, x)})
    p2, m2 = recipe.fit_v1_final(small, 14, seed=0, max_epochs=5, log=QUIET, in_sample=True, front="spec")
    assert np.array_equal(p, p2) and np.isfinite(p).all() and m["front"] == "spec"
    tr = small.train
    sd = np.asarray(small.scaler.wellness_scale, float)
    assert metric.score(tr.y_raw[small.inner_slice], got["p"], tr.athlete_id.astype(str)[small.inner_slice], sd) == m["inner_score"]
    bu = m["inspect"]["block_usage"]
    assert set(bu) >= {"gt_mean", "gw_mean", "film_t_scale_mean", "film_w_shift_mean", "missing_token_share_wellness"}
    assert all(np.isfinite(v) for v in bu.values())


# ---------------------------------------------------------------- runner
@pytest.mark.parametrize("inner,star,confirm", [
    ({"S0": .467, "S1": .4655}, "S0", None),
    ({"S0": .467, "S1": .4650}, "S1", "S1 - V2-INC"),
    ({"S0": .467, "S1": .470}, "S0", None),
])
def test_decide(inner, star, confirm):
    got, steps, gain, outcome, conf = run_s.decide(inner)
    assert got == star and conf == confirm and outcome.startswith("null") == (confirm is None)


@pytest.mark.skipif(not (run_ri.WORK / "readouts" / "2021-Q3" / "D0_seed2.npz").exists(), reason="stage-RI re-runs not present")
def test_analysis_on_stand_in_fits(tmp_path):
    """Stand-in S1 = copy of V2-INC -> S* = S0, null; reused scores reproduce RI; S1 - V2-INC exactly 0; no ids."""
    for q in run_t.QUARTERS:
        for s in run_t.SEEDS:
            jp, npz = run_t.fit_paths(run_t.WORK, q, 14, s)
            meta = json.loads(jp.read_text())
            meta["inspect"] = {"block_usage": {"gt_mean": 1.0, "gw_mean": 1.0}}
            with np.load(npz) as z:
                p, w = z["prediction"], z["window_id"]
            inner = run_ri.load_rerun(run_ri.WORK, q, "D0", s)[1]
            j2, n2 = run_s.fit_paths(tmp_path, q, "S1", s)
            j2.parent.mkdir(parents=True, exist_ok=True)
            np.savez(n2, prediction=p, window_id=w, inner_prediction=inner)
            j2.write_text(json.dumps(meta))
    pre = {"S0_retrained_vs_T14_2020Q4_s0": {"predictions_identical": True, "max_abs_prediction_diff": 0., "fields_identical": {"x": True}},
           "S1_identity_at_init_2020Q4_s0": {"windows": 1, "film_identity_exact": True, "gates_exactly_one": True,
                                             "target_equals_online": True, "passed": True}, "passed": True}
    res = run_s.analyse(0, pre, tmp_path)
    assert res["selection"]["s_star"] == "S0" and res["confirmatory_contrast"] is None and res["incumbent_after_stage_S"] == "V2-INC"
    assert res["combined"]["S1 - V2-INC [primary]"]["mean_delta"] == 0.0
    assert res["configurations"]["cumulative_v2"] == 14
    assert all(c["label"] == "descriptive" for c in res["combined"].values())
    text = json.dumps(res) + run_s.report(res)
    assert "TeamA-" not in text and "TeamB-" not in text
