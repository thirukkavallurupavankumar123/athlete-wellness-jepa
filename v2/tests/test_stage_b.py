"""Stage B: personal-baseline arms (model), frozen-at-zero equivalence, masking/leakage, diagnostics and the runner's
analysis path on stand-in fits (no stage-B scoring)."""
import dataclasses
import json

import numpy as np
import pandas as pd
import pytest
import torch

from v2 import data as D
from v2.data import calendar as C
from v2.data.normalize import FoldScaler
from v2.data.windows import build
from v2.models import recipe, v1_front
from v2.models.v1_front import V1FinalArm, to_inputs
from v2.stage_b import run_b
from v2.stage_t import run_t
from v2.stage_t import stats as S

from .conftest import make_calendar
from .test_models_blocks import random_batch, same, v1_x

QUIET = lambda *a: None  # noqa: E731
MODES = ("window", "daily")


@pytest.fixture(scope="module", autouse=True)
def determinism():
    recipe.set_determinism()


def b_x(b, mode, seed=0):
    """Random but consistent stage-B input: V1 channels + window statistics (broadcast) or deviations (0 where missing/NYS)."""
    g = np.random.default_rng(seed)
    x = v1_x(b)
    B, T = x.shape[:2]
    if mode == "window":
        stats = torch.as_tensor(np.c_[g.normal(size=(B, 10)), g.uniform(.25, 2, (B, 10)), g.integers(0, 29, (B, 10)) / 28], dtype=torch.float32)
        return torch.cat([x, stats[:, None, :].expand(B, T, 30)], -1)
    mask = torch.cat([b["train_mask"], b["well_mask"]], -1)
    dev = torch.where(mask, torch.as_tensor(g.normal(0, 3, (B, T, 10)), dtype=torch.float32), torch.zeros(B, T, 10))
    return torch.cat([x, dev], -1)


def arm(mode, seed=0, **kw):
    torch.manual_seed(seed)
    return V1FinalArm("final", baseline=mode, **kw).eval()


def out(a, x):
    with torch.no_grad():
        return a(x)


def randomise(a, seed=1):
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in a.pb_proj.parameters():
            p.copy_(torch.randn(p.shape, generator=g) * .3)
    return a


# ---------------------------------------------------------------- construction
@pytest.mark.parametrize("mode,new,total", [("window", 1984, 75335), ("daily", 640, 73991)])
def test_parameter_counts(mode, new, total):
    c = v1_front.parameter_counts("final", mode)
    assert c["parts"]["baseline"] == new and c["online_trainable"] == total
    assert c["ema_target_stored"] == 2656
    assert arm("daily").pb_proj.bias is None


@pytest.mark.parametrize("mode", MODES)
def test_v1_parts_ema_target_and_rng_unchanged(mode):
    s0, s1 = arm(None, 3).state_dict(), arm(mode, 3).state_dict()
    assert set(s1) - set(s0) == {k for k in s1 if k.startswith("pb_proj.")}
    assert all(torch.equal(s0[k], s1[k]) for k in s0)                    # V1 parts and EMA target identical
    draws = []
    for m in (None, mode):
        torch.manual_seed(11); V1FinalArm("final", baseline=m); draws.append(torch.rand(4))
    assert torch.equal(*draws)                                            # dropout stream unchanged (B3 rule)
    assert all(not p.requires_grad for p in arm(mode).model.target_encoder.parameters())


@pytest.mark.parametrize("mode", MODES)
def test_identity_at_initialisation(mode):
    b = random_batch(seed=4)
    x = b_x(b, mode)
    assert same(out(arm(None, 4), v1_x(b)), out(arm(mode, 4), x))


def test_input_width_is_checked():
    b = random_batch(seed=4)
    with pytest.raises(ValueError):
        arm("daily")(v1_x(b))


# ---------------------------------------------------------------- B2: exactly zero on missing / NYS days, clipping
def test_b2_contribution_exactly_zero_on_missing_and_nys_days():
    b = random_batch(seed=5)
    a = randomise(arm("daily", 5))
    x = b_x(b, "daily", 5)
    with torch.no_grad():
        c = a.baseline_daily(x)                                           # [B,T,64]
    empty = ~(b["train_mask"].any(-1) | b["well_mask"].any(-1))           # NYS days and days with no observed feature
    assert empty.any() and b["not_yet_seen"].any()
    assert torch.all(c[empty] == 0) and torch.all(c[b["not_yet_seen"]] == 0)
    # missing features contribute exactly nothing on partially observed days
    W = a.pb_proj.weight.detach()
    mask = torch.cat([b["train_mask"], b["well_mask"]], -1)
    i, t = torch.nonzero(mask.any(-1) & ~mask.all(-1))[0]
    obs = mask[i, t]
    torch.testing.assert_close(c[i, t], W[:, obs] @ x[i, t, 27:37][obs].clamp(-5, 5), rtol=0, atol=1e-6)


def test_b2_clips_deviations_at_5():
    b = random_batch(seed=6)
    a = randomise(arm("daily", 6))
    x = b_x(b, "daily", 6)
    big = x.clone(); big[..., 27:37] = torch.sign(x[..., 27:37]) * 100
    clipped = x.clone(); clipped[..., 27:37] = torch.sign(x[..., 27:37]) * 5
    assert same(out(a, big), out(a, clipped))


@pytest.mark.parametrize("mode", MODES)
def test_nys_positions_do_not_matter(mode):
    b = random_batch(seed=7)
    a = randomise(arm(mode, 7))
    x = b_x(b, mode, 7)
    ref = out(a, x)
    p = x.clone()
    nys = b["not_yet_seen"]
    g = torch.Generator().manual_seed(2)
    noise = torch.randn(p[..., :20].shape, generator=g)
    p[..., :20] = torch.where(nys[..., None], noise, p[..., :20])
    p[..., 20:24] = torch.where(nys[..., None], (torch.rand(p[..., 20:24].shape, generator=g) < .5).float(), p[..., 20:24])
    if mode == "daily":
        p[..., 27:37] = torch.where(nys[..., None], torch.randn(p[..., 27:37].shape, generator=g), p[..., 27:37])
    torch.testing.assert_close(out(a, p), ref, rtol=0, atol=1e-6)


@pytest.mark.parametrize("mode", MODES)
def test_rows_are_independent(mode):
    b, other = random_batch(seed=8), random_batch(seed=9)
    a = randomise(arm(mode, 8))
    x, xo = b_x(b, mode, 8), b_x(other, mode, 9)
    mix = torch.cat([x[:6], xo[6:]])
    r1, r2 = out(a, x), out(a, mix)
    for k in r1:
        torch.testing.assert_close(r1[k][:6], r2[k][:6], rtol=0, atol=1e-6)


# ---------------------------------------------------------------- inputs from WindowSets; no day-u leakage
def _calendar():
    g = np.random.default_rng(8)
    days = [{"train": tuple(g.integers(1, 9, 3)), "well": tuple(g.integers(1, 10, 7))} if g.random() < .8 else {} for _ in range(50)]
    days[-1] = {"well": tuple(g.integers(1, 10, 7))}
    for u in (12, 30, 40, 49):
        days[u] = {"train": (1, 60, 5), "well": tuple(g.integers(1, 10, 7))}
    return make_calendar({"TeamA-a": days})


def test_to_inputs_layout():
    day = _calendar()
    w = build(day, [30, 40], FoldScaler.fit(day, np.datetime64("2021-09-30")))
    x0, xw, xd = to_inputs(w, 14), to_inputs(w, 14, "window"), to_inputs(w, 14, "daily")
    assert np.array_equal(xw[..., :27], x0) and np.array_equal(xd[..., :27], x0)
    assert np.allclose(xw[:, 5, 27:], np.c_[w.pb_mean, w.pb_sd, w.pb_count / 28])
    assert np.array_equal(xd[..., 27:], w.last(14).pb_dev)
    obs = np.concatenate([w.last(14).train_mask, w.last(14).well_mask], -1) > 0
    assert np.all(xd[..., 27:][~obs] == 0)


@pytest.mark.parametrize("mode", MODES)
def test_no_day_u_leakage_end_to_end(mode):
    day = _calendar()
    sc = FoldScaler.fit(day, np.datetime64("2021-09-30"))
    a = randomise(arm(mode, 10))
    for u in (12, 30, 40):
        day2 = day.copy()
        for v in C.VALUES:
            day2.loc[u:, v] = day2.loc[u:, v] + 2.5
        w1, w2 = build(day, [u], sc), build(day2, [u], sc)
        assert not np.array_equal(w1.y_raw, w2.y_raw)
        x1, x2 = (torch.as_tensor(to_inputs(w, 14, mode)) for w in (w1, w2))
        assert torch.equal(x1, x2) and same(out(a, x1), out(a, x2))


# ---------------------------------------------------------------- frozen at zero reproduces B0 (reduced fold)
@pytest.fixture(scope="module")
def small(real_day):
    q4 = D.load_fold(real_day, D.fold("2020-Q4"))
    rng = np.random.default_rng(4)
    keep = np.sort(np.r_[rng.choice(np.flatnonzero(q4.inner_fit), 500, replace=False),
                         np.flatnonzero(q4.inner_slice)[::6], np.flatnonzero(~q4.inner_fit & ~q4.inner_slice)[::6]])
    return dataclasses.replace(q4, train=q4.train.subset(keep), eval=q4.eval.subset(np.arange(0, len(q4.eval), 8)),
                               inner_fit=q4.inner_fit[keep], inner_slice=q4.inner_slice[keep])


@pytest.mark.parametrize("mode", MODES)
def test_frozen_at_zero_reproduces_b0(small, mode):
    p0, m0 = recipe.fit_v1_final(small, 14, seed=0, max_epochs=5, log=QUIET, in_sample=True)
    p1, m1 = recipe.fit_v1_final(small, 14, seed=0, max_epochs=5, log=QUIET, in_sample=True, baseline=mode, freeze_baseline=True)
    assert np.array_equal(p0, p1) and all(m0[k] == m1[k] for k in m0)


# ---------------------------------------------------------------- diagnostics = diagnostics/run_diagnostics.py §4a, §4c
def test_bias_share_and_dispersion_match_v1_diagnostics():
    g = np.random.default_rng(12)
    ids = np.array([f"A{i % 9}" for i in range(400)])
    y, p, sd = g.normal(5, 1.5, (400, 7)), g.normal(5, 1, (400, 7)), np.linspace(.8, 1.6, 7)
    E = (p - y) / sd
    b2, ms, deb = [], [], []
    for a in np.unique(ids):
        e = E[ids == a]; bias = e.mean(0)
        b2.append((bias ** 2).mean()); ms.append((e ** 2).mean()); deb.append(np.abs(e - bias).mean())
    share, d = S.bias_share(y, p, ids, sd)
    assert np.isclose(share, np.mean(b2) / np.mean(ms)) and np.isclose(d, np.mean(deb))
    dis = S.dispersion(y, p, ids)
    demean = lambda v: v - pd.Series(v).groupby(ids).transform("mean").to_numpy()  # noqa: E731
    for i in range(7):
        assert np.isclose(dis[i]["sd_ratio"], p[:, i].std() / y[:, i].std())
        assert np.isclose(dis[i]["within_athlete_sd_ratio"], demean(p[:, i]).std() / demean(y[:, i]).std())
        assert np.isclose(dis[i]["within_athlete_calibration_slope"], np.polyfit(demean(p[:, i]), demean(y[:, i]), 1)[0])


# ---------------------------------------------------------------- runner
@pytest.mark.parametrize("inner,b_star,confirm", [
    ({"B0": .5227, "B1": .5215, "B2": .5212}, "B0", None),          # gains below the margin -> null
    ({"B0": .5227, "B1": .5200, "B2": .5195}, "B1", "B1 - V2-T14"), # B1 accepted; B2 vs B1 +.0005 rejected
    ({"B0": .5227, "B1": .5220, "B2": .5200}, "B2", "B2 - V2-T14"), # B1 rejected; B2 vs B0 +.0027 accepted
    ({"B0": .5227, "B1": .5205, "B2": .5185}, "B2", "B2 - V2-T14"), # chain B0 -> B1 -> B2
])
def test_decide(inner, b_star, confirm):
    got, steps, gain, outcome, conf = run_b.decide(inner)
    assert got == b_star and conf == confirm and len(steps) == 2
    assert outcome.startswith("null") == (confirm is None)


@pytest.mark.skipif(not (run_t.WORK / "fits" / "2021-Q3" / "T14_seed2.npz").exists(), reason="stage-T fit caches not present")
def test_checks_and_analysis_on_stand_in_fits(tmp_path, monkeypatch):
    """Stand-ins = copies of the cached stage-T T-14 fits: checks pass, B* = B0 -> null, no athlete ids in outputs."""
    monkeypatch.setattr(run_b, "WORK", tmp_path)
    ins = {"window": {"blocks": {"means": 0., "sds": 0., "counts": 0.}, "groups": {"training": 0., "wellness": 0.}, "bias_norm": 0.},
           "daily": {"frobenius": 0., "groups": {"training": 0., "wellness": 0.}, "per_feature": {f: 0. for f in run_b.FEATURES}}}
    for q in run_t.QUARTERS:
        for s in run_t.SEEDS:
            jp, npz = run_t.fit_paths(run_t.WORK, q, 14, s)
            meta = json.loads(jp.read_text())
            targets = [("B1", "fits", "window"), ("B2", "fits", "daily")]
            if (q, s) == ("2020-Q4", 0):
                targets += [(a, "precheck", None) for a in run_b.PRECHECK]
            for a, sub, mode in targets:
                j2, n2 = run_b.fit_paths(tmp_path, q, a, s, sub)
                j2.parent.mkdir(parents=True, exist_ok=True)
                n2.write_bytes(npz.read_bytes())
                j2.write_text(json.dumps({**meta, "inspect": ins.get(mode)}))
    pre = run_b.precheck()
    assert pre["passed"]
    res = run_b.analyse(0, pre)
    assert res["selection"]["b_star"] == "B0" and res["confirmatory_contrast"] is None and res["incumbent_after_stage_B"] == "V2-T14"
    assert res["configurations"]["cumulative_v2"] == 8
    assert all(c["label"] == "descriptive" for c in res["combined"].values())
    text = json.dumps(res) + run_b.report(res)
    assert "TeamA-" not in text and "TeamB-" not in text
