"""The V1-recipe re-implementation (v2.models.v1_front / recipe / readout) vs the frozen V1 code.

Frozen V1 code is imported ONLY here, to check equivalence (DECISIONS: standing items). All checks are exact.
"""
import dataclasses

import numpy as np
import pytest
import torch

from v2 import data as D
from v2.models import readout as R
from v2.models import recipe, v1_front

QUIET = lambda *a: None  # noqa: E731


@pytest.fixture(scope="module", autouse=True)
def determinism():
    recipe.set_determinism()


@pytest.fixture(scope="module")
def q4(real_day):
    return D.load_fold(real_day, D.fold("2020-Q4"))


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_init_identical_to_v1(seed):
    from experiments.improve import encoders as enc
    torch.manual_seed(seed); a = enc.ArmModel("aux")
    torch.manual_seed(seed); b = v1_front.V1FinalArm("final")
    sa, sb = a.state_dict(), b.state_dict()
    assert list(sa) == list(sb)
    assert all(torch.equal(sa[k], sb[k]) for k in sa)
    assert [p.shape for p in a.parameters_to_train()] == [p.shape for p in b.parameters_to_train()]


def test_forward_identical_to_v1(q4):
    from experiments.improve import encoders as enc
    x = v1_front.to_inputs(q4.train, 7)[:500]
    torch.manual_seed(3); a = enc.ArmModel("aux")
    torch.manual_seed(3); b = v1_front.V1FinalArm("final")
    ra, rb = enc.representations(a, x[..., :26]), recipe.representations(b, x)
    assert np.array_equal(ra["L4"], rb["L4"]) and np.array_equal(ra["L3"], rb["L3"])
    assert not v1_front.to_inputs(q4.train, 7)[..., 26].any()       # no not-yet-seen day at H = 7


def test_encoder_training_identical_to_v1(q4):
    """Selection run with the inner-slice Ridge monitor: identical parameters, probe scores and best epoch."""
    from experiments.improve import encoders as enc
    x = v1_front.to_inputs(q4.train, 7)
    tr, sd = q4.train, q4.scaler.wellness_scale
    fit, val = np.flatnonzero(q4.inner_fit)[:700], np.flatnonzero(q4.inner_slice)[:250]
    fut = np.concatenate([tr.y_std, np.ones_like(tr.y_std)], 1)
    ids = tr.athlete_id.astype(str)
    mon = lambda xx: {"x_fit": xx[fit], "x_val": xx[val], "y_fit": tr.y_raw[fit], "y_val": tr.y_raw[val],  # noqa: E731
                      "ids_fit": ids[fit], "ids_val": ids[val], "sd": sd}
    a, ia = enc.train("aux_0.3", 2, x[fit][..., :26], fut[fit], tr.y_std[fit], ids[fit], epochs=10, monitor=mon(x[..., :26]), log=QUIET)
    b, ib = recipe.train_encoder(2, x[fit], fut[fit], tr.y_std[fit], ids[fit], epochs=10, monitor=mon(x), log=QUIET)
    assert ia["best_epoch"] == ib["best_epoch"] and ia["inner_probe"] == ib["inner_probe"]
    assert [h.get("inner_probe") for h in ia["history"]] == [h.get("inner_probe") for h in ib["history"]]
    sa, sb = a.state_dict(), b.state_dict()
    assert all(torch.equal(sa[k], sb[k]) for k in sa)


def test_readout_numerics_identical_to_v1():
    from diagnostics import lib
    from experiments.improve import readouts as ro
    from synth_v0.calendar_baselines import athlete_weights, fit_ridge
    rng = np.random.default_rng(0)
    ids = np.array([f"A{i % 9}" for i in range(400)])
    Z, Zv = rng.normal(size=(400, 64)), rng.normal(size=(150, 64))
    y, yv = rng.normal(5, 1.5, size=(400, 7)), rng.normal(5, 1.5, size=(150, 7))
    idv = np.array([f"A{i % 7}" for i in range(150)])
    sd = np.linspace(.8, 1.6, 7)
    assert np.array_equal(R.athlete_weights(ids), athlete_weights(ids))
    s1, s2 = lib.Standardizer(Z, ids), R.Standardizer(Z, ids)
    assert np.array_equal(s1(Zv), s2(Zv))
    r = fit_ridge(s1(Z), y, ids, s1(Zv), yv, idv, sd)
    c, i, a, sc = R.ridge_fit(s2(Z), y, ids, s2(Zv), yv, idv, sd)
    assert np.array_equal(r.coefficients, c) and np.array_equal(r.intercept, i) and np.array_equal(r.alphas, a)
    assert np.array_equal(r.validation_scores, sc)
    # full blend readout vs improve.readouts.run_variant("blend", "mlp")
    B, Bv = rng.normal(5, 1, size=(400, 7)), rng.normal(5, 1, size=(150, 7))
    Zf, Ze = rng.normal(size=(500, 64)), rng.normal(size=(120, 64))
    yf, idf, Be = rng.normal(5, 1.5, size=(500, 7)), np.array([f"A{i % 11}" for i in range(500)]), rng.normal(5, 1, size=(120, 7))
    pad = lambda b: np.hstack([b, np.full_like(b, np.nan), b])  # noqa: E731
    sel = {"Z_fit": Z, "Z_eval": Zv, "y_fit": y, "y_eval": yv, "ids_fit": ids, "ids_eval": idv, "B_fit": pad(B), "B_eval": pad(Bv)}
    fin = {"Z_fit": Zf, "Z_eval": Ze, "y_fit": yf, "y_eval": np.zeros((120, 7)), "ids_fit": idf, "ids_eval": np.array(["x"] * 120),
           "B_fit": pad(rng.normal(5, 1, size=(500, 7))), "B_eval": pad(Be)}
    inner1, hp1, p1 = ro.run_variant("blend", "mlp", sel, fin, sd)
    inner2, hp2, p2 = R.mlp_blend_readout(
        {"Z_fit": Z, "y_fit": y, "ids_fit": ids, "Z_eval": Zv, "y_eval": yv, "ids_eval": idv, "b_eval": Bv},
        {"Z_fit": Zf, "y_fit": yf, "ids_fit": idf, "Z_eval": Ze, "b_eval": Be}, sd)
    assert inner1 == inner2 and hp1["base"] == hp2["stop_epoch"] and hp1["extra"] == hp2["blend_weights"]
    assert np.array_equal(p1, p2)


def test_variance_penalty_identical_to_v1():
    from synth_v1.stage2 import losses as s2
    from v2.models import losses
    z = torch.randn(64, 64)
    assert torch.equal(s2.variance_penalty(z), losses.variance_penalty(z))


def test_full_recipe_identical_to_v1_on_a_reduced_fold(q4):
    """fit_v1_final (selection -> refit -> L4 MLP readout -> blend) equals the robustness_dev chain exactly on a reduced
    2020-Q4 fold (subsampled rows, max 5 encoder epochs). Predictions compared only to each other (no scoring)."""
    from experiments.improve import encoders as enc
    from experiments.improve import readouts as ro
    rng = np.random.default_rng(1)
    keep = np.sort(np.r_[rng.choice(np.flatnonzero(q4.inner_fit), 900, replace=False),
                         np.flatnonzero(q4.inner_slice)[::4], np.flatnonzero(~q4.inner_fit & ~q4.inner_slice)[::4]])
    small = dataclasses.replace(q4, train=q4.train.subset(keep), eval=q4.eval.subset(np.arange(0, len(q4.eval), 5)),
                                inner_fit=q4.inner_fit[keep], inner_slice=q4.inner_slice[keep])
    p2, m2 = recipe.fit_v1_final(small, 7, seed=0, max_epochs=5, log=QUIET)
    # V1 chain (as experiments/robustness_dev run.encoder_fit) on the same arrays
    x = v1_front.to_inputs(small.train, 7)[..., :26]; xe = v1_front.to_inputs(small.eval, 7)[..., :26]
    tr, it, iv = small.train, small.inner_fit, small.inner_slice
    ids, sd = tr.athlete_id.astype(str), np.asarray(small.scaler.wellness_scale, float)
    fut = np.concatenate([tr.y_std, np.ones_like(tr.y_std)], 1)
    mon = {"x_fit": x[it], "x_val": x[iv], "y_fit": tr.y_raw[it], "y_val": tr.y_raw[iv], "ids_fit": ids[it], "ids_val": ids[iv], "sd": sd}
    a_sel, info = enc.train("aux_0.3", 0, x[it], fut[it], tr.y_std[it], ids[it], epochs=5, monitor=mon, log=QUIET)
    a_fin, _ = enc.train("aux_0.3", 0, x, fut, tr.y_std, ids, epochs=info["best_epoch"], log=QUIET)
    rs, rf, re_ = enc.representations(a_sel, x)["L4"], enc.representations(a_fin, x)["L4"], enc.representations(a_fin, xe)["L4"]
    pad = lambda b: np.hstack([b, np.full_like(b, np.nan), b])  # noqa: E731
    sel = {"Z_fit": rs[it], "Z_eval": rs[iv], "y_fit": tr.y_raw[it], "y_eval": tr.y_raw[iv], "ids_fit": ids[it], "ids_eval": ids[iv],
           "B_fit": pad(tr.baseline_raw[it]), "B_eval": pad(tr.baseline_raw[iv])}
    fin = {"Z_fit": rf, "Z_eval": re_, "y_fit": tr.y_raw, "y_eval": np.zeros((len(xe), 7)), "ids_fit": ids,
           "ids_eval": small.eval.athlete_id.astype(str), "B_fit": pad(tr.baseline_raw), "B_eval": pad(small.eval.baseline_raw)}
    inner1, hp1, p1 = ro.run_variant("blend", "mlp", sel, fin, sd)
    assert m2["encoder_best_epoch"] == info["best_epoch"] and m2["inner_score"] == inner1
    assert m2["readout_stop_epoch"] == hp1["base"] and m2["blend_weights"] == hp1["extra"]
    assert np.array_equal(p1, p2)
