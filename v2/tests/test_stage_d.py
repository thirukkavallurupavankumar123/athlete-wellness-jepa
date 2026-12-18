"""Stage D: gated residual readout (amendments E1-E3), the capture hook, D0 on stored latents, and the runner's checks and
analysis path on stand-in fits (no stage-D scoring)."""
import dataclasses
import json

import numpy as np
import pytest
import torch

from v2 import data as D
from v2.models import readout as R
from v2.models import recipe
from v2.stage_d import run_d
from v2.stage_t import run_t

QUIET = lambda *a: None  # noqa: E731


@pytest.fixture(scope="module", autouse=True)
def determinism():
    recipe.set_determinism()


def toy(n=600, d=64, seed=0, n_ath=12):
    g = np.random.default_rng(seed)
    z = g.normal(size=(n, d))
    ids = np.array([f"A{i % n_ath}" for i in range(n)])
    y = z[:, :7] * .5 + g.normal(5, 1, (n, 7))
    b = y + g.normal(0, .8, (n, 7))
    return z, y, b, ids


def sel_fin(seed=0):
    z, y, b, ids = toy(seed=seed)
    ze, ye, be, ide = toy(200, seed=seed + 1)
    sel = {"Z_fit": z[:400], "y_fit": y[:400], "ids_fit": ids[:400], "b_fit": b[:400],
           "Z_eval": z[400:], "y_eval": y[400:], "ids_eval": ids[400:], "b_eval": b[400:]}
    fin = {"Z_fit": z, "y_fit": y, "ids_fit": ids, "b_fit": b, "Z_eval": ze, "b_eval": be}   # no evaluation targets at all
    return sel, fin, np.linspace(.8, 1.4, 7)


# ---------------------------------------------------------------- E1: sigmoid gate, initialisation, gradients
def test_direct_head_starts_as_d0_mlp_and_gate_at_half():
    torch.manual_seed(0)
    mlp = R._mlp(64)
    torch.manual_seed(0)
    g = R.GatedReadout(64)
    for (k, a), (k2, b) in zip(mlp.state_dict().items(), g.direct.state_dict().items()):
        assert k == k2 and torch.equal(a, b)
    assert torch.equal(g.s.detach(), torch.zeros(7)) and torch.equal(g.alpha().detach(), torch.full((7,), .5))


def test_initial_forecast_is_half_b_half_direct_not_b():
    torch.manual_seed(0)
    g = R.GatedReadout(64)
    z, b = torch.randn(20, 64), torch.randn(20, 7)
    with torch.no_grad():
        y, d = g(z, b), g.direct(z)
    assert torch.allclose(y, .5 * b + .5 * d, atol=1e-6) and not torch.allclose(y, b)


def test_forward_formula_for_arbitrary_s():
    torch.manual_seed(1)
    g = R.GatedReadout(64)
    with torch.no_grad():
        g.s.copy_(torch.linspace(-3, 3, 7))
        z, b = torch.randn(10, 64), torch.randn(10, 7)
        assert torch.allclose(g(z, b), b + torch.sigmoid(g.s) * (g.direct(z) - b))


@pytest.mark.parametrize("loss", ("mse", "mae"))
def test_gradients_reach_s_and_direct_head_at_step_1(loss):
    torch.manual_seed(0)
    g = R.GatedReadout(64)
    z, b, y = torch.randn(128, 64), torch.randn(128, 7), torch.randn(128, 7)
    R.gated_loss(g(z, b), y, torch.ones(128), loss).backward()
    assert (g.s.grad.abs() > 0).all()
    for p in g.direct.parameters():
        assert p.grad is not None and p.grad.abs().sum() > 0


def test_s_excluded_from_weight_decay():
    g = R.GatedReadout(64)
    groups = R.gated_optimizer(g).param_groups
    s_group = [gr for gr in groups if any(p is g.s for p in gr["params"])]
    d_group = [gr for gr in groups if any(p is next(g.direct.parameters()) for p in gr["params"])]
    assert len(s_group) == 1 and s_group[0]["weight_decay"] == 0.0 and s_group[0]["params"] == [g.s]
    assert len(d_group) == 1 and d_group[0]["weight_decay"] == 1e-4
    assert sum(len(gr["params"]) for gr in groups) == len(list(g.parameters()))
    assert s_group[0]["lr"] == 3e-2 and d_group[0]["lr"] == 1e-3          # E4
    assert all(gr["betas"] == (.9, .999) and gr["eps"] == 1e-8 for gr in groups)


def test_losses_match_hand_calculation():
    g = np.random.default_rng(3)
    p, y, w = g.normal(size=(9, 7)), g.normal(size=(9, 7)), g.uniform(.2, 2, 9)
    P, Y, W = (torch.as_tensor(a) for a in (p, y, w))
    assert np.isclose(R.gated_loss(P, Y, W, "mse").item(), np.mean(w * ((p - y) ** 2).mean(1)))
    assert np.isclose(R.gated_loss(P, Y, W, "mae").item(), np.mean(w * np.abs(p - y).mean(1)))
    with pytest.raises(ValueError):
        R.train_gated(p, y, y, w, 0, 1, loss="huber")


# ---------------------------------------------------------------- readout behaviour
@pytest.mark.parametrize("loss", ("mse", "mae"))
def test_gated_readout_runs_deterministically_without_evaluation_targets(loss):
    sel, fin, sd = sel_fin()
    i1, h1, p1 = R.gated_readout(sel, fin, sd, loss=loss, max_epochs=30)
    i2, h2, p2 = R.gated_readout(sel, fin, sd, loss=loss, max_epochs=30)
    assert np.array_equal(p1, p2) and i1 == i2 and h1 == h2
    assert p1.shape == (200, 7) and np.isfinite(p1).all()
    assert 1 <= h1["stop_epoch"] <= 30 and len(h1["alpha_curve_final"]) == h1["stop_epoch"]
    assert len(h1["alpha_curve_selection"]) == len(h1["inner_curve"])
    assert np.isclose(i1, min(h1["inner_curve"])) and h1["inner_curve"].index(min(h1["inner_curve"])) + 1 == h1["stop_epoch"]
    assert all(0 < a < 1 for a in h1["alpha_final"]) and h1["alpha_final"] == h1["alpha_curve_final"][-1]


def test_mse_and_mae_differ():
    sel, fin, sd = sel_fin()
    assert not np.array_equal(R.gated_readout(sel, fin, sd, loss="mse", max_epochs=10)[2],
                              R.gated_readout(sel, fin, sd, loss="mae", max_epochs=10)[2])


def test_rows_are_independent_at_prediction():
    torch.manual_seed(0)
    g = R.GatedReadout(64).eval()
    z, b = np.random.default_rng(0).normal(size=(300, 64)), np.random.default_rng(1).normal(size=(300, 7))
    full = R.predict_gated(g, z, b, np.zeros(7), np.ones(7))
    part = R.predict_gated(g, z[37:41], b[37:41], np.zeros(7), np.ones(7))
    assert np.allclose(full[37:41], part, atol=1e-6)


# ---------------------------------------------------------------- capture hook and D0 on stored latents (reduced fold)
@pytest.fixture(scope="module")
def small(real_day):
    q4 = D.load_fold(real_day, D.fold("2020-Q4"))
    rng = np.random.default_rng(4)
    keep = np.sort(np.r_[rng.choice(np.flatnonzero(q4.inner_fit), 500, replace=False),
                         np.flatnonzero(q4.inner_slice)[::6], np.flatnonzero(~q4.inner_fit & ~q4.inner_slice)[::6]])
    return dataclasses.replace(q4, train=q4.train.subset(keep), eval=q4.eval.subset(np.arange(0, len(q4.eval), 8)),
                               inner_fit=q4.inner_fit[keep], inner_slice=q4.inner_slice[keep])


def test_capture_is_transparent_and_d0_on_stored_latents_is_bit_exact(small, tmp_path):
    p0, m0 = recipe.fit_v1_final(small, 14, seed=0, max_epochs=5, log=QUIET, in_sample=True)
    path = tmp_path / "lat.npz"
    sd = np.asarray(small.scaler.wellness_scale, float)
    p1, m1 = recipe.fit_v1_final(small, 14, seed=0, max_epochs=5, log=QUIET, in_sample=True,
                                 capture=lambda s, f: run_d.save_latents(path, s, f, sd))
    assert np.array_equal(p0, p1) and m0 == m1
    sel, fin, sd2 = run_d.load_latents(path)
    assert np.array_equal(sd2, sd) and sel["Z_fit"].shape[1] == 64 and len(fin["Z_eval"]) == len(small.eval)
    assert "y_eval" not in fin
    inner, hp, p2 = R.mlp_blend_readout(sel, fin, sd2, in_sample=True)
    assert np.array_equal(p2, p0)
    assert (inner, hp["stop_epoch"], hp["blend_weights"], hp["inner_fit_score"], hp["train_score"]) == \
        (m0["inner_score"], m0["readout_stop_epoch"], m0["blend_weights"], m0["inner_fit_score"], m0["train_score"])
    i, h, p = R.gated_readout(sel, fin, sd2, loss="mae", max_epochs=5)
    assert p.shape == p0.shape and np.isfinite(p).all()


# ---------------------------------------------------------------- runner
@pytest.mark.parametrize("inner,d_star,confirm", [
    ({"D0": .5227, "D1": .5215, "D2": .5212}, "D0", None),           # gains below the margin -> null
    ({"D0": .5227, "D1": .5200, "D2": .5195}, "D1", "D1 - V2-T14"),  # D1 accepted; D2 vs D1 +.0005 rejected
    ({"D0": .5227, "D1": .5220, "D2": .5200}, "D2", "D2 - V2-T14"),  # D1 rejected; D2 vs D0 +.0027 accepted
    ({"D0": .5227, "D1": .5205, "D2": .5185}, "D2", "D2 - V2-T14"),  # chain D0 -> D1 -> D2
])
def test_decide(inner, d_star, confirm):
    got, steps, gain, outcome, conf = run_d.decide(inner)
    assert got == d_star and conf == confirm and len(steps) == 2
    assert outcome.startswith("null") == (confirm is None)


@pytest.mark.skipif(not (run_t.WORK / "fits" / "2021-Q3" / "T14_seed2.npz").exists(), reason="stage-T fit caches not present")
def test_checks_and_analysis_on_stand_in_fits(tmp_path, monkeypatch):
    """Stand-ins = copies of the cached stage-T T-14 fits: checks pass, D* = D0 -> null, no athlete ids in outputs;
    a perturbed copy fails the check."""
    monkeypatch.setattr(run_d, "WORK", tmp_path)
    for q in run_t.QUARTERS:
        for s in run_t.SEEDS:
            jp, npz = run_t.fit_paths(run_t.WORK, q, 14, s)
            meta = json.loads(jp.read_text())
            ej, en = run_d.enc_paths(tmp_path, q, s)
            ej.parent.mkdir(parents=True, exist_ok=True)
            en.write_bytes(npz.read_bytes()); ej.write_text(json.dumps(meta))
            d0 = {"stop_epoch": meta["readout_stop_epoch"], "blend_weights": meta["blend_weights"], "inner_score": meta["inner_score"],
                  "inner_fit_score": meta["inner_fit_score"], "train_score": meta["train_score"]}
            curve = [[.5] * 7] * 3
            for arm in run_d.ORDER:
                rj, rn = run_d.readout_paths(tmp_path, q, arm, s)
                rj.parent.mkdir(parents=True, exist_ok=True)
                rn.write_bytes(npz.read_bytes())
                extra = d0 if arm == "D0" else {"stop_epoch": 3, "alpha_selection": [.5] * 7, "alpha_final": [.5] * 7,
                                                "inner_score": meta["inner_score"], "seconds": 1., "inner_curve": [.6, .55, .54],
                                                "alpha_curve_selection": curve, "alpha_curve_final": curve}
                rj.write_text(json.dumps(extra))
    pre = run_d.precheck(tmp_path)
    assert pre["passed"] and len(pre["fits"]) == 12
    res = run_d.analyse(0, pre)
    assert res["selection"]["d_star"] == "D0" and res["confirmatory_contrast"] is None and res["incumbent_after_stage_D"] == "V2-T14"
    assert res["configurations"]["cumulative_v2"] == 10
    assert all(c["label"] == "descriptive" for c in res["combined"].values())
    text = json.dumps(res) + run_d.report(res)
    assert "TeamA-" not in text and "TeamB-" not in text
    # a single changed prediction fails the check
    en = run_d.enc_paths(tmp_path, "2021-Q2", 1)[1]
    with np.load(en) as z:
        p, w = z["prediction"].copy(), z["window_id"]
    p[0, 0] = np.nextafter(p[0, 0], np.inf)
    np.savez(en, prediction=p, window_id=w)
    assert not run_d.precheck(tmp_path)["passed"]
