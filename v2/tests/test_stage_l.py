"""Stage L: the L1 and L2 objectives, identical starting weights, the L3 readout path, default-path transparency, the
inner hook, the selection rule, and the runner's analysis path on stand-in fits (no stage-L scoring)."""
import json

import numpy as np
import pytest
import torch

from confirmation import metric
from v2.models import losses, recipe
from v2.models.v1_front import V1FinalArm
from v2.stage_l import run_l
from v2.stage_ri import run_ri
from v2.stage_t import run_t

from .test_models_blocks import random_batch, v1_x
from .test_stage_d import small  # noqa: F401  (reduced 2020-Q4 fold fixture)

QUIET = lambda *a: None  # noqa: E731


@pytest.fixture(scope="module", autouse=True)
def determinism():
    recipe.set_determinism()


def batch(n=24, seed=0):
    b = random_batch(n, 14, seed=seed, nys_max=8)
    x = v1_x(b)
    g = torch.Generator().manual_seed(seed)
    fut = torch.cat([torch.randn(n, 7, generator=g), torch.ones(n, 7)], 1)
    return x, fut, torch.randn(n, 7, generator=g), torch.rand(n, generator=g) + .5


def arm(seed=0):
    torch.manual_seed(seed)
    return V1FinalArm("final")


def test_l1_loss_by_hand():
    a = arm(); a.train()
    x, fut, y, w = batch()
    torch.manual_seed(5); l, parts = recipe.loss_parts(a, x, fut, y, w, objective="hybrid")
    torch.manual_seed(5); out = a(x)
    _, jp = losses.jepa_v1(a.model, out, fut, w)
    f = losses.aux_mse(a.head, out["context"], y, w)
    assert torch.allclose(l, 1.0 * f + 0.1 * (jp["alignment"] + jp["prediction_variance"] + jp["online_future_variance"]))
    assert set(parts) == {"forecast", "alignment", "prediction_variance", "online_future_variance"}


def test_l2_loss_is_head_mse_only_and_touches_no_jepa_part():
    a = arm(); a.train()
    x, fut, y, w = batch()
    torch.manual_seed(5); l, parts = recipe.loss_parts(a, x, fut, y, w, objective="supervised")
    torch.manual_seed(5); out = a(x)
    assert torch.allclose(l, losses.aux_mse(a.head, out["context"], y, w)) and set(parts) == {"forecast"}
    a.zero_grad(); l.backward()
    assert all(p.grad is None or not p.grad.any() for p in a.model.predictor.parameters())
    assert all(p.grad is None for p in a.model.target_encoder.parameters())
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in a.head.parameters())


def test_identical_starting_weights_across_objectives():
    s = [arm(3).state_dict() for _ in range(2)]
    assert all(torch.equal(s[0][k], s[1][k]) for k in s[0])


@pytest.mark.parametrize("objective", ("hybrid", "supervised"))
def test_ema_behaviour(objective):
    x, fut, y, w = batch(160)
    ids = np.array([f"A{i % 8}" for i in range(160)])
    torch.manual_seed(0)
    a0 = V1FinalArm("final")
    t0 = {k: v.clone() for k, v in a0.model.target_encoder.state_dict().items()}
    a, _ = recipe.train_encoder(0, x.numpy(), fut.numpy(), y.numpy(), ids, epochs=1, objective=objective, log=QUIET)
    same = all(torch.equal(t0[k], v) for k, v in a.model.target_encoder.state_dict().items())
    assert same == (objective == "supervised")
    if objective == "supervised":
        p0 = {k: v.clone() for k, v in a0.model.predictor.state_dict().items()}
        assert all(torch.equal(p0[k], v) for k, v in a.model.predictor.state_dict().items())


def test_bad_options_rejected():
    with pytest.raises(ValueError):
        recipe.train_encoder(0, np.zeros((4, 14, 27)), np.zeros((4, 14)), np.zeros((4, 7)), np.array(["a"] * 4), objective="mae")


def test_default_path_and_inner_hook_on_reduced_fold(small):  # noqa: F811
    p0, m0 = recipe.fit_v1_final(small, 14, seed=0, max_epochs=5, log=QUIET, in_sample=True)
    got = {}
    p1, m1 = recipe.fit_v1_final(small, 14, seed=0, max_epochs=5, log=QUIET, in_sample=True, objective="v1", layer="L4",
                                 inner_hook=lambda pi: got.setdefault("p", pi))
    assert np.array_equal(p0, p1) and m0 == m1
    tr = small.train
    sd = np.asarray(small.scaler.wellness_scale, float)
    assert metric.score(tr.y_raw[small.inner_slice], got["p"], tr.athlete_id.astype(str)[small.inner_slice], sd) == m0["inner_score"]


@pytest.mark.parametrize("arm_name", ("L1", "L2"))
def test_stage_l_arms_run_on_reduced_fold(small, arm_name):  # noqa: F811
    obj, layer = run_l.SPEC[arm_name]
    got = {}
    p, m = recipe.fit_v1_final(small, 14, seed=0, max_epochs=5, log=QUIET, in_sample=True, objective=obj, layer=layer,
                               inner_hook=lambda pi: got.setdefault("p", pi))
    p2, m2 = recipe.fit_v1_final(small, 14, seed=0, max_epochs=5, log=QUIET, in_sample=True, objective=obj, layer=layer)
    assert np.array_equal(p, p2) and np.isfinite(p).all() and m["objective"] == obj and m["layer"] == layer
    assert got["p"].shape == (int(small.inner_slice.sum()), 7)
    comps = m["encoder_history"][-1]["components"]
    assert set(comps) == ({"forecast"} if arm_name == "L2" else {"forecast", "alignment", "prediction_variance", "online_future_variance"})


@pytest.mark.parametrize("inner,star,confirm", [
    ({"L0": .467, "L1": .466, "L2": .4655}, "L0", None),
    ({"L0": .467, "L1": .464, "L2": .4635}, "L1", "L1 - V2-INC"),
    ({"L0": .467, "L1": .466, "L2": .4645}, "L2", "L2 - V2-INC"),
    ({"L0": .467, "L1": .4645, "L2": .4620}, "L2", "L2 - V2-INC"),
])
def test_decide(inner, star, confirm):
    got, steps, gain, outcome, conf = run_l.decide(inner)
    assert got == star and conf == confirm and outcome.startswith("null") == (confirm is None)


@pytest.mark.skipif(not (run_ri.WORK / "readouts" / "2021-Q3" / "D0_seed2.npz").exists(), reason="stage-RI re-runs not present")
def test_analysis_on_stand_in_fits(tmp_path):
    """Stand-ins: L1 and L2 = copies of V2-INC (T-14 predictions + RI inner predictions) -> L* = L0, null; reused scores
    reproduce RI; JEPA value contrast is exactly 0; no athlete ids."""
    for q in run_t.QUARTERS:
        for s in run_t.SEEDS:
            jp, npz = run_t.fit_paths(run_t.WORK, q, 14, s)
            meta = json.loads(jp.read_text())
            with np.load(npz) as z:
                p, w = z["prediction"], z["window_id"]
            inner = run_ri.load_rerun(run_ri.WORK, q, "D0", s)[1]
            for a in run_l.NEW:
                j2, n2 = run_l.fit_paths(tmp_path, q, a, s)
                j2.parent.mkdir(parents=True, exist_ok=True)
                np.savez(n2, prediction=p, window_id=w, inner_prediction=inner)
                j2.write_text(json.dumps(meta))
    pre = {"L0_retrained_vs_T14_2020Q4_s0": {"predictions_identical": True, "max_abs_prediction_diff": 0., "fields_identical": {"x": True}}, "passed": True}
    res = run_l.analyse(0, pre, tmp_path)
    assert res["selection"]["l_star"] == "L0" and res["confirmatory_contrast"] is None and res["incumbent_after_stage_L"] == "V2-INC"
    assert res["combined"]["JEPA value: L2 - L0 [primary]"]["mean_delta"] == 0.0
    assert res["configurations"]["cumulative_v2"] == 13
    assert all(c["label"] == "descriptive" for c in res["combined"].values())
    text = json.dumps(res) + run_l.report(res)
    assert "TeamA-" not in text and "TeamB-" not in text
