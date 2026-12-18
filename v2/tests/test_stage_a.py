"""Stage-A code: A0..A3 selection with B1/B2, frozen-projection equivalence (B3, reduced fold), inspect summaries,
pre-check and the analysis path on stand-in fits (no stage-A scoring)."""
import dataclasses
import json

import numpy as np
import pytest
import torch

from v2 import data as D
from v2.models import recipe
from v2.stage_a import run_a
from v2.stage_t import run_t
from v2.stage_t import stats as S

QUIET = lambda *a: None  # noqa: E731


def _inner(a0, a1, a2, a3, t14):
    return {"A0": a0, "A1": a1, "A2": a2, "A3": a3, "T14": t14}


@pytest.mark.parametrize("inner,a_star,confirm", [
    # no arm beats A0 by 0.002 -> A* = A0 -> null (B1), even though every arm beats T14
    (_inner(.530, .5295, .529, .5285, .540), "A0", None),
    # A1 accepted (gain .003); A2 vs A1 +.0005, A3 vs A1 +.001 rejected; A1 beats T14 by .004 -> confirmatory
    (_inner(.530, .527, .5265, .526, .531), "A1", "A1 - V2-T14"),
    # same chain, but A1 beats T14 by only .0015 -> null (B2)
    (_inner(.530, .527, .5265, .526, .5285), "A1", None),
    # A1 rejected (+.001); A2 accepted vs A0 (+.003); A3 vs A2 +.0015 rejected -> A2; beats T14 by .004
    (_inner(.530, .529, .527, .5255, .531), "A2", "A2 - V2-T14"),
    # chain A0 -> A2 -> A3 (A3 vs A2 +.002 exactly); A3 beats T14 by .006
    (_inner(.530, .531, .527, .525, .531), "A3", "A3 - V2-T14"),
])
def test_decide(inner, a_star, confirm):
    got, steps, gain, outcome, conf = run_a.decide(inner)
    assert got == a_star and len(steps) == 3 and conf == confirm
    assert outcome.startswith("null (B1)") if got == "A0" else (outcome.startswith("null (B2)") == (confirm is None))


def test_choose_sequential_generalises_choose_history():
    for inner in ({7: .540, 14: .538, 28: .536}, {7: .540, 14: .5395, 28: .537}, {7: .53, 14: .54, 28: .5285}):
        assert S.choose_sequential((7, 14, 28), inner) == S.choose_history(inner)


@pytest.fixture(scope="module")
def small(real_day):
    q4 = D.load_fold(real_day, D.fold("2020-Q4"))
    rng = np.random.default_rng(3)
    keep = np.sort(np.r_[rng.choice(np.flatnonzero(q4.inner_fit), 500, replace=False),
                         np.flatnonzero(q4.inner_slice)[::6], np.flatnonzero(~q4.inner_fit & ~q4.inner_slice)[::6]])
    return dataclasses.replace(q4, train=q4.train.subset(keep), eval=q4.eval.subset(np.arange(0, len(q4.eval), 8)),
                               inner_fit=q4.inner_fit[keep], inner_slice=q4.inner_slice[keep])


@pytest.mark.parametrize("agg", ["means", "attention", "means+attention"])
def test_frozen_projection_reproduces_final_state_fit(small, agg):
    """B3 (reduced fold, H = 28): an arm whose new module is frozen at its zero-initialised projection equals A0."""
    recipe.set_determinism()
    p0, m0 = recipe.fit_v1_final(small, 28, seed=0, max_epochs=5, log=QUIET, in_sample=True)
    p1, m1 = recipe.fit_v1_final(small, 28, seed=0, aggregation=agg, max_epochs=5, log=QUIET, in_sample=True,
                                 freeze_aggregation=True)
    assert np.array_equal(p0, p1)
    for k in m0:
        if k != "aggregation":
            assert m0[k] == m1[k], k


def test_inspect_summaries(small):
    recipe.set_determinism()
    from v2.models.v1_front import V1FinalArm, to_inputs
    torch.manual_seed(0)
    arm = V1FinalArm("means+attention").eval()
    x = to_inputs(small.eval, 28)
    out = run_a.inspect(arm, x)
    for s in ("3", "7", "14", "28"):
        a = out["attention"][s]
        assert len(a["mean_weight_by_lag"]) == int(s) and np.isclose(sum(a["mean_weight_by_lag"]), 1)
        assert np.isclose(a["normalised_entropy"], 1.0)              # zero queries -> uniform over valid days
        assert 0 <= a["weight_on_unobserved_days"] <= 1
    assert set(out["means_projection_norms"]) == {"m28", "m3-m28", "m7-m28", "m14-m28", "fractions"}
    assert all(v == 0 for v in out["means_projection_norms"].values())
    assert arm.aggregation.attention.record is None


@pytest.mark.skipif(not (run_t.WORK / "fits" / "2021-Q3" / "T28_seed2.npz").exists(), reason="stage-T fit caches not present")
def test_precheck_and_analysis_on_stand_in_fits(tmp_path, monkeypatch):
    """Stand-ins: pre-check fits and A1..A3 fits = copies of the cached stage-T T-28 fits (inspect fields added).
    The pre-check must pass; A* = A0 (equal inner scores) -> null by B1; no athlete ids in the outputs."""
    monkeypatch.setattr(run_a, "WORK", tmp_path)
    ins = {"attention": {s: {"mean_weight_by_lag": [1 / int(s)] * int(s), "normalised_entropy": 1.0,
                             "weight_on_unobserved_days": .1, "unobserved_share_of_valid_days": .1} for s in ("3", "7", "14", "28")},
           "means_projection_norms": {k: 0.0 for k in ("m28", "m3-m28", "m7-m28", "m14-m28", "fractions")}}
    for q in run_t.QUARTERS:
        for s in run_t.SEEDS:
            jp, npz = run_t.fit_paths(run_t.WORK, q, 28, s)
            meta = json.loads(jp.read_text())
            targets = [(a, "fits") for a in run_a.NEW] + ([("A0", "precheck"), ("A1frozen", "precheck")] if (q, s) == ("2020-Q4", 0) else [])
            for arm, sub in targets:
                j2, n2 = run_a.fit_paths(tmp_path, q, arm, s, sub)
                j2.parent.mkdir(parents=True, exist_ok=True)
                n2.write_bytes(npz.read_bytes())
                j2.write_text(json.dumps({**meta, "inspect": ins}))
    pre = run_a.precheck()
    assert pre["passed"]
    out = run_a.analyse(0, pre)
    assert out["selection"]["a_star"] == "A0" and out["confirmatory_contrast"] is None and not out["promoted"]
    assert out["incumbent_after_stage_A"] == "V2-T14"
    assert all(c["label"] == "descriptive" for c in out["combined"].values())
    assert out["combined"]["A1 - A0"]["mean_delta"] == 0
    text = json.dumps(out) + run_a.report(out)
    assert "TeamA-" not in text and "TeamB-" not in text
