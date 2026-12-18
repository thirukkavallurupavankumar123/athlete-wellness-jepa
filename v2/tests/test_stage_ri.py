"""Stage RI: evaluation frame (grids, rounding, RMSE), return_inner transparency, selection rule, and the runner's checks
and analysis path on stand-in re-runs (no stage-RI scoring)."""
import json

import numpy as np
import pytest

from v2 import data as D
from v2.models import readout as R
from v2.models import recipe
from v2.stage_d import run_d
from v2.stage_ri import frame as F
from v2.stage_ri import run_ri
from v2.stage_t import run_t
from confirmation import metric

from .test_stage_d import sel_fin


@pytest.fixture(scope="module", autouse=True)
def determinism():
    recipe.set_determinism()


def test_grids_on_real_quarters(real_day):
    for q in run_t.QUARTERS:
        y = D.load_fold(real_day, D.fold(q)).train.y_raw
        g = F.answer_grids(y)
        for k, t in enumerate(F.TARGETS):
            assert g[k][0] == y[:, k].min() and g[k][-1] == y[:, k].max()
            assert np.all(np.isin(np.unique(y[:, k]), g[k]))                      # every observed answer is on the grid
            step = np.diff(g[k])
            assert np.allclose(step, 1 / 12 if t == "sleep_duration" else 1.0)
        assert [g[k][0] for k in (1, 3, 4, 5, 6)] == [1, 1, 1, 1, 1]


def test_rounding_ties_down_and_clipping():
    g = [np.arange(1., 6.)] * 2 + [np.arange(24, 145) / 12] + [np.arange(1., 6.)] * 4
    p = np.array([[2.5, 0.2, 7.5 + 1 / 48, 5.7, 3.49, 3.51, 4.0]])
    r = F.round_to_answers(p, g)
    assert np.allclose(r, [[2, 1, 7.5, 5, 3, 4, 4]])
    assert r[0, 2] == 90 / 12


def test_rmse_against_direct_computation():
    g = np.random.default_rng(5)
    ids = np.array([f"A{i % 6}" for i in range(90)])
    y, p, sd = g.normal(3, 1, (90, 7)), g.normal(3, 1, (90, 7)), np.linspace(.7, 1.5, 7)
    direct = np.mean([np.mean(np.sqrt(((p - y)[ids == a] ** 2).mean(0)) / sd) for a in np.unique(ids)])
    assert np.isclose(F.rmse_score(y, p, ids, sd), direct)
    a, c = F.rmse_composites(y, p, ids, sd)
    assert np.array_equal(a, np.unique(ids)) and np.isclose(c.mean(), direct)
    assert np.isclose(F.rmse_per_variable(y, p, ids, sd).mean(), direct)


def test_return_inner_is_transparent():
    sel, fin, sd = sel_fin()
    i1, h1, p1 = R.mlp_blend_readout(sel, fin, sd, max_epochs=12, in_sample=True)
    i2, h2, p2, q2 = R.mlp_blend_readout(sel, fin, sd, max_epochs=12, in_sample=True, return_inner=True)
    assert np.array_equal(p1, p2) and i1 == i2 and h1 == h2 and metric.score(sel["y_eval"], q2, sel["ids_eval"], sd) == i2
    i1, h1, p1 = R.gated_readout(sel, fin, sd, loss="mae", max_epochs=12)
    i2, h2, p2, q2 = R.gated_readout(sel, fin, sd, loss="mae", max_epochs=12, return_inner=True)
    assert np.array_equal(p1, p2) and i1 == i2 and h1 == h2 and metric.score(sel["y_eval"], q2, sel["ids_eval"], sd) == i2


@pytest.mark.parametrize("inner,star", [({"D0": .50, "D2": .4981}, "D0"), ({"D0": .50, "D2": .4980}, "D2"), ({"D0": .49, "D2": .50}, "D0")])
def test_decide(inner, star):
    assert run_ri.decide(inner)[0] == star


@pytest.mark.skipif(not (run_d.WORK / "latents" / "2021-Q3" / "seed2.npz").exists(), reason="stage-D latents not present")
def test_checks_and_analysis_on_stand_ins(tmp_path):
    """Stand-in re-runs = cached evaluation predictions, inner predictions = the inner-slice 7-day mean: checks pass, the
    analysis runs, no athlete ids; a perturbed copy fails the check."""
    for q in run_t.QUARTERS:
        for c in run_ri.CANDS:
            for s in run_t.SEEDS:
                p, _, inner = run_ri.cached(q, c, s)
                sel, _, _ = run_d.load_latents(run_d.latent_path(run_d.WORK, q, s))
                path = run_ri.rerun_path(tmp_path, q, c, s)
                path.parent.mkdir(parents=True, exist_ok=True)
                np.savez(path, prediction=p, inner_prediction=sel["b_eval"], inner_score=np.float64(inner))
    pre = run_ri.precheck(tmp_path)
    assert pre["passed"] and len(pre["fits"]) == 24
    res = run_ri.analyse(0, pre, tmp_path)
    assert res["selection"]["ri_star"] == "D0"            # identical stand-in inner predictions -> no gain -> simpler
    assert res["configurations"]["cumulative_v2"] == 11
    labels = {k: v["label"] for k, v in res["combined"].items()}
    assert sum(v != "descriptive" for v in labels.values()) == 1 and labels[res["confirmatory_contrast"]] != "descriptive"
    text = json.dumps(res) + run_ri.report(res)
    assert "TeamA-" not in text and "TeamB-" not in text
    path = run_ri.rerun_path(tmp_path, "2021-Q2", "D2", 0)
    with np.load(path) as z:
        p, pi, i = z["prediction"].copy(), z["inner_prediction"], z["inner_score"]
    p[0, 0] += 1e-9
    np.savez(path, prediction=p, inner_prediction=pi, inner_score=i)
    assert not run_ri.precheck(tmp_path)["passed"]
