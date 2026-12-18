"""XTEAM fold builder (protocol v2/protocols/XTEAM.md §2, X-b, X-d): transparency, team restriction, training-team
normalizer, scored-athlete fallback, the grid check and the FINAL code pin. No fits."""
import numpy as np
import pytest

from v2 import data as D
from v2.xteam import folds as X
from v2.xteam import run_xteam


@pytest.fixture(scope="module")
def day():
    return D.load()


def test_both_reproduces_load_fold(day):
    assert X.same_fold(X.team_fold(day, "2020-Q4", "both", "both"), D.load_fold(day, D.fold("2020-Q4")))


@pytest.mark.parametrize("tr,ev", X.DIRECTIONS)
def test_team_restriction_and_invariants(day, tr, ev):
    ref = D.load_fold(day, D.fold("2021-Q1"))
    fd = X.team_fold(day, "2021-Q1", tr, ev)
    c = X.invariants(fd, tr, ev, day, ref)
    assert c["passed"], c
    assert not set(fd.train.athlete_id) & set(fd.eval.athlete_id)


def test_scored_team_fallback_is_own_mean_then_training_population(day):
    fd = X.team_fold(day, "2021-Q2", "TeamA", "TeamB")
    team = day["team"].to_numpy(str)
    own = D.FoldScaler.fit(day.loc[team == "TeamB"], fd.fold.train_end).athlete_means
    ids = np.unique(fd.eval.athlete_id)
    fb = X.dataclasses.replace(fd.scaler, athlete_means=own).fallback(ids)
    exp = own.reindex(ids).to_numpy(float)
    exp = np.where(np.isnan(exp), fd.scaler.wellness_mean[None, :], exp)
    assert np.array_equal(fb, exp)
    # inputs standardized with the training team's normalizer
    assert np.allclose(fd.eval.y_std, (fd.eval.y_raw - fd.scaler.wellness_mean) / fd.scaler.wellness_scale)


def test_bad_team_options(day):
    with pytest.raises(ValueError):
        X.team_fold(day, "2020-Q4", "TeamA", "TeamA")
    with pytest.raises(ValueError):
        X.team_fold(day, "2020-Q4", "both", "TeamB")


def test_grid_check_reports_ranges(day):
    g = X.grid_check(day, "2020-Q4")
    assert set(g["targets"]) == set(D.WELLNESS)
    assert g["identical"] == all(v["identical"] for v in g["targets"].values())
    sd = g["targets"]["sleep_duration"]
    assert sd["TeamA_points"] == round((sd["TeamA_range"][1] - sd["TeamA_range"][0]) * 12) + 1


def test_final_code_pin():
    assert run_xteam.final_pin()["passed"]


# ---------------------------------------------------------------- rules and analysis (no fits)
def c_of(hi, n_neg, lo=-1.0):
    return {"combined_ci": [lo, hi], "folds_favouring_first": n_neg}


@pytest.mark.parametrize("hi,n_neg,robust", [(-.001, 6, True), (-.001, 5, False), (.001, 8, False), (-.001, 8, True)])
def test_rule_x12(hi, n_neg, robust):
    assert run_xteam.rule_x12(c_of(hi, n_neg)) == robust


@pytest.mark.parametrize("dirs,hi,robust", [({"A->B": -.01, "B->A": -.001}, -.001, True), ({"A->B": -.01, "B->A": 0.0}, -.001, False),
                                            ({"A->B": -.01, "B->A": -.002}, .0001, False)])
def test_rule_x3(dirs, hi, robust):
    assert run_xteam.rule_x3(c_of(hi, 8), dirs) == robust


def test_holm():
    assert run_xteam.holm({"a": .01, "b": .04, "c": .03}) == {"a": True, "c": False, "b": False}
    assert run_xteam.holm({"a": .01, "b": .02, "c": .04}) == {"a": True, "b": True, "c": True}
    assert run_xteam.boot_p(np.r_[-np.ones(95), np.ones(5)]) == pytest.approx(.1)


def test_pooled_is_mean_of_direction_means():
    g = np.random.default_rng(0)
    per = {}
    for d, ath in (("A->B", [f"B{i}" for i in range(6)]), ("B->A", [f"A{i}" for i in range(9)])):
        for q in range(4):
            x = g.normal(size=len(ath))
            per[f"{d} {q}"] = {"athletes": ath, "athlete_delta": x.tolist(), "delta": float(x.mean()), "ci": [0, 0]}
    draws, c = run_xteam.pooled(per)
    dm = [np.mean([per[f"{d} {q}"]["delta"] for q in range(4)]) for d in ("A->B", "B->A")]
    assert c["mean_delta"] == pytest.approx(np.mean(dm)) and np.isfinite(draws).mean() > .9   # tiny toy union: some empty draws


def test_eval_scaler_returned(day):
    fd, ev = X.team_fold(day, "2020-Q4", "TeamB", "TeamA", with_eval_scaler=True)
    assert np.array_equal(ev.mean, fd.scaler.mean) and set(ev.athlete_means.index) <= set(day.loc[day.team == "TeamA", "athlete_id"])


@pytest.mark.skipif(not (run_xteam.run_t.WORK / "fits").exists(), reason="stage-T fits not present")
def test_analysis_on_stand_in_fits(tmp_path):
    """Stand-ins: every fitted arm = the standard T-14 fit restricted to the scored team -> all model-model contrasts and the
    V2-INC transfer cost are exactly 0; labels computed; no athlete ids in the outputs."""
    import json
    from v2.stage_t import run_t
    for q in run_t.QUARTERS:
        std, _ = run_xteam.team_fold(q, "both")
        preds, metas = run_t.load_arm(q, "T14", std)
        ids = run_t.window_ids(std.eval)
        for d in run_xteam.DIRS:
            fd, _ = run_xteam.team_fold(q, d)
            sel = np.isin(ids, run_t.window_ids(fd.eval))
            for arm in run_xteam.FIT_ARMS:
                for s in run_t.SEEDS:
                    jp, npz = run_xteam.fit_paths(tmp_path, q, d, arm, s)
                    jp.parent.mkdir(parents=True, exist_ok=True)
                    np.savez(npz, prediction=preds[s][sel], window_id=ids[sel])
                    jp.write_text(json.dumps(metas[s] | {"inspect": {"block_usage": {"gt_mean": 1.0}}}))
    pre = {"data": {"final_code_pin": {"passed": True, "files": 11}, "transparency": {"q": True}, "folds": {"f": {"passed": True}},
                    "grids_ok": True, "grids": {}},
           "transparency_fit": {"predictions_identical": True, "max_abs_prediction_diff": 0.0, "fields_identical": {"x": True}}, "passed": True}
    res = run_xteam.analyse(0, pre, tmp_path)
    for n in ("X3: N - V2-INC", "D15: T-28 - V2-INC", "S1 - V2-INC", "transfer: V2-INC cross - standard"):
        assert res["pooled"][f"{n} [primary]"]["mean_delta"] == 0.0
    assert res["pooled"]["X3: N - V2-INC [primary]"]["label"] == "not robust"
    assert set(res["holm"]) == {"X1: V2-INC - V1 final", "X2: V2-INC - 7-day median", "X3: N - V2-INC"}
    text = json.dumps(res) + run_xteam.report(res)
    assert "TeamA-" not in text and "TeamB-" not in text
