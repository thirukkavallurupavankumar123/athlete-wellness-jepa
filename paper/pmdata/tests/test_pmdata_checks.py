"""Pre-registered pre-fit checks (protocol §10) and unit tests. No PMData is read here; SoccerMon development data only
(through devdata, date guard in force)."""
from dataclasses import fields

import numpy as np
import pandas as pd
import pytest
import torch

from confirmation import metric
from v2 import data as D
from v2.data.folds import TRAIN_START
from v2.data.normalize import FoldScaler
from v2.models import v1_front
from v2.models.v1_front import V1FinalArm, to_inputs
from v2.stage_ri.frame import rmse_composites

from paper.pmdata import calendar as C
from paper.pmdata import folds as F
from paper.pmdata import model_m1 as M
from paper.pmdata import score as SC


def _eq(a, b):
    a, b = np.asarray(a), np.asarray(b)
    if a.dtype.kind == "f":
        return a.shape == b.shape and np.array_equal(a, b, equal_nan=True)
    return np.array_equal(a, b)


# ---------------------------------------------------------------- check 1: fold / scaler identical to V2 on SoccerMon
@pytest.mark.parametrize("q", list(D.QUARTERS) + ["dev"])
def test_fold_and_scaler_identical_to_v2(real_day, q):
    f = D.fold(q)
    pm = F.PMFold(q, "A", f.train_end, f.eval_start, f.eval_end, inner_days=42, train_start=TRAIN_START)
    v2s = FoldScaler.fit(real_day, f.train_end)
    pms = F.fit_scaler(real_day, pm.train_rows(real_day), f.train_end)
    assert _eq(v2s.mean, pms.mean) and _eq(v2s.scale, pms.scale) and v2s.train_end == pms.train_end
    pd.testing.assert_frame_equal(v2s.athlete_means, pms.athlete_means)
    a, b = D.load_fold(real_day, f, 14), F.load_fold(real_day, pm, 14)
    for ws_a, ws_b in ((a.train, b.train), (a.eval, b.eval)):
        for fl in fields(ws_a):
            assert _eq(getattr(ws_a, fl.name), getattr(ws_b, fl.name)), (q, fl.name)
    assert _eq(a.inner_fit, b.inner_fit) and _eq(a.inner_slice, b.inner_slice)
    assert pm.inner_start == f.inner_start and pm.inner_fit_end == f.inner_fit_end


def test_pm_fold_has_no_lower_bound_and_21_day_inner_slice():
    f = F.PMFold("A-Jan", "A", np.datetime64("2019-12-24"), np.datetime64("2020-01-01"), np.datetime64("2020-01-31"))
    assert f.inner_start == np.datetime64("2019-12-04") and f.inner_fit_end == np.datetime64("2019-11-26")
    d = np.array(["2019-11-05", "2019-12-24", "2019-12-25", "2020-01-31"], "datetime64[D]")
    s = f.segments(d, ["a"] * 4)
    assert s["train"].tolist() == [True, True, False, False] and s["eval"].tolist() == [False, False, False, True]
    with pytest.raises(ValueError, match="purge"):
        F.PMFold("x", "A", np.datetime64("2019-12-26"), np.datetime64("2020-01-01"), np.datetime64("2020-01-31"))
    b = F.PMFold("B1", "B", np.datetime64("2020-03-31"), test_ids=("a",))
    s = b.segments(np.array(["2020-03-03", "2020-03-11", "2020-03-11"], "datetime64[D]"), ["b", "b", "a"])
    assert s["train"].tolist() == [True, True, False] and s["eval"].tolist() == [False, False, True]
    assert s["inner_fit"].tolist() == [True, False, False] and s["inner_slice"].tolist() == [False, True, False]


# ---------------------------------------------------------------- check 2: generalised fusion at K = 2
@pytest.mark.parametrize("mode", ["eval", "train"])
def test_fusion_k2_bit_identical(mode):
    torch.manual_seed(3)
    fu = v1_front.Fusion()
    getattr(fu, mode)()
    g = torch.Generator().manual_seed(5)
    tokens = torch.randn(9, 14, 2, 64, generator=g)
    presence = torch.rand(9, 14, 2, generator=g) > .4
    meta = torch.randn(9, 14, 6, generator=g)
    torch.manual_seed(11); a = fu(tokens, presence, meta)
    torch.manual_seed(11); b = M.fusion_k(fu, tokens, presence, meta)
    assert torch.equal(a, b)


# ---------------------------------------------------------------- check 3: M0/M1 equivalence (a)-(c)
@pytest.fixture(scope="module")
def x27(real_day):
    fd = D.load_fold(real_day, D.fold("2021-Q3"), 14)
    return torch.as_tensor(to_inputs(fd.eval, 14)[:300])


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_m1_init_shares_m0_values_and_rng(seed):
    torch.manual_seed(seed); m0 = V1FinalArm("final"); r0 = torch.get_rng_state()
    torch.manual_seed(seed); m1 = M.M1Arm(seed, "final"); r1 = torch.get_rng_state()
    s0, s1 = m0.state_dict(), m1.state_dict()
    assert set(s0) < set(s1)
    assert all(torch.equal(s0[k], s1[k]) for k in s0)
    assert sorted(set(s1) - set(s0)) == sorted(k for k in s1 if "modality_fitbit" in k)
    assert torch.equal(r0, r1)
    n = lambda m: sum(p.numel() for p in m.parameters_to_train())  # noqa: E731
    assert n(m0) == 73_351 and n(m1) == 76_007


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_m1_without_fitbit_equals_m0(seed, x27):
    torch.manual_seed(seed); m1 = M.M1Arm(seed, "final")
    m0 = V1FinalArm("final")
    m0.load_state_dict({k: v for k, v in m1.state_dict().items() if "modality_fitbit" not in k})
    m0.eval(); m1.eval()
    x39 = torch.cat([x27, torch.zeros(len(x27), 14, 12)], -1)
    with torch.no_grad():
        a, b = m0(x27), m1(x39)
    assert torch.equal(a["context"], b["context"]) and torch.equal(a["prediction"], b["prediction"])


def test_m1_uses_fitbit_and_recipe_patch_restores(x27):
    from v2.models import recipe
    torch.manual_seed(0); m1 = M.M1Arm(0, "final"); m1.eval()
    x39 = torch.cat([x27, torch.zeros(len(x27), 14, 12)], -1)
    y = x39.clone(); y[:, -1, 27] = 1.0; y[:, -1, 33] = 1.0
    with torch.no_grad():
        assert not torch.equal(m1(x39)["prediction"], m1(y)["prediction"])
    before = (recipe.V1FinalArm, recipe.to_inputs)
    with M.as_m1(0, lambda ws: np.zeros((len(ws), 14, 12), np.float32)):
        assert isinstance(recipe.V1FinalArm(), M.M1Arm)
    assert (recipe.V1FinalArm, recipe.to_inputs) == before


# ---------------------------------------------------------------- units: training aggregation, Fitbit windows, metric
def test_training_aggregation_matches_soccermon_rules(tmp_path):
    p = tmp_path / "x"; (p / "pmsys").mkdir(parents=True)
    pd.DataFrame({"end_date_time": ["2019-11-05T10:00:00Z", "2019-11-05T12:00:00Z", "2019-11-06T10:00:00Z",
                                    "2019-11-07T10:00:00Z", "2019-11-07T23:30:00Z"],
                  "activity_names": ["[]"] * 5, "perceived_exertion": [6, 3, np.nan, 5, 7],
                  "duration_min": [30, 60, 40, np.nan, 20]}).to_csv(p / "pmsys" / "srpe.csv", index=False)
    a = C._training(p)
    d5, d6, d7 = (pd.Timestamp(x) for x in ("2019-11-05", "2019-11-06", "2019-11-07"))
    assert a.loc[d5, "session_count"] == 2 and a.loc[d5, "reported_duration_min"] == 90
    assert a.loc[d5, "duration_weighted_rpe"] == pytest.approx((30 * 6 + 60 * 3) / 90)
    assert not a.loc[d6, "rpe_valid"] and np.isnan(a.loc[d6, "duration_weighted_rpe"])     # positive duration, no RPE
    assert not a.loc[d7, "duration_valid"] and np.isnan(a.loc[d7, "reported_duration_min"])
    assert pd.Timestamp("2019-11-08") in a.index                                            # 23:30Z -> 00:30 Oslo


def test_fitbit_windows_use_only_history_days():
    day = pd.DataFrame({"pos": np.r_[np.arange(20), np.arange(20)]})
    z = np.arange(40 * 6, dtype=float).reshape(40, 6); m = np.ones((40, 6), bool)
    w = F.fitbit_windows(day, [19, 25], z, m)
    assert w.shape == (2, 14, 12)
    assert np.array_equal(w[0, :, 0], z[5:19, 0]) and w[0, :, 6:].all()                    # rows u-14..u-1 only
    assert (w[1, :9] == 0).all() and np.array_equal(w[1, 9:, 0], z[20:25, 0])               # nothing from athlete 1


def test_fitbit_scaler_and_clip():
    raw = np.array([[1., np.nan], [3., np.nan], [100., 5.]])
    s = F.FitbitScaler.fit(raw, np.array([True, True, False]))
    assert s.mean[0] == 2 and s.scale[0] == 1 and s.mean[1] == 0 and s.scale[1] == 1 and s.n_train.tolist() == [2, 0]
    z, m = s.transform(raw)
    assert z[2, 0] == 5.0 and m.tolist() == [[True, False], [True, False], [True, True]] and z[0, 1] == 0


def test_composites_match_frozen_metric():
    rng = np.random.default_rng(0)
    y, p = rng.integers(1, 6, (200, 7)).astype(float), rng.normal(3, 1, (200, 7))
    ids = rng.choice(["a", "b", "c", "d"], 200); sd = rng.uniform(.5, 2, 7)
    err = {"abs": np.abs(p - y) / sd, "sq": (p - y) ** 2 / sd ** 2}
    c = SC.composites(ids, err, ["a", "b", "c", "d"])
    _, ref = metric.athlete_composites(y, p, ids, sd)
    assert np.allclose(c["primary"], ref, rtol=0, atol=1e-12)
    assert np.isclose(c["primary"].mean(), metric.score(y, p, ids, sd), rtol=0, atol=1e-12)
    assert np.allclose(c["secondary"], rmse_composites(y, p, ids, sd)[1], rtol=0, atol=1e-12)


def test_sign_thresholds():
    assert [SC.sign_critical(n) for n in (12, 13, 14, 15, 16)] == [10, 10, 11, 12, 12]
    assert SC.sign_p(11, 16) == pytest.approx(0.1051, abs=1e-4) and SC.sign_p(12, 16) == pytest.approx(0.0384, abs=1e-4)


def test_verdict_rules():
    c = {"ci": [-.03, -.01], "favour_first": 12, "favour_second": 4, "sign_critical": 12}
    assert SC.verdict(c, [-.01, -.02, .01])[0] == "robust: first better"
    assert SC.verdict(c, [-.01, .02, .01])[0] == "favourable to first, not robust"
    assert SC.verdict(c | {"favour_first": 11}, [-.01, -.02, -.01])[0] == "favourable to first, not robust"
    assert SC.verdict(c | {"ci": [-.01, .01]}, [-1, -1, -1])[0] == "inconclusive"
    assert SC.verdict(c, [-.01] * 4, robust_allowed=False)[0].startswith("descriptive")
