"""Stage DC: C3 median recovery, C4 grids and rounding, the 16D concat latent through the D2 readout, and the runner's
checks and analysis path on stand-in fits (no stage-DC scoring)."""
import json

import numpy as np
import pytest

from v2 import data as D
from v2.data.normalize import rolling_mean_7d
from v2.models import readout as R
from v2.models import recipe
from v2.stage_d import run_d
from v2.stage_dc import run_dc
from v2.stage_t import run_t


@pytest.fixture(scope="module", autouse=True)
def determinism():
    recipe.set_determinism()


@pytest.fixture(scope="module")
def folds(real_day):
    return {q: D.load_fold(real_day, D.fold(q)) for q in run_t.QUARTERS}


# ---------------------------------------------------------------- C3
def test_recovered_raw_reproduces_the_7_day_mean_everywhere(folds):
    for fd in folds.values():
        for ws in (fd.train, fd.eval):
            h = run_dc.recovered_raw7(ws, fd.scaler)
            assert np.all(np.isnan(h) | (np.round(h * 12) / 12 == h))
            m = rolling_mean_7d(h, ws.athlete_id.astype(str), fd.scaler)
            assert np.abs(m - ws.baseline_raw).max() < 1e-9


def test_median_by_hand_with_fallback(folds):
    fd = folds["2021-Q2"]
    ws = fd.eval
    med = run_dc.rolling_median_7d(ws, fd.scaler)
    h = run_dc.recovered_raw7(ws, fd.scaler)
    fb = fd.scaler.fallback(ws.athlete_id.astype(str))
    for i in range(0, len(ws), 37):
        for k in range(7):
            v = h[i, :, k][np.isfinite(h[i, :, k])]
            assert med[i, k] == (np.median(v) if len(v) else fb[i, k])
    assert np.isfinite(med).all()


# ---------------------------------------------------------------- C4
def test_response_grids_and_rounding():
    y = np.c_[np.tile(np.arange(1., 11.), 3)[:30], np.r_[np.tile([1., 2., 3., 5.], 7), 4., 4.],
              np.r_[np.arange(4., 9.5, .5), np.full(19, 7.)]]
    g = run_dc.response_grids(y)
    assert np.array_equal(g[0], np.arange(1., 11.)) and np.array_equal(g[1], np.arange(1., 6.)) and np.array_equal(g[2], np.arange(4., 9.5, .5))
    p = np.array([[0.2, 2.5, 4.74], [10.9, 2.51, 6.25], [3.0, 5.7, 7.0]])
    r = run_dc.round_to_grid(p, g)
    assert np.array_equal(r, [[1., 2., 4.5], [10., 3., 6.], [3., 5., 7.]])      # ties (2.5, 6.25) go down; on-grid unchanged


def test_real_grids(folds):
    g = run_dc.response_grids(folds["2020-Q4"].train.y_raw)
    assert [(x[0], x[-1], x[1] - x[0]) for x in g] == [(1, 10, 1), (1, 5, 1), (2, 12, .5), (1, 5, 1), (1, 5, 1), (1, 5, 1), (1, 5, 1)]


# ---------------------------------------------------------------- C2 latent through the D2 readout
def test_16d_latent_feeds_d2_readout():
    g = np.random.default_rng(0)
    z, ze = g.normal(size=(500, 16)), g.normal(size=(120, 16))
    ids = np.array([f"A{i % 10}" for i in range(500)])
    y = z[:, :7] + g.normal(3, 1, (500, 7)); b = y + g.normal(0, 1, (500, 7))
    sel = {"Z_fit": z[:350], "y_fit": y[:350], "ids_fit": ids[:350], "b_fit": b[:350],
           "Z_eval": z[350:], "y_eval": y[350:], "ids_eval": ids[350:], "b_eval": b[350:]}
    fin = {"Z_fit": z, "y_fit": y, "ids_fit": ids, "b_fit": b, "Z_eval": ze, "b_eval": g.normal(3, 1, (120, 7))}
    r1 = R.gated_readout(sel, fin, np.ones(7), loss="mae", max_epochs=8)
    r2 = R.gated_readout(sel, fin, np.ones(7), loss="mae", max_epochs=8)
    assert np.array_equal(r1[2], r2[2]) and r1[2].shape == (120, 7)


# ---------------------------------------------------------------- runner on stand-ins
@pytest.mark.skipif(not ((run_t.WORK / "fits" / "2021-Q3" / "T7_seed2.npz").exists() and
                         (run_d.WORK / "readouts" / "2021-Q3" / "D2_seed2.npz").exists()), reason="fit caches not present")
def test_checks_and_analysis_on_stand_in_fits(tmp_path, monkeypatch):
    """C1 stand-in = T-7 fits, C2 stand-in = R0 concat fits: checks pass, decomposition adds up, no athlete ids; a perturbed
    copy fails the check."""
    monkeypatch.setattr(run_dc, "WORK", tmp_path)
    for q in run_t.QUARTERS:
        for s in run_t.SEEDS:
            jp, npz = run_t.fit_paths(run_t.WORK, q, 7, s)
            meta = json.loads(jp.read_text())
            with np.load(npz) as z:
                wid = z["window_id"]
            cj = json.loads((run_t.R0 / q / f"concat_seed{s}.json").read_text())
            with np.load(run_t.R0 / q / f"concat_seed{s}.npz") as z:
                cp = z["prediction"]
            for ctrl, p, m in (("C1", np.load(npz)["prediction"], meta),
                               ("C2", cp, {"epochs": cj["best_epoch"], "inner_score_plain": cj["inner_score"]})):
                ej, en = run_dc.paths(tmp_path, "encoders", q, ctrl, s)
                ej.parent.mkdir(parents=True, exist_ok=True)
                np.savez(en, prediction=p, window_id=wid); ej.write_text(json.dumps(m))
                rj, rn = run_dc.paths(tmp_path, "readouts", q, ctrl, s)
                rj.parent.mkdir(parents=True, exist_ok=True)
                np.savez(rn, prediction=p, window_id=wid)
                rj.write_text(json.dumps({"stop_epoch": 5, "inner_score": .5, "alpha_final": [.5] * 7, "latent_dim": 64 if ctrl == "C1" else 16,
                                          "seconds": 1.}))
    pre = run_dc.precheck(tmp_path)
    assert pre["passed"] and len(pre["C1"]) == 12 and len(pre["C2"]) == 12
    res = run_dc.analyse(0, pre)
    assert res["decomposition_adds_up"]
    assert abs(res["mean_over_quarters"]["C1"]["score"] - res["mean_over_quarters"]["v1_final"]["score"]) < 1e-15
    assert all(c["label"] == "descriptive" for c in res["combined"].values())
    text = json.dumps(res) + run_dc.report(res)
    assert "TeamA-" not in text and "TeamB-" not in text
    en = run_dc.paths(tmp_path, "encoders", "2021-Q1", "C2", 2)[1]
    with np.load(en) as z:
        p, w = z["prediction"].copy(), z["window_id"]
    p[3, 2] = np.nextafter(p[3, 2], -np.inf)
    np.savez(en, prediction=p, window_id=w)
    assert not run_dc.precheck(tmp_path)["passed"]
