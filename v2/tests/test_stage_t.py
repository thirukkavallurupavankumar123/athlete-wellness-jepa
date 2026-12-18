"""Stage-T runner and statistics (no stage-T scoring: the analysis path is exercised on stand-in fits copied from R0)."""
import dataclasses
import json
import subprocess
import sys

import numpy as np
import pytest

from confirmation import bootstrap as bs
from confirmation import metric
from v2 import data as D
from v2.models import readout as R
from v2.models import recipe
from v2.stage_t import run_t
from v2.stage_t import stats as S

QUIET = lambda *a: None  # noqa: E731


# ---------------------------------------------------------------- A1 choice of H*
@pytest.mark.parametrize("inner,expected", [
    ({7: .540, 14: .539, 28: .5385}, 7),         # gains below the margin
    ({7: .540, 14: .538, 28: .537}, 14),         # 14 beats 7 by exactly 0.002; 28 beats 14 by only 0.001
    ({7: .540, 14: .538, 28: .536}, 28),         # chain 7 -> 14 -> 28
    ({7: .540, 14: .5395, 28: .537}, 28),        # 14 rejected; 28 beats the current choice (7) by 0.003
    ({7: .540, 14: .530, 28: .531}, 14),         # 28 worse than 14
    ({7: .530, 14: .540, 28: .5285}, 7),         # 28 beats 7 by only 0.0015
])
def test_choose_history(inner, expected):
    h, steps = S.choose_history(inner)
    assert h == expected and len(steps) == 2


# ---------------------------------------------------------------- bootstrap = robustness_dev statistics
def test_ci_and_combined_equal_robustness_dev():
    from diagnostics import lib
    from experiments.robustness_dev import run as rd
    g = np.random.default_rng(0)
    blocks, perq = {}, {}
    for i, q in enumerate(run_t.QUARTERS):
        ath = sorted(g.choice([f"A{k:02d}" for k in range(40)], 25 + i, replace=False))
        dlt = g.normal(-.005, .03, len(ath))
        c = S.ci(dlt, S.multiplicities(len(ath)))
        assert c == rd._ci(lib.ci(dlt, lib.multiplicities(len(ath))))
        perq[q] = {"athletes": ath, "athlete_delta": dlt, "delta": float(dlt.mean()), "ci": c}
        blocks[q] = {"populations": {"primary": {"athletes": ath, "comparisons": {"x": {"athlete_delta": dlt.tolist(),
                                                                                          "delta": float(dlt.mean()), "ci": c}}}}}
    mine = S.combined(perq, confirmatory=True)
    ref = rd.combined(blocks, "primary", comparisons=[("x", None, None)])["x"]
    assert mine["combined_ci"] == ref["combined_ci"] and mine["mean_delta"] == ref["mean_delta"]
    assert mine["quarters_favouring_first"] == ref["blocks_favouring_first"] and mine["label"] == ref["label"]
    assert S.combined(perq)["label"] == "descriptive"


def test_robust_label_rule():
    one = lambda d: {"athletes": [f"A{k}" for k in range(30)], "athlete_delta": np.full(30, d) + np.linspace(-.001, .001, 30),  # noqa: E731
                     "delta": d, "ci": [0, 0]}
    assert S.combined({q: one(-.01) for q in run_t.QUARTERS}, True)["label"] == "robust"
    mixed = {q: one(d) for q, d in zip(run_t.QUARTERS, (-.02, -.02, .001, .001))}
    assert S.combined(mixed, True)["label"] == "not robust"                  # only 2/4 quarters favour
    assert S.combined({q: one(.01) for q in run_t.QUARTERS}, True)["label"] == "not robust (comparator better)"


# ---------------------------------------------------------------- A4 swing rules
def test_swing_rules_and_bin_stats():
    g = np.random.default_rng(1)
    n = 300
    ids = np.array([f"A{i % 13}" for i in range(n)])
    y, base, p = g.normal(5, 1.5, (n, 7)), g.normal(5, 1, (n, 7)), g.normal(5, 1, (n, 7))
    sd = np.linspace(.8, 1.6, 7)
    s = np.abs(y - base) / sd
    assert np.array_equal(S.sd_rule(y, base, sd), (s >= 1).astype(int))
    yt, bt = g.normal(5, 1.5, (500, 7)), g.normal(5, 1, (500, 7))
    thr = S.tercile_thresholds(yt, bt, sd)
    assert np.allclose(thr, np.quantile(np.abs(yt - bt) / sd, [1 / 3, 2 / 3], axis=0))
    lab = S.tercile_rule(y, base, sd, thr)
    assert np.array_equal(lab == 2, s > thr[1]) and np.array_equal(lab == 0, s <= thr[0])
    # rule 3 = diagnostics/run_diagnostics.py §4b
    w = (np.abs(y - base) / sd).mean(1)
    q = np.quantile(w, [1 / 3, 2 / 3])
    lab3, q3 = S.v1_window_rule(y, base, sd)
    assert np.array_equal(q3, q) and np.array_equal(lab3[:, 0], np.where(w <= q[0], 0, np.where(w <= q[1], 1, 2)))
    # one bin holding every cell reproduces the primary metric; shares sum to one
    one = S.bin_stats(y, p, ids, sd, np.zeros((n, 7), int), 1)[0]
    assert np.isclose(one["mae"], metric.score(y, p, ids, sd), rtol=0, atol=1e-12) and one["share_of_error"] == 1.0
    st = S.bin_stats(y, p, ids, sd, lab, 3)
    assert np.isclose(sum(b["share_of_error"] for b in st), 1) and sum(b["cells"] for b in st) == n * 7


# ---------------------------------------------------------------- in-sample flag leaves outputs unchanged
def test_in_sample_flag_keeps_readout_outputs_identical():
    g = np.random.default_rng(2)
    ids, idv, idf = (np.array([f"A{i % k}" for i in range(m)]) for k, m in ((9, 300), (7, 120), (11, 400)))
    sel = {"Z_fit": g.normal(size=(300, 64)), "y_fit": g.normal(5, 1.5, (300, 7)), "ids_fit": ids, "b_fit": g.normal(5, 1, (300, 7)),
           "Z_eval": g.normal(size=(120, 64)), "y_eval": g.normal(5, 1.5, (120, 7)), "ids_eval": idv, "b_eval": g.normal(5, 1, (120, 7))}
    fin = {"Z_fit": g.normal(size=(400, 64)), "y_fit": g.normal(5, 1.5, (400, 7)), "ids_fit": idf, "b_fit": g.normal(5, 1, (400, 7)),
           "Z_eval": g.normal(size=(90, 64)), "b_eval": g.normal(5, 1, (90, 7))}
    sd = np.linspace(.8, 1.6, 7)
    a = R.mlp_blend_readout(sel, fin, sd)
    b = R.mlp_blend_readout(sel, fin, sd, in_sample=True)
    assert a[0] == b[0] and np.array_equal(a[2], b[2]) and all(a[1][k] == b[1][k] for k in a[1])
    assert np.isfinite(b[1]["inner_fit_score"]) and np.isfinite(b[1]["train_score"])


def test_in_sample_flag_keeps_fit_identical(real_day):
    recipe.set_determinism()
    q4 = D.load_fold(real_day, D.fold("2020-Q4"))
    rng = np.random.default_rng(1)
    keep = np.sort(np.r_[rng.choice(np.flatnonzero(q4.inner_fit), 600, replace=False),
                         np.flatnonzero(q4.inner_slice)[::5], np.flatnonzero(~q4.inner_fit & ~q4.inner_slice)[::5]])
    small = dataclasses.replace(q4, train=q4.train.subset(keep), eval=q4.eval.subset(np.arange(0, len(q4.eval), 7)),
                                inner_fit=q4.inner_fit[keep], inner_slice=q4.inner_slice[keep])
    p1, m1 = recipe.fit_v1_final(small, 14, seed=1, max_epochs=3, log=QUIET)
    p2, m2 = recipe.fit_v1_final(small, 14, seed=1, max_epochs=3, log=QUIET, in_sample=True)
    assert np.array_equal(p1, p2) and all(m1[k] == m2[k] for k in m1)
    assert m2["train_inner_gap"] == m2["inner_score"] - m2["inner_fit_score"]


# ---------------------------------------------------------------- write guard (separate process: audit hooks are permanent)
def test_write_guard(tmp_path):
    allowed = run_t.ROOT / "v2" / "_work" / "guard_test"
    code = f"""
import sys; sys.path.insert(0, {str(run_t.ROOT)!r})
from pathlib import Path
from v2.stage_t import run_t
c = run_t.install_guard({str(allowed)!r})
Path({str(allowed)!r}).mkdir(parents=True, exist_ok=True)
open({str(allowed / 'ok.txt')!r}, 'w').write('x')
open({str(tmp_path / 'outside_repo.txt')!r}, 'w').write('x')
for target in ({str(run_t.ROOT / 'v2' / 'guard_forbidden.txt')!r}, {str(run_t.ROOT / 'v2' / 'predictions_test.npz')!r}):
    try:
        open(target, 'w').write('x'); print('WROTE', target)
    except PermissionError:
        pass
print('denied', c['denied'])
"""
    try:
        r = subprocess.run([sys.executable, "-B", "-c", code], capture_output=True, text=True, timeout=120)
        assert r.stdout.strip().endswith("denied 2"), r.stdout + r.stderr
        assert not (run_t.ROOT / "v2" / "guard_forbidden.txt").exists()
    finally:
        for f in (allowed / "ok.txt",):
            f.unlink(missing_ok=True)
        if allowed.exists():
            allowed.rmdir()


# ---------------------------------------------------------------- gate + analysis + report on stand-in fits
@pytest.mark.skipif(not (run_t.R0 / "2021-Q3" / "aux_0.3_seed2.npz").exists(), reason="R0 fit caches not present")
def test_gate_analysis_and_report_on_stand_in_fits(tmp_path, monkeypatch):
    """Stand-in T-7/T-14/T-28 caches = copies of the R0 V1-final fits (with in-sample fields added). The gate must
    pass with zero differences; the analysis and report must run, and the committed outputs carry no athlete ids."""
    monkeypatch.setattr(run_t, "WORK", tmp_path)
    for q in run_t.QUARTERS:
        for s in run_t.SEEDS:
            meta = json.loads((run_t.R0 / q / f"aux_0.3_seed{s}.json").read_text())
            meta.update(inner_fit_score=meta["inner_score"] - .01, train_score=meta["inner_score"] - .02, train_inner_gap=.01)
            with np.load(run_t.R0 / q / f"aux_0.3_seed{s}.npz") as z:
                p, wid = z["prediction"], np.array([w.rsplit("|", 1)[0] for w in z["window_id"]])
            for h in run_t.HS:
                jp, npz = run_t.fit_paths(tmp_path, q, h, s)
                jp.parent.mkdir(parents=True, exist_ok=True)
                np.savez(npz, prediction=p, window_id=wid)
                jp.write_text(json.dumps({**meta, "inner_score": meta["inner_score"] + (h - 7) * 1e-4}))
    g = run_t.gate()
    assert g["passed"] and all(v["delta_quarter_mean"] == 0 and all(v["selection_identical"]) for v in g["quarters"].values())
    out = run_t.analyse(0, g)
    assert out["selection"]["h_star"] == 7 and out["confirmatory_contrast"] is None and not out["promoted"]
    assert all(c["label"] == "descriptive" for c in out["combined"].values())
    assert out["combined"]["T7 - V1 final (fidelity)"]["mean_delta"] == 0
    text = json.dumps(out) + run_t.report(out)
    assert "TeamA-" not in text and "TeamB-" not in text
