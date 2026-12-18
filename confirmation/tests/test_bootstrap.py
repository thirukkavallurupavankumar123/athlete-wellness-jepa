"""Equal-athlete weighting with multiplicity, shared draws, crossed >= athlete-only, and coverage."""
import json
import unittest

import numpy as np

from confirmation import bootstrap as bs
from confirmation._frozen import ROOT


def calibrated():
    c = json.loads((ROOT / "confirmation_prep" / "precision_calibrated.json").read_text())
    return c["components"]


def simulate(rng, comp, N=25, days=150, completeness=0.7, delta=-0.005, calendar_scale=1.0, weekly=False):
    """Per-window composites under d_it = Delta + a_i + c_t + e_it (calibrated components)."""
    phi_w, phi_c = comp["phi_w"], comp["phi_c"]
    a = rng.normal(0, np.sqrt(comp["tau2"]), N)
    s2c = comp["s2c"] * calendar_scale
    if weekly:
        c = np.repeat(rng.normal(0, np.sqrt(s2c), days // 7 + 1), 7)[:days]
    else:
        c = np.zeros(days)
        c[0] = rng.normal(0, np.sqrt(s2c))
        for t in range(1, days):
            c[t] = phi_c * c[t - 1] + rng.normal(0, np.sqrt(s2c * (1 - phi_c ** 2)))
    e = np.zeros((N, days))
    e[:, 0] = rng.normal(0, np.sqrt(comp["s2w"]), N)
    for t in range(1, days):
        e[:, t] = phi_w * e[:, t - 1] + rng.normal(0, np.sqrt(comp["s2w"] * (1 - phi_w ** 2)), N)
    keep = rng.random((N, days)) < completeness
    ai, ti = np.nonzero(keep)
    d = delta + a[ai] + c[ti] + e[ai, ti]
    base = 0.59 + rng.normal(0, 0.05, N)[ai] + rng.normal(0, 0.1, ai.size)
    return ai, ti, base + d, base


class Weighting(unittest.TestCase):
    def test_equal_athlete_with_multiplicity(self):
        comp = {"f": np.array([1.0, 2.0, 4.0])}
        m = np.array([[2, 0, 1], [1, 1, 1], [0, 0, 3]])
        np.testing.assert_allclose(bs.athlete_bootstrap(comp, m)["f"], [(2 + 4) / 3, 7 / 3, 4.0])

    def test_athletes_weighted_equally_not_by_window_count(self):
        ai = np.array([0] * 100 + [1] * 2)
        comp = np.array([1.0] * 100 + [3.0] * 2)
        ones = np.ones((1, 2), dtype=int)
        out, _ = bs.crossed_bootstrap({"f": comp}, ai, np.zeros(102, int), 2, 1, ones, np.ones((1, 1), int))
        self.assertAlmostEqual(float(out["f"][0]), 2.0)

    def test_shared_draws_and_crossed_reduces_to_athlete_with_one_week(self):
        rng = np.random.default_rng(5)
        ai = np.repeat(np.arange(8), 10)
        f1, f2 = rng.random(80), rng.random(80)
        am, wm = bs.crossed_multiplicities(8, 1, 500)
        np.testing.assert_array_equal(am, bs.athlete_multiplicities(8, 500))
        cr, diag = bs.crossed_bootstrap({"f1": f1, "f2": f2}, ai, np.zeros(80, int), 8, 1, am, wm)
        comps = {"f1": np.array([f1[ai == i].mean() for i in range(8)]), "f2": np.array([f2[ai == i].mean() for i in range(8)])}
        ab = bs.athlete_bootstrap(comps, am)
        np.testing.assert_allclose(cr["f1"], ab["f1"], atol=1e-12)
        np.testing.assert_allclose(cr["f2"] - cr["f1"], ab["f2"] - ab["f1"], atol=1e-12)
        self.assertEqual(diag["fraction_draws_with_athlete_dropout"], 0.0)

    def test_dropout_fraction_reported(self):
        ai = np.array([0, 0, 1])
        wi = np.array([0, 1, 1])     # athlete 1 only appears in week 1
        am, wm = bs.crossed_multiplicities(2, 2, 2000)
        _, diag = bs.crossed_bootstrap({"f": np.array([1.0, 2.0, 3.0])}, ai, wi, 2, 2, am, wm)
        self.assertGreater(diag["fraction_draws_with_athlete_dropout"], 0.1)


class Crossed(unittest.TestCase):
    def test_crossed_never_narrower_with_calendar_variance(self):
        comp = calibrated()
        for k, scale in [(k, s) for s in (1.0, 60.0) for k in range(15)]:   # calibrated and inflated calendar variance
            rng = np.random.default_rng(100 + k + int(scale))
            ai, ti, c64, c16 = simulate(rng, comp, N=25, days=140, calendar_scale=scale, weekly=True)
            wi = ti // 7
            N, K = 25, int(wi.max()) + 1
            am, wm = bs.crossed_multiplicities(N, K, 2000, seed=1729 + k)
            comps = {"64": np.array([c64[ai == i].mean() for i in range(N)]), "16": np.array([c16[ai == i].mean() for i in range(N)])}
            ab = bs.athlete_bootstrap(comps, am)
            cr, _ = bs.crossed_bootstrap({"64": c64, "16": c16}, ai, wi, N, K, am, wm)
            ha = bs.interval(ab["64"] - ab["16"])["half_width"]
            hc = bs.interval(cr["64"] - cr["16"])["half_width"]
            self.assertGreaterEqual(hc, ha, f"dataset {k}: crossed {hc:.5f} < athlete {ha:.5f}")


class Coverage(unittest.TestCase):
    def test_athlete_bootstrap_coverage_near_95(self):
        comp, delta, studies, R = calibrated(), -0.005, 500, 2000
        hits = 0
        for s in range(studies):
            rng = np.random.default_rng(10_000 + s)
            ai, ti, c64, c16 = simulate(rng, comp, N=25, days=150, delta=delta)
            comps = {"64": np.bincount(ai, c64) / np.bincount(ai), "16": np.bincount(ai, c16) / np.bincount(ai)}
            b = bs.athlete_bootstrap(comps, bs.athlete_multiplicities(25, R, seed=1729 + s))
            ci = bs.interval(b["64"] - b["16"])
            hits += ci["lower"] <= delta <= ci["upper"]
        cov = hits / studies
        print(f"\n[coverage] {studies} studies, N=25, 150 days, R={R}: {cov:.3f}")
        self.assertGreaterEqual(cov, 0.92)
        self.assertLessEqual(cov, 0.98)


if __name__ == "__main__":
    unittest.main()
