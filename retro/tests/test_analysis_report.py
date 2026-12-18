"""Analysis wiring and the fixed report template, on synthetic predictions only (fixed seeds)."""
import unittest

import numpy as np

from retro import analysis, labels as lb, report

FITS = ([f"d{d}_ridge_e{e}" for d in (16, 64) for e in (0, 1, 2)] +
        [f"d{d}_mlp_e{e}_p{p}" for d in (16, 64) for e in (0, 1, 2) for p in (0, 1, 2)] +
        ["rolling_mean_7d", "persistence"] + [f"v0_{k}_both_s{s}" for k in ("concat", "attention", "gru") for s in (0, 1, 2)])


def synthetic(n_athletes=20, n_days=40, effect64=-0.15, seed=0):
    rng = np.random.default_rng(seed)
    ids = np.repeat([f"Z-{a:02d}" for a in range(n_athletes)], n_days)
    ids[:n_days - 5] = "Z-short"          # one athlete with 5... windows below 14 after relabel
    dates = np.tile(np.datetime64("2021-10-08") + np.arange(n_days), n_athletes)
    y = rng.normal(5, 1, (len(ids), 7))
    preds = {}
    for f in FITS:
        scale = 0.8 + (effect64 if f.startswith("d64") else 0.0) + rng.normal(0, 0.01)
        preds[f] = y + rng.normal(0, 1, y.shape) * scale
    return y, preds, ids, dates, np.ones(7)


class Analysis(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        y, preds, ids, dates, sd = synthetic()
        cls.res, cls.ath = analysis.analyse(y, preds, ids, dates, sd, replicates=300, seed=1729)
        cls.inputs = (y, preds, ids, dates, sd)

    def test_populations(self):
        p, s = self.res["primary_ge1"], self.res["sensitivity_ge14"]
        self.assertEqual(p["athletes"], 21)
        self.assertEqual(s["excluded_lt14"]["athletes"], 1)
        self.assertEqual(s["athletes"], 20)
        self.assertEqual(p["windows"] - s["windows"], s["excluded_lt14"]["windows"])

    def test_all_contrasts_and_retention(self):
        c = self.res["primary_ge1"]["contrasts"]
        self.assertEqual(set(c), set(analysis.CONTRASTS))
        for k in ("A", "C"):
            self.assertAlmostEqual(c[k]["retention_ratio"], c[k]["delta"] / lb.dev_delta(k))
        self.assertEqual(c["A"]["primary_label"], lb.ADV_64)        # strong synthetic 64D effect
        self.assertFalse(c["A"]["did_not_reproduce"])

    def test_seed_aggregation_is_metric_level(self):
        p = self.res["primary_ge1"]
        self.assertAlmostEqual(p["models"]["d64_ridge"], np.mean([p["per_fit"][f"d64_ridge_e{e}"] for e in (0, 1, 2)]))
        mlp = np.mean([np.mean([p["per_fit"][f"d16_mlp_e{e}_p{q}"] for q in (0, 1, 2)]) for e in (0, 1, 2)])
        self.assertAlmostEqual(p["models"]["d16_mlp"], mlp)
        self.assertAlmostEqual(p["contrasts"]["A"]["delta"], p["models"]["d64_ridge"] - p["models"]["d16_ridge"])

    def test_athlete_level_kept_separate(self):
        self.assertEqual(len(self.ath["primary_ge1"]["delta"]["A"]), 21)
        self.assertNotIn("athletes", self.res["primary_ge1"]["contrasts"]["A"]["per_athlete_delta"])

    def test_refuses_non_test_dates(self):
        y, preds, ids, dates, sd = self.inputs
        with self.assertRaises(ValueError):
            analysis.population(y, preds, ids, dates - np.timedelta64(30, "D"), sd, replicates=10)

    def test_report_renders_and_states_negative_result(self):
        pc = {"passed": True, "tolerance": 1e-6, "windows": 1671, "athletes": 45, "keys_equal_v0_manifest": True,
              "rows": [{"name": "x", "new": 0.5, "reference": 0.5, "abs_diff": 0.0, "pass": True}]}
        win = {"candidate_calendar_rows": 10, "athletes_with_calendar_rows": 2, "by_reason": {"eligible": 8}}
        text = report.render({"pipeline_check": pc, "windows": win, "populations": self.res,
                              "consistency": {"max_abs_diff": 0.0, "pass": True}})
        for heading in ("## A. Development-validation evidence", "## B. Previously exposed test evidence", "## C. Confirmation status"):
            self.assertIn(heading, text)
        self.assertIn(report.SECTION_C, text)
        self.assertNotIn(lb.NEGATIVE_SENTENCE, text)    # synthetic 64D advantage
        self.assertNotIn(lb.UNCLEAR_SENTENCE, text)
        y, preds, ids, dates, sd = self.inputs
        null = {f: (p if not f.startswith("d64") else preds[f.replace("d64", "d16")]) for f, p in preds.items()}
        res, _ = analysis.analyse(y, null, ids, dates, sd, replicates=200)
        text = report.render({"pipeline_check": pc, "windows": win, "populations": res, "consistency": {"max_abs_diff": 0.0, "pass": True}})
        stmt = res["primary_ge1"]["contrasts"]["A"]["reproduction_statement"]
        self.assertIn(stmt, (lb.NEGATIVE_SENTENCE, lb.UNCLEAR_SENTENCE))
        self.assertIn(f"- A: {stmt if stmt.endswith('.') else stmt + '.'}", text)

    def test_report_prints_each_statement_by_label(self):
        import copy
        pc = {"passed": True, "tolerance": 1e-6, "windows": 1, "athletes": 1, "keys_equal_v0_manifest": True, "rows": []}
        win = {"candidate_calendar_rows": 1, "athletes_with_calendar_rows": 1, "by_reason": {"eligible": 1}}
        cases = ((-0.03, -0.01, -0.02, None), (-0.02, 0.01, -0.01, lb.UNCLEAR_SENTENCE),
                 (-0.01, 0.01, 0.0, lb.NEGATIVE_SENTENCE), (0.01, 0.03, 0.02, lb.NEGATIVE_SENTENCE))
        for lo, up, d, expected in cases:
            res = copy.deepcopy(self.res)
            lab = lb.label(d, {"lower": lo, "upper": up}, {"lower": -1, "upper": 1})
            for pop in res.values():
                pop["contrasts"]["A"].update(delta=d, **lab, reproduction_statement=lb.reproduction_statement(lab))
            text = report.render({"pipeline_check": pc, "windows": win, "populations": res})
            a_lines = {l for l in text.splitlines() if l.startswith("- A: ") and "Delta_test" not in l}
            if expected is None:
                self.assertEqual(a_lines, set())
            else:
                self.assertEqual(a_lines, {f"- A: {expected if expected.endswith('.') else expected + '.'}"})


class Wording(unittest.TestCase):
    def test_reserved_words_refused(self):
        for bad in ("Confirmed", "result confirmed", "untouched data", "an independent test"):
            with self.assertRaises(report.WordingError):
                report.check_wording(f"line\n{bad}\n")

    def test_section_c_statement_allowed(self):
        self.assertTrue(report.check_wording(report.SECTION_C + "\nconfirmation is unavailable\n"))


if __name__ == "__main__":
    unittest.main()
