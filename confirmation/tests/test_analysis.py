"""End-to-end harness run on synthetic predictions; report order."""
import unittest

import numpy as np

from confirmation import analysis, report
from confirmation import bootstrap as bs
from confirmation.tests._synth import prediction_table


class EndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        pred, elig = prediction_table(n_athletes=20, n_days=40, include_v0=True, seed=2)
        elig.loc[elig.athlete == "TeamZ-19", "code"] = "X5"
        cls.res = analysis.run(pred, elig, replicates=500)

    def test_populations_and_comparisons(self):
        p, g = self.res["populations"]["primary"], self.res["populations"]["ge1"]
        self.assertEqual((p["athletes"], g["athletes"]), (19, 20))
        self.assertEqual(set(p["comparisons"]), {"A", "B", "C", "D", "E_concat", "E_attention"})
        a = p["comparisons"]["A"]
        self.assertLess(a["delta"], 0)
        self.assertAlmostEqual(a["delta"], p["models"]["d64_ridge"] - p["models"]["d16_ridge"], places=12)
        self.assertEqual(p["comparisons"]["E_concat"]["interpretation"], "exploratory (outside the hierarchy)")
        self.assertEqual(self.res["secondary_availability_cutoff"]["status"], "NOT ESTIMABLE")

    def test_deterministic(self):
        pred, elig = prediction_table(n_athletes=8, n_days=20, seed=4)
        r1, r2 = analysis.run(pred, elig, replicates=300), analysis.run(pred, elig, replicates=300)
        self.assertEqual(r1["populations"]["primary"]["comparisons"]["A"]["athlete"],
                         r2["populations"]["primary"]["comparisons"]["A"]["athlete"])

    def test_report_exclusions_before_metrics(self):
        txt = report.render(self.res)
        self.assertLess(txt.index("Exclusion counts"), txt.index("Per-fit metric"))
        self.assertIn("X5", txt)
        self.assertIn("NOT ESTIMABLE", txt)


if __name__ == "__main__":
    unittest.main()
