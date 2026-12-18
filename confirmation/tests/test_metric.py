"""Equivalence of the thin wrapper with the frozen metric implementations."""
import unittest

import numpy as np

from confirmation import metric
from confirmation._frozen import calendar_metrics, frozen_target_sd, stage1_metrics


class FrozenEquivalence(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(11)
        n = 400
        self.sd = frozen_target_sd()
        self.ids = rng.choice([f"ath{i:02d}" for i in range(13)], n)      # unbalanced athletes
        self.t = rng.normal(5, 1, (n, 7))
        self.p = self.t + rng.normal(0, 0.7, (n, 7))

    def test_score_equals_frozen_score_and_level_metrics(self):
        s = metric.score(self.t, self.p, self.ids, self.sd)
        self.assertEqual(s, stage1_metrics.score_matched_forecasts(self.t, self.p, self.ids, self.sd))
        lm = calendar_metrics.level_metrics(self.t, self.p, self.ids, self.sd, self.t)
        self.assertAlmostEqual(s, float(lm[lm.variable == "ALL"].equal_athlete_MAE_std.iloc[0]), places=12)

    def test_composites_reproduce_metric(self):
        a, c = metric.athlete_composites(self.t, self.p, self.ids, self.sd)
        self.assertEqual(list(a), sorted(set(self.ids)))
        self.assertAlmostEqual(c.mean(), metric.score(self.t, self.p, self.ids, self.sd), places=12)
        w = metric.window_composites(self.t, self.p, self.sd)
        per_ath = np.array([w[self.ids == x].mean() for x in a])
        np.testing.assert_allclose(per_ath, c, rtol=0, atol=1e-12)

    def test_per_variable_equals_level_metrics(self):
        lm = calendar_metrics.level_metrics(self.t, self.p, self.ids, self.sd, self.t)
        np.testing.assert_allclose(metric.per_variable(self.t, self.p, self.ids, self.sd),
                                   lm[lm.variable != "ALL"].equal_athlete_MAE_std.to_numpy(float), rtol=0, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
