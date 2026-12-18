import unittest
import numpy as np
from synth_v1.stage1_metrics import athlete_mae, score_matched_forecasts, paired_seed_mean_intervals


class MetricTests(unittest.TestCase):
    def test_unequal_counts_are_equal_athlete_not_equal_window(self):
        y = np.zeros((4, 7))
        p = np.tile([1., 1., 1., 9.], (7, 1)).T
        self.assertEqual(score_matched_forecasts(y, p, ['a', 'a', 'a', 'b'], np.ones(7)*2), 2.5)

    def test_paired_cluster_interval_on_constant_effect(self):
        ridge = np.ones((3, 4, 7))*2
        result = paired_seed_mean_intervals(ridge-1, ridge, np.ones(7))
        np.testing.assert_array_equal(result['delta_ci'], np.full((8, 2), -1.))
        self.assertEqual(result['athletes'], 4)
        self.assertEqual(result['relative_improvement'][-1], .5)

    def test_average_errors_is_not_prediction_ensemble(self):
        y = np.zeros((2, 7))
        a = athlete_mae(y, np.ones((2, 7)), ['a', 'b'])[1]
        b = athlete_mae(y, -np.ones((2, 7)), ['a', 'b'])[1]
        result = paired_seed_mean_intervals(np.stack([a, b]), np.stack([a*2, b*2]), np.ones(7))
        self.assertEqual(result['model'][-1], 1.)

    def test_nonfinite_and_wrong_shapes_rejected(self):
        with self.assertRaises(ValueError):
            score_matched_forecasts(np.zeros((2, 7)), np.full((2, 7), np.nan), ['a', 'b'], np.ones(7))
        with self.assertRaises(ValueError):
            score_matched_forecasts(np.zeros((2, 7)), np.zeros((2, 7)), ['a', 'b'], np.zeros(7))


if __name__ == '__main__':
    unittest.main()
