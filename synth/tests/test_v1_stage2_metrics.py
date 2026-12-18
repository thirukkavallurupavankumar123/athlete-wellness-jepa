import unittest
import numpy as np
from synth_v1.stage2.evaluation import paired_comparison


class MetricTests(unittest.TestCase):
    def test_equal_athlete_and_pairing_not_ensemble(self):
        truth=np.zeros((4,7));model=np.tile([1.,1.,1.,9.],(7,1)).T
        rows=paired_comparison(truth,[model,-model],[model*2],np.array(['a','a','a','b']),np.ones(7))
        allrow=next(r for r in rows if r['metric']=='MAE' and r['variable']=='ALL')
        self.assertEqual(allrow['model_error'],5.)
        self.assertEqual(allrow['relative_improvement'],.5)
        self.assertEqual(allrow['athletes'],2)
        self.assertLess(allrow['delta_ci_high'],0)

    def test_rmse_is_mean_of_athlete_roots(self):
        y=np.zeros((3,7));p=np.tile([0.,2.,4.],(7,1)).T
        rows=paired_comparison(y,[p],[p*2],np.array(['a','a','b']),np.ones(7))
        row=next(r for r in rows if r['metric']=='RMSE' and r['variable']=='ALL')
        self.assertAlmostEqual(row['model_error'],(2**.5+4)/2)
