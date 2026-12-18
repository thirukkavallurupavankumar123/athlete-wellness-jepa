"""Seed aggregation order and the no-ensembling rule."""
import unittest

import numpy as np

from confirmation import metric, seeds
from confirmation import io as cio
from confirmation._frozen import frozen_target_sd


def values(fn):
    return {f: fn(f) for f in cio.REQUIRED_FITS}


class Order(unittest.TestCase):
    def test_ridge_uses_three_encoder_fits_of_its_width(self):
        v = values(lambda f: 1.0)
        v.update({"d64_ridge_e0": 0.1, "d64_ridge_e1": 0.2, "d64_ridge_e2": 0.6, "d16_ridge_e0": 9.0})
        self.assertAlmostEqual(float(seeds.ridge(v, 64)), 0.3)
        self.assertAlmostEqual(float(seeds.ridge(v, 16)), (9 + 1 + 1) / 3)

    def test_mlp_probe_mean_within_encoder_then_encoder_mean(self):
        v = values(lambda f: 0.0)
        for e in (0, 1, 2):
            for p in (0, 1, 2):
                v[f"d64_mlp_e{e}_p{p}"] = np.array([10 * e + p, 100.0 * e])   # 1-D draws
        per_encoder = [np.mean([[10 * e + p, 100.0 * e] for p in (0, 1, 2)], axis=0) for e in (0, 1, 2)]
        np.testing.assert_allclose(seeds.mlp(v, 64), np.mean(per_encoder, axis=0))

    def test_incomplete_seed_set_refused(self):
        v = values(lambda f: 1.0)
        del v["d16_mlp_e1_p2"]
        with self.assertRaises(KeyError):
            seeds.mlp(v, 16)

    def test_predictions_never_ensembled(self):
        v = values(lambda f: 1.0)
        v["d16_ridge_e0"] = np.zeros((5, 7))          # a predictions-shaped matrix
        with self.assertRaises(ValueError):
            seeds.ridge(v, 16)

    def test_metric_mean_differs_from_metric_of_mean_prediction(self):
        rng = np.random.default_rng(3)
        sd, ids = frozen_target_sd(), np.repeat(["a", "b", "c"], 20)
        t = rng.normal(5, 1, (60, 7))
        preds = [t + rng.normal(0, 1, (60, 7)) for _ in range(3)]
        mean_of_metrics = np.mean([metric.score(t, p, ids, sd) for p in preds])
        metric_of_ensemble = metric.score(t, np.mean(preds, axis=0), ids, sd)
        v = values(lambda f: 1.0)
        v.update({f"d16_ridge_e{e}": metric.score(t, preds[e], ids, sd) for e in (0, 1, 2)})
        self.assertAlmostEqual(float(seeds.ridge(v, 16)), mean_of_metrics, places=12)
        self.assertGreater(abs(mean_of_metrics - metric_of_ensemble), 1e-3)

    def test_contrast_signs(self):
        v = values(lambda f: 0.5)
        v.update({f"d64_ridge_e{e}": 0.4 for e in (0, 1, 2)})
        c = seeds.contrasts(seeds.aggregate(v))
        self.assertAlmostEqual(float(c["A"]), -0.1)
        self.assertAlmostEqual(float(c["B"]), -0.1)
        self.assertNotIn("E_concat", c)


if __name__ == "__main__":
    unittest.main()
