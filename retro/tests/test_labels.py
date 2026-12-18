"""Label boundaries (incl. exact zeros), qualifier rule, retention ratio. Synthetic numbers only."""
import itertools
import unittest

from retro import labels as lb


def ci(lo, up):
    return {"lower": lo, "upper": up}


SAFE_X = ci(-1.0, -0.5)   # crossed CI strictly below 0


class LabelBoundaries(unittest.TestCase):
    def test_upper_below_zero_is_64d_advantage(self):
        self.assertEqual(lb.label(-0.02, ci(-0.03, -1e-12), SAFE_X)["primary_label"], lb.ADV_64)

    def test_upper_exactly_zero_is_uncertain(self):
        self.assertEqual(lb.label(-0.01, ci(-0.02, 0.0), SAFE_X)["primary_label"], lb.FAV_64)

    def test_lower_exactly_zero_is_uncertain(self):
        self.assertEqual(lb.label(0.01, ci(0.0, 0.02), SAFE_X)["primary_label"], lb.FAV_COMP)

    def test_lower_above_zero_is_comparator_advantage(self):
        self.assertEqual(lb.label(0.02, ci(1e-12, 0.03), ci(0.5, 1.0))["primary_label"], lb.ADV_COMP)

    def test_delta_exactly_zero_favours_comparator(self):
        self.assertEqual(lb.label(0.0, ci(-0.01, 0.01), SAFE_X)["primary_label"], lb.FAV_COMP)

    def test_delta_just_below_zero_favours_64d(self):
        self.assertEqual(lb.label(-1e-15, ci(-0.01, 0.01), SAFE_X)["primary_label"], lb.FAV_64)

    def test_degenerate_zero_interval(self):
        self.assertEqual(lb.label(0.0, ci(0.0, 0.0), ci(0.0, 0.0))["primary_label"], lb.FAV_COMP)

    def test_ci_overrides_point_estimate_outside_ci(self):
        self.assertEqual(lb.label(0.001, ci(-0.03, -0.01), SAFE_X)["primary_label"], lb.ADV_64)
        self.assertEqual(lb.label(-0.001, ci(0.01, 0.03), ci(0.5, 1))["primary_label"], lb.ADV_COMP)

    def test_exhaustive_and_exclusive(self):
        grid = [-0.02, -1e-9, 0.0, 1e-9, 0.02]
        for d, lo, up, xlo, xup in itertools.product(grid, repeat=5):
            if lo > up or xlo > xup:
                continue
            lab = lb.label(d, ci(lo, up), ci(xlo, xup))
            self.assertIn(lab["primary_label"], lb.LABELS)
            expected = (lb.ADV_64 if up < 0 else lb.ADV_COMP if lo > 0 else lb.FAV_64 if d < 0 else lb.FAV_COMP)
            self.assertEqual(lab["primary_label"], expected)

    def test_invalid_inputs_refused(self):
        with self.assertRaises(ValueError):
            lb.label(float("nan"), ci(-1, 1), SAFE_X)
        with self.assertRaises(ValueError):
            lb.label(0.0, ci(1, -1), SAFE_X)


class Qualifier(unittest.TestCase):
    def test_no_qualifier_when_athlete_ci_includes_zero(self):
        for x in (ci(-1, 1), ci(-1, -0.5), ci(0.5, 1)):
            self.assertIsNone(lb.label(-0.01, ci(-0.02, 0.01), x)["qualifier"])

    def test_qualifier_when_crossed_includes_zero(self):
        lab = lb.label(-0.02, ci(-0.03, -0.01), ci(-0.04, 0.0))
        self.assertEqual(lab["qualifier"], lb.QUALIFIER)
        self.assertEqual(lab["label"], f"{lb.ADV_64}; {lb.QUALIFIER}")
        self.assertEqual(lb.label(0.02, ci(0.01, 0.03), ci(0.0, 0.04))["qualifier"], lb.QUALIFIER)

    def test_no_qualifier_when_crossed_same_side(self):
        self.assertIsNone(lb.label(-0.02, ci(-0.03, -0.01), ci(-0.05, -1e-12))["qualifier"])
        self.assertIsNone(lb.label(0.02, ci(0.01, 0.03), ci(1e-12, 0.05))["qualifier"])

    def test_qualifier_when_crossed_opposite_side(self):
        self.assertEqual(lb.label(-0.02, ci(-0.03, -0.01), ci(0.01, 0.02))["qualifier"], lb.QUALIFIER)

    def test_precision_note_is_descriptive(self):
        wide = lb.label(-0.02, ci(-0.04, -0.001), SAFE_X)
        self.assertTrue(wide["half_width_exceeds_h"])
        self.assertEqual(wide["primary_label"], lb.ADV_64)
        self.assertIn("h = 0.009", wide["precision_note"])
        self.assertAlmostEqual(wide["athlete_half_width"], 0.0195)


class Retention(unittest.TestCase):
    def test_dev_deltas(self):
        self.assertAlmostEqual(lb.dev_delta("A"), 0.572210 - 0.589958, places=15)
        self.assertAlmostEqual(lb.dev_delta("C"), 0.561479 - 0.581728, places=15)

    def test_ratio(self):
        self.assertAlmostEqual(lb.retention(-0.008874, -0.017748), 0.5)
        self.assertAlmostEqual(lb.retention(-0.017748, -0.017748), 1.0)
        self.assertEqual(lb.retention(0.0, -0.017748), 0.0)
        self.assertAlmostEqual(lb.retention(0.017748, -0.017748), -1.0)
        self.assertIsNone(lb.retention(-0.01, 0.0))

    def test_reproduction_statements_v1_1(self):
        adv = lb.label(-0.02, ci(-0.03, -0.01), SAFE_X)
        fav64 = lb.label(-0.01, ci(-0.02, 0.01), ci(-1, 1))
        fav64_edge = lb.label(-1e-12, ci(-0.02, 0.0), ci(-1, 1))
        favc = lb.label(0.0, ci(-0.01, 0.01), ci(-1, 1))
        advc = lb.label(0.02, ci(0.01, 0.03), ci(-1, 1))
        self.assertIsNone(lb.reproduction_statement(adv))
        self.assertFalse(lb.did_not_reproduce(adv))
        for lab in (fav64, fav64_edge):
            self.assertEqual(lb.reproduction_statement(lab), lb.UNCLEAR_SENTENCE)
            self.assertFalse(lb.did_not_reproduce(lab))
        for lab in (favc, advc):
            self.assertEqual(lb.reproduction_statement(lab), lb.NEGATIVE_SENTENCE)
            self.assertTrue(lb.did_not_reproduce(lab))
        self.assertEqual(lb.UNCLEAR_SENTENCE, "The development advantage did not clearly reproduce on the previously exposed "
                         "test period: the point estimate favours 64D but the interval includes zero.")


if __name__ == "__main__":
    unittest.main()
