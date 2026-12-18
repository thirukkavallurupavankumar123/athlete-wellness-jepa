"""Every v1.1 D3 label, the precision flag, an exhaustive grid sweep, and the D4 gatekeeping paths."""
import itertools
import unittest

from confirmation import decide as dc

H = dc.H


def ci(lo, up, hw=None):
    d = {"lower": lo, "upper": up}
    if hw is not None:
        d["half_width"] = hw
    return d


class Labels(unittest.TestCase):
    def test_confirmed(self):
        r = dc.label(ci(-0.010, -0.002), ci(-0.012, -0.001))
        self.assertEqual(r["label"], dc.CONFIRMED)
        self.assertTrue(r["gate_open"])

    def test_confirmed_not_robust(self):
        r = dc.label(ci(-0.010, -0.002), ci(-0.013, 0.001))
        self.assertEqual(r["label"], dc.NOT_ROBUST)
        self.assertTrue(r["gate_open"])

    def test_confirmed_with_precision_flag_opens_gate(self):
        r = dc.label(ci(-0.030, -0.005), ci(-0.03, -0.004))       # hw = 0.0125 > h
        self.assertEqual(r["label"], "Confirmed; precision target not met")
        self.assertTrue(r["gate_open"])

    def test_not_confirmed_and_inconclusive(self):
        self.assertEqual(dc.label(ci(-0.008, 0.004), ci(-0.009, 0.005))["label"], dc.NOT_CONFIRMED)
        r = dc.label(ci(-0.015, 0.005), ci(-0.02, 0.01))
        self.assertEqual(r["label"], "Inconclusive (under-precise); precision target not met")
        self.assertFalse(r["gate_open"])

    def test_reversed(self):
        r = dc.label(ci(0.001, 0.010), ci(-0.001, 0.012))
        self.assertEqual(r["label"], dc.REVERSED)
        self.assertFalse(r["gate_open"])
        self.assertEqual(dc.label(ci(0.001, 0.03), ci(0.0, 0.03))["label"], "Reversed; precision target not met")

    def test_boundaries(self):
        self.assertEqual(dc.label(ci(-0.010, 0.0), ci(-0.01, 0.0))["primary_label"], dc.NOT_CONFIRMED)   # U = 0 includes 0
        self.assertEqual(dc.label(ci(0.0, 0.01), ci(0.0, 0.01))["primary_label"], dc.NOT_CONFIRMED)     # L = 0 includes 0
        self.assertIsNone(dc.label(ci(-0.009, 0.009, hw=H), ci(-0.01, 0.01))["precision_flag"])          # hw = h exactly
        self.assertEqual(dc.label(ci(-0.009, 0.009, hw=H), ci(-0.01, 0.01))["primary_label"], dc.NOT_CONFIRMED)
        self.assertEqual(dc.label(ci(-0.01, -0.001), ci(-0.01, 0.0))["primary_label"], dc.NOT_ROBUST)   # Ux = 0 includes 0
        self.assertEqual(dc.label(ci(-0.01, -0.001), ci(0.0005, 0.01))["primary_label"], dc.NOT_ROBUST)  # Lx > 0 corner


class ExhaustiveSweep(unittest.TestCase):
    """Dense grid incl. exact zeros and hw = h: every point satisfies exactly one table row (predicates
    written independently of decide.label) and label() returns that row."""

    ROWS = {
        dc.CONFIRMED: lambda L, U, hw, Lx, Ux: U < 0 and Ux < 0,
        dc.NOT_ROBUST: lambda L, U, hw, Lx, Ux: U < 0 and not (Ux < 0),
        dc.NOT_CONFIRMED: lambda L, U, hw, Lx, Ux: L <= 0 <= U and hw <= H,
        dc.INCONCLUSIVE: lambda L, U, hw, Lx, Ux: L <= 0 <= U and hw > H,
        dc.REVERSED: lambda L, U, hw, Lx, Ux: L > 0,
    }

    def test_every_point_exactly_one_label(self):
        bounds = [-0.03, -0.018, -0.009, -0.0045, -1e-12, 0.0, 1e-12, 0.0045, 0.009, 0.018, 0.03]
        hws = [0.0, 0.001, 0.0045, H - 1e-12, H, H + 1e-12, 0.0135, 0.03]
        n = 0
        for L, U in itertools.combinations_with_replacement(bounds, 2):     # L <= U
            for Lx, Ux in itertools.combinations_with_replacement(bounds, 2):
                for hw in hws:
                    hits = [k for k, f in self.ROWS.items() if f(L, U, hw, Lx, Ux)]
                    self.assertEqual(len(hits), 1, f"{(L, U, hw, Lx, Ux)} -> {hits}")
                    r = dc.label(ci(L, U, hw), ci(Lx, Ux))
                    self.assertEqual(r["primary_label"], hits[0])
                    self.assertEqual(r["precision_flag"] is not None, hw > H)
                    self.assertEqual(r["gate_open"], hits[0] in (dc.CONFIRMED, dc.NOT_ROBUST))
                    n += 1
        self.assertGreater(n, 30000)
        print(f"\n[sweep] {n} grid points, each mapped to exactly one label")


class Gatekeeping(unittest.TestCase):
    def labels(self, *states):
        good, bad = dc.label(ci(-0.01, -0.002), ci(-0.01, -0.001)), dc.label(ci(-0.01, 0.002), ci(-0.01, 0.003))
        return {k: (good if s else bad) for k, s in zip(dc.HIERARCHY, states)}

    def test_all_open(self):
        g = dc.gatekeeping(self.labels(1, 1, 1, 1))
        self.assertTrue(all(g[k]["interpretation"] == "confirmatory" for k in dc.HIERARCHY))

    def test_a_fails(self):
        g = dc.gatekeeping(self.labels(0, 1, 1, 1))
        self.assertEqual(g["A"]["interpretation"], "confirmatory")
        for k in "BCD":
            self.assertEqual(g[k]["interpretation"], "descriptive (gate closed at A)")

    def test_b_fails(self):
        g = dc.gatekeeping(self.labels(1, 0, 1, 1))
        self.assertEqual([g[k]["interpretation"] for k in "AB"], ["confirmatory", "confirmatory"])
        self.assertEqual(g["C"]["interpretation"], "descriptive (gate closed at B)")
        self.assertEqual(g["D"]["interpretation"], "descriptive (gate closed at B)")

    def test_c_fails_then_d_descriptive(self):
        g = dc.gatekeeping(self.labels(1, 1, 0, 1))
        self.assertEqual(g["D"]["interpretation"], "descriptive (gate closed at C)")

    def test_both_confirmed_variants_open_gate(self):
        lab = self.labels(1, 1, 1, 1)
        lab["A"] = dc.label(ci(-0.01, -0.002), ci(-0.012, 0.001))          # not robust
        lab["B"] = dc.label(ci(-0.04, -0.002), ci(-0.05, -0.001))          # confirmed + precision flag
        g = dc.gatekeeping(lab)
        self.assertEqual(g["C"]["interpretation"], "confirmatory")

    def test_reversed_and_not_confirmed_close_gate(self):
        for bad in (dc.label(ci(0.001, 0.01), ci(0.0, 0.01)), dc.label(ci(-0.005, 0.004), ci(-0.006, 0.005))):
            lab = self.labels(1, 1, 1, 1)
            lab["A"] = bad
            self.assertEqual(dc.gatekeeping(lab)["B"]["interpretation"], "descriptive (gate closed at A)")


if __name__ == "__main__":
    unittest.main()
