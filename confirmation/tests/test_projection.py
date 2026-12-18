"""D6 count-only projection."""
import json
import unittest

import numpy as np
import pandas as pd

from confirmation import eligibility as el
from confirmation import projection as pj
from confirmation._frozen import ROOT, WELLNESS
from confirmation.tests._synth import daily, export, roster


def presence_from_spec(spec):
    rows = []
    for aid, days in spec.items():
        for d, (wel, n) in days.items():
            row = {"athlete_id": aid, "date": pd.Timestamp(d), "session_records": n, "wellness_reported": wel != "none"}
            for i, v in enumerate(WELLNESS):
                row[f"obs_{v}"] = wel == "full" or (wel == "partial" and i < 3)
            rows.append(row)
    return pd.DataFrame(rows, columns=pj.PRESENCE_COLUMNS)


class Projection(unittest.TestCase):
    def test_rejects_outcome_columns(self):
        keys = pd.DataFrame({"athlete": ["a"], "target_date": [pd.Timestamp("2027-01-01")]})
        for bad in ("y_true", "readiness", "prediction_mood", "abs_error"):
            with self.assertRaises(pj.OutcomeColumnError):
                pj.count_tables(keys.assign(**{bad: 1.0}))
        pa, pd_ = pj.count_tables(keys)
        with self.assertRaises(pj.OutcomeColumnError):
            pj.project(pa.assign(y_pred=0.5), pd_)
        with self.assertRaises(pj.OutcomeColumnError):
            pj.project(pa, pd_.assign(mood=3.0))
        pres = presence_from_spec({"TeamZ-a": daily("2027-03-01", 3)})
        with self.assertRaises(pj.OutcomeColumnError):
            pj.presence_to_source(pres.assign(readiness=7.0), pd.date_range("2027-03-01", "2027-03-10"))

    def test_presence_keys_match_valued_export(self):
        ids = ["TeamZ-aaaaaaaa", "TeamZ-bbbbbbbb"]
        spec = {ids[0]: {**daily("2027-03-01", 30), "2027-03-12": ("partial", 0)},
                ids[1]: {**daily("2027-03-05", 30, step=2), **daily("2027-03-06", 30, wellness="none", step=2)}}
        dates = pd.date_range("2027-03-01", "2027-04-30")
        e, _, _ = el.build_eligibility(export(spec, "2027-03-01", "2027-04-30"), roster(ids), "2027-03-08", "2027-04-02")
        real = e.loc[e.code.eq(""), ["athlete", "target_date"]].reset_index(drop=True)
        k = pj.eligible_keys_from_presence(presence_from_spec(spec), roster(ids), "2027-03-08", "2027-04-02", dates)
        pd.testing.assert_frame_equal(real, k)

    def test_formula_reproduces_frozen_model_h_ref(self):
        c = json.loads((ROOT / "confirmation_prep" / "precision_calibrated.json").read_text())
        rd = c["reference_design"]
        h = pj.halfwidth(rd["N"], rd["n_harmonic"], rd["T"], pj.load_components())
        self.assertAlmostEqual(h, c["h_ref"]["model_implied"], places=12)

    def test_project_counts_and_min_targets(self):
        pa = pd.DataFrame({"athlete": ["a", "b", "c"], "eligible_targets": [100, 50, 13]})
        pdy = pd.DataFrame({"target_date": pd.date_range("2027-03-01", periods=120), "eligible_targets": 1})
        r = pj.project(pa, pdy)
        self.assertEqual(r["N"], 2)
        self.assertAlmostEqual(r["n_harmonic"], 2 / (1 / 100 + 1 / 50))
        self.assertEqual(r["T"], 120)
        self.assertEqual(pj.project(pa.assign(eligible_targets=5), pdy)["h_proj"], float("inf"))

    def test_stopping_rule(self):
        cps, limit = pj.checkpoint_dates("2027-01-15")
        self.assertEqual(cps[0], (4, pd.Timestamp("2027-04-30")))
        self.assertEqual(limit, pd.Timestamp("2028-01-15"))
        hist = [(d, h) for (m, d), h in zip(cps, [0.012, 0.0095, 0.0080, 0.0070])]
        r = pj.stopping_decision(hist, "2027-01-15")
        self.assertEqual(r["last_target_date"], pd.Timestamp("2027-06-30"))
        never = [(d, 0.01) for _, d in cps] + [(limit, 0.01)]
        self.assertEqual(pj.stopping_decision(never, "2027-01-15")["reason"], "12-month limit")
        self.assertFalse(pj.stopping_decision([(cps[0][1], 0.01)], "2027-01-15")["stop"])


if __name__ == "__main__":
    unittest.main()
