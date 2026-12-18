"""Run-in / metadata-state edge cases via the FROZEN builder, and exclusion codes."""
import math
import unittest

import numpy as np
import pandas as pd

from confirmation import eligibility as el
from confirmation.tests._synth import daily, export, roster

A = "TeamZ-aaaaaaaa"


def day_row(day, aid, d):
    r = day[(day.athlete_id == aid) & (day.date == pd.Timestamp(d))]
    assert len(r) == 1
    return r.iloc[0]


class RunIn(unittest.TestCase):
    def test_on_or_before_boundary(self):
        spec = {A: {"2027-03-01": ("none", 1), **daily("2027-03-04", 20)}}
        day, _ = el.build_calendar(export(spec, "2027-01-01", "2027-03-31"))
        r = day_row(day, A, "2027-03-04")          # first wellness ON day t
        self.assertTrue(r.wellness_seen)
        self.assertEqual(r.days_since_wellness, 0)
        r = day_row(day, A, "2027-03-03")          # day before first wellness
        self.assertFalse(r.wellness_seen)
        self.assertEqual(r.days_since_wellness, 28)
        self.assertEqual(r.bounded_log_gap_wellness, 1.0)
        r = day_row(day, A, "2027-03-01")          # same-day training observation
        self.assertTrue(r.training_seen)
        self.assertEqual(r.days_since_training, 0)

    def test_gap_cap_28(self):
        spec = {A: {"2027-03-01": ("full", 1), **daily("2027-03-02", 60, sessions=0)}}
        day, cfg = el.build_calendar(export(spec, "2027-03-01", "2027-04-30"))
        self.assertEqual(cfg.days_since_cap, 28)
        for k, capped in [(27, 27), (28, 28), (40, 28)]:
            r = day_row(day, A, pd.Timestamp("2027-03-01") + pd.Timedelta(days=k))
            self.assertEqual(r.days_since_training_uncapped, k)
            self.assertEqual(r.days_since_training, capped)
            self.assertAlmostEqual(r.bounded_log_gap_training, math.log1p(capped) / math.log1p(28), places=12)
            self.assertTrue(r.training_seen)

    def test_never_seen_training_still_eligible(self):
        spec = {A: daily("2027-03-01", 40, sessions=0)}
        src = export(spec, "2027-03-01", "2027-04-30")
        day, _ = el.build_calendar(src)
        self.assertFalse(day.training_seen.any())
        self.assertTrue((day.bounded_log_gap_training == 1.0).all())
        e, _, _ = el.build_eligibility(src, roster([A]), "2027-03-08", "2027-04-09")
        self.assertTrue(e.code.eq("").all())

    def test_export_relative_start_unknown_before_first_record(self):
        # Export starts 2027-03-01 but the athlete's first record is 2027-03-11.
        spec = {A: daily("2027-03-11", 40)}
        src = export(spec, "2027-03-01", "2027-04-30")
        day, _ = el.build_calendar(src)
        self.assertEqual(day[day.athlete_id == A].date.min(), pd.Timestamp("2027-03-11"))  # calendar starts at first record
        e, _, _ = el.build_eligibility(src, roster([A]), "2027-03-01", "2027-04-19")
        code = dict(zip(e.target_date.dt.strftime("%Y-%m-%d"), e.code))
        self.assertEqual(code["2027-03-05"], "X2")      # before first record: no report
        for d in pd.date_range("2027-03-11", "2027-03-17"):
            self.assertEqual(code[str(d.date())], "X1")  # complete target but < 7 calendar rows: no frozen window
        self.assertEqual(code["2027-03-18"], "")

    def test_dst_days_are_single_calendar_days(self):
        for start in ("2027-03-20", "2027-10-24"):      # spans 2027-03-28 and 2027-10-31 (Europe DST changes)
            spec = {A: daily(start, 20)}
            src = export(spec, start, pd.Timestamp(start) + pd.Timedelta(days=30))
            day, cfg = el.build_calendar(src)
            from confirmation._frozen import calendar_pipeline as cp
            w = cp.build_window_manifest(day, cfg)
            target = pd.Timestamp(start) + pd.Timedelta(days=9)
            row = w[w.target_date == target].iloc[0]
            hist = [pd.Timestamp(row[f"history_{i:02d}_date"]) for i in range(1, 8)]
            self.assertEqual(hist, list(pd.date_range(target - pd.Timedelta(days=7), periods=7)))


class Codes(unittest.TestCase):
    def test_precedence_and_codes(self):
        B, C, D = "TeamZ-bbbbbbbb", "TeamZ-cccccccc", "TeamZ-dddddddd"
        x3 = {**daily("2027-03-01", 40, wellness="none"), "2027-03-20": ("full", 1)}  # complete target, empty history
        spec = {A: daily("2027-03-01", 40), B: x3, C: daily("2027-03-01", 40), D: daily("2027-03-01", 12)}
        src = export(spec, "2027-03-01", "2027-04-30")
        ros = pd.concat([roster([A, B], end="2027-03-25"), roster([C], withdrawn=(C,)), roster([D])], ignore_index=True)
        e, _, _ = el.build_eligibility(src, ros, "2027-03-08", "2027-03-31")
        g = lambda a, d: e[(e.athlete == a) & (e.target_date == pd.Timestamp(d))].code.iloc[0]
        self.assertEqual(g(C, "2027-03-10"), "X6")
        self.assertEqual(g(A, "2027-03-28"), "X4")
        self.assertEqual(g(B, "2027-03-19"), "X2")
        self.assertEqual(g(B, "2027-03-20"), "X3")
        self.assertEqual(g(A, "2027-03-10"), "")
        self.assertTrue(e[e.athlete == D].code.isin(["X5", "X2"]).all())   # < 14 eligible -> X5
        self.assertIn("X5", set(e[e.athlete == D].code))
        ex = el.exclusion_counts(e)
        self.assertEqual(ex["athletes_removed_X6"], 1)

    def test_unrostered_athlete_refused(self):
        src = export({A: daily("2027-03-01", 20)}, "2027-03-01", "2027-03-31")
        with self.assertRaises(ValueError):
            el.build_eligibility(src, roster(["TeamZ-other000"]), "2027-03-08", "2027-03-20")


if __name__ == "__main__":
    unittest.main()
