import unittest

import pandas as pd

from confirmation import io as cio
from confirmation.tests._synth import prediction_table


class Schema(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pred, cls.elig = prediction_table(n_athletes=3, n_days=5)

    def test_valid_passes(self):
        self.assertEqual(len(cio.validate_predictions(self.pred)), len(self.pred))
        cio.validate_eligibility(self.elig)

    def test_wrong_columns(self):
        with self.assertRaises(cio.SchemaError):
            cio.validate_predictions(self.pred.rename(columns={"y_pred": "prediction"}))
        with self.assertRaises(cio.SchemaError):
            cio.validate_predictions(self.pred.assign(extra=1))

    def test_unknown_and_missing_fit(self):
        with self.assertRaises(cio.SchemaError):
            cio.validate_predictions(self.pred.replace({"fit_id": {"persistence": "best_seed"}}))
        with self.assertRaises(cio.SchemaError):
            cio.validate_predictions(self.pred[self.pred.fit_id != "d64_mlp_e2_p1"])

    def test_target_sd_must_be_frozen(self):
        p = self.pred.copy()
        p.loc[0, "target_sd"] *= 1.0000001
        with self.assertRaises(cio.SchemaError):
            cio.validate_predictions(p)

    def test_missing_variable_and_unpaired_keys(self):
        with self.assertRaises(cio.SchemaError):
            cio.validate_predictions(self.pred.drop(index=self.pred.index[(self.pred.variable == "mood")][:1]))
        p = self.pred[~((self.pred.fit_id == "d16_ridge_e0") & (self.pred.target_date == self.pred.target_date.iloc[0]))]
        with self.assertRaises(cio.SchemaError):
            cio.validate_predictions(p)

    def test_truth_must_agree_across_fits(self):
        p = self.pred.copy()
        i = p.index[p.fit_id == "d16_ridge_e1"][0]
        p.loc[i, "y_true"] += 1
        with self.assertRaises(cio.SchemaError):
            cio.validate_predictions(p)

    def test_nonfinite_refused(self):
        p = self.pred.copy()
        p.loc[3, "y_pred"] = float("nan")
        with self.assertRaises(cio.SchemaError):
            cio.validate_predictions(p)

    def test_eligibility_codes(self):
        with self.assertRaises(cio.SchemaError):
            cio.validate_eligibility(self.elig.assign(code="X9"))
        e = self.elig.copy()
        e.loc[:2, "code"] = "X5"
        self.assertEqual(len(cio.population_keys(cio.validate_eligibility(e), "ge1")), len(e))
        self.assertEqual(len(cio.population_keys(cio.validate_eligibility(e), "primary")), len(e) - 3)


class DuplicateIngest(unittest.TestCase):
    def test_wellness_duplicate_refused_with_counts(self):
        k = pd.DataFrame({"athlete_id": ["a", "a", "a", "b"], "date": ["2027-01-01", "2027-01-01", "2027-01-02", "2027-01-01"]})
        with self.assertRaises(cio.ContractViolation) as cm:
            cio.check_export_keys(k)
        self.assertEqual(cm.exception.report["wellness_duplicate_keys"], {"a": 1})

    def test_session_id_duplicate_refused_but_multi_session_days_allowed(self):
        w = pd.DataFrame({"athlete_id": ["a"], "date": ["2027-01-01"]})
        s = pd.DataFrame({"athlete_id": ["a", "a"], "date": ["2027-01-01", "2027-01-01"], "session_id": ["s1", "s2"]})
        self.assertEqual(cio.check_export_keys(w, s)["session_duplicate_ids"], {})
        with self.assertRaises(cio.ContractViolation):
            cio.check_export_keys(w, s.assign(session_id=["s1", "s1"]))

    def test_value_columns_refused(self):
        with self.assertRaises(cio.SchemaError):
            cio.check_export_keys(pd.DataFrame({"athlete_id": ["a"], "date": ["2027-01-01"], "readiness": [7]}))


if __name__ == "__main__":
    unittest.main()
