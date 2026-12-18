"""Normalization, baseline and uncertainty invariants without neural libraries."""
from __future__ import annotations

import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from tests.test_calendar_pipeline import A, B, fixture
from synth_v0.soccermon import WELLNESS, load_native_subjective
from synth_v0.calendar_pipeline import CalendarConfig, build_calendar_days, build_window_manifest, training_day_mask
from synth_v0.calendar_features import DayStandardizer, gather_windows
from synth_v0.calendar_baselines import MeanReference, athlete_weights, fit_ridge, history_predictions
from synth_v0.calendar_metrics import (
    change_metrics, coverage_table, level_metrics, paired_athlete_intervals,
    paired_calendar_block_interval, paired_change_correlation_intervals,
)
from run_calendar_baselines import load_verified_pipeline


class BaselineInvariantTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        fixture(self.root)
        source = load_native_subjective(self.root)
        self.cfg = CalendarConfig(train_start="2021-01-01", train_end="2021-01-15",
            val_start="2021-01-16", val_end="2021-01-29", test_start="2021-01-30", test_end="2021-02-09")
        self.day, _, _ = build_calendar_days(source, self.cfg)
        self.manifest = build_window_manifest(self.day, self.cfg)
        self.scaler = DayStandardizer.fit(self.day, self.cfg)

    def windows(self, split):
        selected = self.manifest.loc[self.manifest.split.eq(split) & self.manifest.cohort_inclusive]
        return gather_windows(self.day, selected, self.scaler, self.cfg)

    def test_fit_unique_valid_days_and_constant_features(self):
        fit = self.day.loc[training_day_mask(self.day, self.cfg)]
        for i, name in enumerate(["session_count", "reported_duration_min", "duration_weighted_rpe", *WELLNESS]):
            self.assertAlmostEqual(self.scaler.mean[i], fit[name].mean())
            self.assertEqual(self.scaler.provenance["features"][name]["observations"], fit[name].count())
        # Duplicate exposure records are correctly aggregated, not deduplicated.
        self.assertEqual(self.scaler.provenance["features"]["session_count"]["observations"], 3)
        self.assertAlmostEqual(self.scaler.mean[0], 4/3)
        self.assertEqual(self.scaler.scale[3], 1.)
        self.assertTrue(self.scaler.provenance["features"]["readiness"]["constant_scale_replaced"])

    def test_future_perturbation_cannot_change_fit_or_training_inputs(self):
        changed = self.day.copy()
        future = changed.date.gt(self.cfg.train_end)
        for c in ["session_count", "reported_duration_min", "duration_weighted_rpe", *WELLNESS]:
            take = future & changed[c].notna()
            changed.loc[take, c] = changed.loc[take, c] * 50 + 123
        other = DayStandardizer.fit(changed, self.cfg)
        self.assertEqual(other.to_dict(), self.scaler.to_dict())
        first_mean = MeanReference.fit(self.day, self.cfg)
        second_mean = MeanReference.fit(changed, self.cfg)
        pd.testing.assert_frame_equal(first_mean.athlete_means, second_mean.athlete_means)
        selected = self.manifest.loc[self.manifest.split.eq("train") & self.manifest.cohort_inclusive]
        original = gather_windows(self.day, selected, self.scaler, self.cfg)
        perturbed = gather_windows(changed, selected, other, self.cfg)
        np.testing.assert_array_equal(original.flat_features(), perturbed.flat_features())
        np.testing.assert_array_equal(original.y_raw, perturbed.y_raw)

    def test_fold_fit_excludes_validation_athlete_values(self):
        fold = {"fold": 0, "train": [A], "val": [B], "test": []}
        changed = self.day.copy()
        take = changed.athlete_id.eq(B) & changed.readiness.notna()
        changed.loc[take, "readiness"] = 999
        first = DayStandardizer.fit(self.day, self.cfg, fold)
        second = DayStandardizer.fit(changed, self.cfg, fold)
        self.assertEqual(first.to_dict(), second.to_dict())
        self.assertEqual(first.provenance["fit_athlete_ids"], [A])
        means = MeanReference.fit(changed, self.cfg, fold)
        np.testing.assert_array_equal(means.predict(np.array([B])), means.population_mean[None, :])

    def test_zero_fill_after_scaling_and_explicit_zero_remains_observed(self):
        training, wellness, metadata = self.scaler.transform_rows(self.day)
        absent = ~self.day.training_observed
        self.assertTrue((training[absent] == 0).all())
        zero = self.day.athlete_id.eq(B) & self.day.date.eq("2021-01-02")
        index = np.flatnonzero(zero)[0]
        self.assertEqual(training[index, 4], 1.)
        self.assertNotEqual(training[index, 1], 0.)
        np.testing.assert_array_equal(metadata[:, :4], self.day[["training_observed", "wellness_observed", "training_seen", "wellness_seen"]].to_numpy())
        observed = self.day[WELLNESS].notna().to_numpy()
        np.testing.assert_array_equal(wellness[:, 7:], observed)
        self.assertTrue((wellness[:, :7][~observed] == 0).all())

    def test_packs_shapes_strict_ablation_and_roundtrip(self):
        train = self.windows("train")
        self.assertEqual(train.training.shape[1:], (7, 6))
        self.assertEqual(train.wellness.shape[1:], (7, 14))
        self.assertEqual(train.flat_features().shape[1], 182)
        strict = train.flat_features("wellness_only").reshape(-1, 7, 26)
        self.assertTrue((strict[:, :, :6] == 0).all())
        self.assertTrue((strict[:, :, [20, 22, 24]] == 0).all())
        np.testing.assert_array_equal(strict[:, :, 6:20], train.wellness)
        metadata = train.flat_features("metadata_only").reshape(-1, 7, 26)
        self.assertTrue((metadata[:, :, :20] == 0).all())
        np.testing.assert_array_equal(metadata[:, :, 20:], train.metadata)
        restored = DayStandardizer.from_dict(json.loads(json.dumps(self.scaler.to_dict())))
        np.testing.assert_array_equal(restored.scale, self.scaler.scale)
        train.save(self.root / "train.npz")
        with np.load(self.root / "train.npz", allow_pickle=False) as saved:
            np.testing.assert_array_equal(saved["window_id"], train.window_id)
            np.testing.assert_array_equal(saved["target_wellness"][:, 7:], 1.)

    def test_locked_test_gather_is_rejected(self):
        test = self.manifest.loc[self.manifest.split.eq("test")]
        self.assertGreater(len(test), 0)
        with self.assertRaisesRegex(ValueError, "train/validation"):
            gather_windows(self.day, test, self.scaler, self.cfg)

    def test_no_train_observation_is_rejected(self):
        fold = {"fold": 1, "train": [B], "val": [A], "test": []}
        altered = self.day.copy()
        altered.loc[altered.athlete_id.eq(B), "readiness"] = np.nan
        altered.loc[altered.athlete_id.eq(B), "obs_readiness"] = False
        altered.loc[altered.athlete_id.eq(B), "wellness_complete"] = False
        with self.assertRaisesRegex(ValueError, "No training observations"):
            DayStandardizer.fit(altered, self.cfg, fold)

    def test_history_reference_fallback_is_per_variable_and_calendar_bounded(self):
        val = self.windows("val")
        raw = np.full_like(val.history_raw, np.nan)
        raw[:, -3, 0] = 6.
        raw[:, -1, 1] = 4.
        raw[:, -7, 2] = 9.
        changed = replace(val, history_raw=raw)
        means = MeanReference.fit(self.day, self.cfg)
        predictions, gap = history_predictions(changed, means)
        np.testing.assert_array_equal(predictions["persistence"][:, :3], np.tile([6., 4., 9.], (len(raw), 1)))
        np.testing.assert_array_equal(predictions["persistence"][:, 3:], means.predict(val.athlete_id)[:, 3:])
        # 7-day sleep report is outside rolling3; its fallback is last-in-H7.
        np.testing.assert_array_equal(predictions["rolling_mean_3d"][:, 2], 9.)
        np.testing.assert_array_equal(gap[:, :3], np.tile([3., 1., 7.], (len(raw), 1)))
        coverage = coverage_table(changed, gap, means)
        self.assertEqual(coverage.loc[coverage.variable.eq("ALL"), "strict_yesterday_count"].item(), 0)
        shorter = replace(changed, history_raw=raw[:, -3:])
        with self.assertRaisesRegex(ValueError, "full H7"):
            history_predictions(shorter, means)

    def test_weights_equalize_athlete_contribution(self):
        ids = np.array([A, A, A, B])
        weights = athlete_weights(ids)
        self.assertAlmostEqual(weights.sum(), 4.)
        self.assertAlmostEqual(weights[ids == A].sum(), weights[ids == B].sum())

    def test_weighted_ridge_matches_direct_normal_equations(self):
        rng = np.random.default_rng(1)
        x = rng.normal(size=(20, 5)); x[:, -1] = 1.
        y = x @ rng.normal(size=(5, 7)) + rng.normal(size=(20, 7)) * .1
        ids = np.array([A]*17 + [B]*3)
        alpha = 3.
        model = fit_ridge(x, y, ids, x, y, ids, np.ones(7), alphas=[alpha])
        weights = athlete_weights(ids)
        xm = np.average(x, axis=0, weights=weights); ym = np.average(y, axis=0, weights=weights)
        xc, yc = x-xm, y-ym
        expected = np.linalg.solve(xc.T @ (weights[:, None]*xc) + alpha*np.eye(5), xc.T @ (weights[:, None]*yc))
        np.testing.assert_allclose(model.coefficients, expected, atol=1e-12)
        np.testing.assert_allclose(model.intercept, ym-xm@expected, atol=1e-12)
        np.testing.assert_allclose(model.coefficients[-1], 0., atol=1e-12)

    def test_ridge_selection_is_equal_athlete_not_sample_mae(self):
        # Directly recalculate selected per-variable scores on uneven IDs.
        rng = np.random.default_rng(2)
        x = rng.normal(size=(15, 3)); y = rng.normal(size=(15, 7))
        vx = rng.normal(size=(12, 3)); vy = rng.normal(size=(12, 7))
        ids = np.array([A]*10 + [B]*5); vids = np.array([A]*11 + [B])
        selected = fit_ridge(x, y, ids, vx, vy, vids, np.ones(7), alphas=[.1, 100.])
        for i, alpha in enumerate([.1, 100.]):
            candidate = fit_ridge(x, y, ids, vx, vy, vids, np.ones(7), alphas=[alpha])
            err = np.abs(candidate.predict(vx)-vy)
            expected = (err[vids == A].mean(0) + err[vids == B].mean(0))/2
            np.testing.assert_allclose(selected.validation_scores[i], expected)
        np.testing.assert_array_equal(selected.alphas, np.array([.1, 100.])[selected.validation_scores.argmin(0)])

    def test_equal_athlete_rmse_and_aggregate_skill_conventions(self):
        y = np.zeros((4, 7)); prediction = np.tile([0., 0., 6., 10.], (7, 1)).T
        reference = np.ones_like(y)*2; ids = np.array([A, A, A, B])
        metrics = level_metrics(y, prediction, ids, np.ones(7), reference)
        expected_rmse = (np.sqrt(12.)+10.)/2
        self.assertAlmostEqual(metrics.iloc[0].equal_athlete_RMSE_raw, expected_rmse)
        self.assertAlmostEqual(metrics.iloc[0].equal_athlete_MAE_raw, 6.)
        self.assertAlmostEqual(metrics.iloc[-1].equal_athlete_MAE_skill, -2.)
        self.assertTrue(np.isnan(metrics.iloc[-1].sample_MAE_raw))

    def test_bootstrap_is_paired_reproducible_and_preserves_athlete_weights(self):
        y = np.zeros((4, 7)); p = np.ones_like(y); r = np.ones_like(y)*2
        ids = np.array([A, A, A, B])
        first = paired_athlete_intervals(y, p, r, ids, np.ones(7), replicates=50)
        second = paired_athlete_intervals(y, p, r, ids, np.ones(7), replicates=50)
        pd.testing.assert_frame_equal(first, second)
        np.testing.assert_allclose(first.difference_ci_low, -1.)
        np.testing.assert_allclose(first.skill_ci_high, .5)
        same = paired_athlete_intervals(y, p, p, ids, np.ones(7), replicates=50)
        np.testing.assert_array_equal(same.difference_ci_high, 0.)
        zero = paired_athlete_intervals(y, p, y, ids, np.ones(7), replicates=50)
        self.assertTrue(zero.skill.isna().all())
        self.assertTrue((zero.finite_skill_replicates == 0).all())

    def test_shared_week_bootstrap_keeps_the_equal_athlete_endpoint(self):
        # With one calendar week, every bootstrap equals the point endpoint.
        y = np.zeros((4, 7)); p = np.tile([1., 1., 1., 3.], (7, 1)).T
        r = np.ones_like(y)*4; ids = np.array([A, A, A, B])
        dates = np.array(["2021-01-04", "2021-01-05", "2021-01-06", "2021-01-07"], dtype="datetime64[D]")
        result = paired_calendar_block_interval(y, p, r, ids, dates, np.ones(7), replicates=30)
        self.assertAlmostEqual(result["difference_ci_low"], -2.)
        self.assertAlmostEqual(result["skill_ci_high"], .5)
        self.assertEqual(result["weeks"], 1)

    def test_adjacent_change_support_constant_prediction_and_missing_yesterday(self):
        history = np.ones((24, 7, 7))*3
        history[-2:, -1] = np.nan
        y = np.ones((24, 7))*3
        y[:, 0] += np.tile([-1., 0., 1.], 8)
        prediction = np.ones_like(y)*3
        ids = np.array([A]*12 + [B]*12)
        metrics = change_metrics(y, prediction, history, ids)
        readiness = metrics.iloc[0]
        self.assertEqual(readiness.adjacent_pairs, 22)
        self.assertEqual(readiness.constant_predicted_change_scored_zero, 2)
        self.assertEqual(readiness.equal_athlete_change_correlation, 0.)
        self.assertEqual(metrics.iloc[1].excluded_constant_true_change, 2)
        self.assertTrue(np.isnan(metrics.iloc[1].equal_athlete_change_correlation))

    def test_paired_change_interval_does_not_confuse_constant_level_with_dynamics(self):
        # Both tomorrow and yesterday vary independently around a fixed level.
        # The shared subtraction alone gives a positive delta correlation.
        rng = np.random.default_rng(3)
        history = rng.normal(size=(400, 7, 7))
        truth = rng.normal(size=(400, 7))
        ids = np.array([A]*200 + [B]*200)
        constant = np.zeros_like(truth)
        result = paired_change_correlation_intervals(truth, constant, constant, history, ids, replicates=50)
        self.assertTrue((result.model_change_correlation > .5).all())
        np.testing.assert_allclose(result.difference_ci_low, 0.)
        np.testing.assert_allclose(result.difference_ci_high, 0.)

    def test_change_interval_insufficient_support_is_explicit(self):
        truth = np.ones((3, 7)); history = np.zeros((3, 7, 7)); ids = np.array([A]*3)
        result = paired_change_correlation_intervals(truth, truth, truth, history, ids, replicates=20)
        self.assertTrue(result.difference_ci_low.isna().all())
        self.assertTrue((result.finite_replicates == 0).all())


class NativeNormalizationRegression(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = Path(__file__).resolve().parents[2] / "analysis/pipeline_h7"
        if not cls.root.exists():
            raise unittest.SkipTest("Verified local pipeline is not present")
        cls.day, cls.manifest, cls.cfg, cls.folds, _ = load_verified_pipeline(cls.root)

    def test_actual_train_statistics_support_and_tensor_counts(self):
        scaler = DayStandardizer.fit(self.day, self.cfg)
        fit = self.day.loc[self.day.date.le("2021-06-30")]
        self.assertEqual(scaler.provenance["unique_calendar_rows"], len(fit))
        self.assertEqual(scaler.provenance["features"]["readiness"]["observations"], fit.readiness.count())
        train = gather_windows(self.day, self.manifest.loc[self.manifest.split.eq("train") & self.manifest.cohort_inclusive], scaler, self.cfg)
        val = gather_windows(self.day, self.manifest.loc[self.manifest.split.eq("val") & self.manifest.cohort_inclusive], scaler, self.cfg)
        self.assertEqual(train.flat_features().shape, (11775, 182))
        self.assertEqual(val.flat_features().shape, (2607, 182))
        self.assertTrue(np.isfinite(train.flat_features()).all())
        self.assertTrue(np.isfinite(val.y_standardized).all())
        for fold in self.folds:
            fitted = DayStandardizer.fit(self.day, self.cfg, fold)
            self.assertFalse(set(fitted.provenance["fit_athlete_ids"]) & set(fold["val"] + fold["test"]))

    def test_verified_pipeline_tamper_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "verification.json").write_text(json.dumps({"serialized_manifest_checks": "passed", "artifact_sha256": {"x.csv": "wrong"}}))
            (root / "x.csv").write_text("modified\n")
            with self.assertRaisesRegex(ValueError, "changed after verification"):
                load_verified_pipeline(root)


if __name__ == "__main__":
    unittest.main()
