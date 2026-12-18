"""Executable MLP shape, gradient, masking, split and checkpoint tests."""
from __future__ import annotations

import hashlib
import contextlib
import io
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from torch import nn

from synth_v0.mlp_data import load_development_windows
from synth_v0.supervised_mlp import (
    MLPTrainingConfig, SupervisedTabularMLP, prepare_inputs, predict_standardized,
    primary_score, reload_checkpoint, train_mlp, weighted_standardized_mse,
)
from run_supervised_mlp import paired_seed_mean_comparison, run


class MLPModelTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(0)

    def test_exact_architecture_parameter_count_input_and_output(self):
        model = SupervisedTabularMLP()
        self.assertEqual(sum(p.numel() for p in model.parameters()), 3079)
        self.assertEqual([type(m) for m in model.layers], [nn.Linear, nn.GELU, nn.LayerNorm, nn.Dropout, nn.Linear])
        self.assertEqual(model.layers[3].p, .1)
        for size in [1, 5, 128]:
            output = model(torch.zeros(size, 182))
            self.assertEqual(tuple(output.shape), (size, 7))
            self.assertTrue(torch.isfinite(output).all())
        for bad in [torch.zeros(2, 7, 26), torch.zeros(2, 181), torch.zeros(182)]:
            with self.assertRaisesRegex(ValueError, "\\[B,182\\]"):
                model(bad)

    def test_nan_inf_are_rejected_and_all_parameters_have_finite_gradients(self):
        model = SupervisedTabularMLP()
        for value in [float("nan"), float("inf")]:
            x = torch.zeros(2, 182); x[0, 0] = value
            with self.assertRaisesRegex(ValueError, "nonfinite"):
                model(x)
        x = torch.randn(10, 182); y = torch.randn(10, 7)
        loss = weighted_standardized_mse(model(x), y, torch.ones(10))
        loss.backward()
        for parameter in model.parameters():
            self.assertIsNotNone(parameter.grad)
            self.assertTrue(torch.isfinite(parameter.grad).all())
            self.assertGreater(parameter.grad.abs().sum().item(), 0.)

    def test_eval_dropout_off_and_prediction_is_batch_aligned(self):
        model = SupervisedTabularMLP()
        x = np.zeros((129, 182), np.float32)
        first = predict_standardized(model, x)
        second = predict_standardized(model, x)
        np.testing.assert_array_equal(first, second)
        self.assertFalse(model.training)
        self.assertEqual(first.shape, (129, 7))

    def test_inverse_athlete_weighted_mse_matches_equal_athlete_objective(self):
        predictions = torch.zeros(4, 7)
        truth = torch.tensor([[1.]*7]*3 + [[3.]*7])
        weights = torch.tensor([2/3]*3 + [2.])
        self.assertAlmostEqual(weighted_standardized_mse(predictions, truth, weights).item(), (1+9)/2)
        ids = np.array(["a"]*3 + ["b"])
        self.assertAlmostEqual(primary_score(truth.numpy(), predictions.numpy(), ids), 2.)

    def tiny_train(self, directory, **kwargs):
        rng = np.random.default_rng(12)
        x = rng.normal(size=(48, 182)).astype(np.float32)
        y = rng.normal(size=(48, 7))
        ids = np.array(["a"]*32 + ["b"]*16)
        config = MLPTrainingConfig(max_epochs=5, patience=3, batch_size=16)
        return train_mlp(x, y, ids, x[:20], y[:20], ids[:20], directory / "best.pt",
                         seed=1, variant="both", data_fingerprint="fixture", config=config, **kwargs), x[:20], y[:20], ids[:20]

    def test_best_checkpoint_reloads_exact_predictions_and_minimum_metric(self):
        with tempfile.TemporaryDirectory() as temp:
            result, x, y, ids = self.tiny_train(Path(temp))
            model, prediction, history, record = result
            restored, checkpoint = reload_checkpoint(Path(temp)/"best.pt", "both", "fixture")
            np.testing.assert_array_equal(prediction, predict_standardized(restored, x, checkpoint["config"]["batch_size"]))
            # Different CPU matrix batch shapes can round float32 differently.
            np.testing.assert_allclose(prediction, predict_standardized(restored, x), rtol=1e-5, atol=1e-6)
            self.assertAlmostEqual(primary_score(y, prediction, ids), record["validation_primary_MAE"])
            self.assertEqual(checkpoint["epoch"], record["best_epoch"])
            self.assertEqual(record["validation_primary_MAE"], min(r["validation_primary_MAE"] for r in history))
            self.assertTrue(record["checkpoint_reload_exact"])
            with self.assertRaisesRegex(ValueError, "fingerprint"):
                reload_checkpoint(Path(temp)/"best.pt", expected_data_fingerprint="other-data")

    def test_early_stopping_restores_earlier_epoch_instead_of_last_epoch(self):
        with tempfile.TemporaryDirectory() as temp:
            # Deliberately worsening validation endpoint: patience counts only it.
            with patch("synth_v0.supervised_mlp.primary_score", side_effect=[.4, .3, .5, .6, .7]):
                result, _, _, _ = self.tiny_train(Path(temp))
            _, _, history, record = result
            self.assertEqual(record["best_epoch"], 2)
            self.assertEqual(record["epochs_run"], 5)
            self.assertEqual(record["validation_primary_MAE"], .3)
            self.assertFalse(history[-1]["selected_checkpoint_updated"])
            # Same last-epoch count could be cap or patience; best epoch still2.
            _, saved = reload_checkpoint(Path(temp)/"best.pt")
            self.assertEqual(saved["epoch"], 2)

    def test_fixed_seed_repeated_training_is_identical(self):
        with tempfile.TemporaryDirectory() as temp:
            first, _, _, _ = self.tiny_train(Path(temp)/"first")
            second, _, _, _ = self.tiny_train(Path(temp)/"second")
            np.testing.assert_array_equal(first[1], second[1])
            self.assertEqual(first[2], second[2])

    def test_seed_mean_comparison_averages_errors_not_ensemble_predictions(self):
        truth = np.zeros((4, 7)); ids = np.array(["a"]*3 + ["b"])
        result = paired_seed_mean_comparison(truth, [np.ones_like(truth), -np.ones_like(truth)],
            [np.ones_like(truth)*2], ids, np.ones(7), "mlp", "ref", "inclusive")
        self.assertEqual(result["model_seed_mean_MAE_std"], 1.)
        self.assertEqual(result["skill"], .5)
        self.assertEqual(result["difference_ci_low"], -1.)


class VerifiedMLPDataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.workspace = Path(__file__).resolve().parents[2]
        cls.baselines = cls.workspace / "analysis/baselines_h7"
        cls.pipeline = cls.workspace / "analysis/pipeline_h7"
        if not cls.baselines.is_dir():
            raise unittest.SkipTest("Local verified SoccerMon baseline artifacts are absent")
        cls.train, cls.scaler, cls.train_manifest = load_development_windows(cls.baselines, cls.pipeline, "train")
        cls.val, _, cls.val_manifest = load_development_windows(cls.baselines, cls.pipeline, "validation")

    def test_actual_input_shape_counts_and_validation_manifest_keys(self):
        self.assertEqual(prepare_inputs(self.train, "both").shape, (11775, 182))
        self.assertEqual(prepare_inputs(self.val, "both").shape, (2607, 182))
        np.testing.assert_array_equal(self.val.window_id, self.val_manifest.window_id)
        np.testing.assert_array_equal(self.train.window_id, self.train_manifest.window_id)
        self.assertFalse(set(self.train.window_id) & set(self.val.window_id))
        self.assertEqual(len(np.unique(self.train.athlete_id)), 45)
        self.assertEqual(len(np.unique(self.val.athlete_id)), 47)

    def test_strict_wellness_only_neutralizes_all_training_values_masks_and_metadata(self):
        windows = self.train
        first = prepare_inputs(windows, "wellness_only")
        daily = first.reshape(-1, 7, 26)
        np.testing.assert_array_equal(daily[:, :, :6], 0.)
        np.testing.assert_array_equal(daily[:, :, [20, 22, 24]], 0.)
        np.testing.assert_array_equal(daily[:, :, 6:20], windows.wellness.astype(np.float32))
        np.testing.assert_array_equal(daily[:, :, [21, 23, 25]], windows.metadata[:, :, [1, 3, 5]].astype(np.float32))
        # Arbitrary training perturbation cannot change strict model inputs.
        metadata = windows.metadata.copy(); metadata[:, :, [0, 2, 4]] = 17.
        altered = replace(windows, training=np.ones_like(windows.training)*99., metadata=metadata,
                          training_present=~windows.training_present,
                          training_present_cohort=~windows.training_present_cohort)
        second = prepare_inputs(altered, "wellness_only")
        np.testing.assert_array_equal(first, second)
        torch.manual_seed(0); model = SupervisedTabularMLP()
        np.testing.assert_array_equal(predict_standardized(model, first[:30]), predict_standardized(model, second[:30]))
        with self.assertRaisesRegex(ValueError, "Only both"):
            prepare_inputs(windows, "metadata_only")

    def test_no_test_purged_or_arbitrary_filename_can_be_loaded(self):
        # Guards run before ANY filesystem access, including missing paths.
        for split in ["test", "purged", "out", "test_tensors.npz", "../test"]:
            with self.assertRaisesRegex(ValueError, "test keys are prohibited"):
                load_development_windows(Path("does-not-exist"), Path("does-not-exist"), split)

    def test_manifest_with_test_target_is_rejected_even_with_updated_local_hash(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            needed = ["baseline_protocol.json", "normalization.json", "validation_window_manifest.csv", "validation_tensors.npz", "verification.json"]
            for name in needed:
                (root/name).write_bytes((self.baselines/name).read_bytes())
            frame = self.val_manifest.copy()
            frame.loc[0, "target_date"] = "2021-10-08"
            frame.loc[0, "window_id"] = f"{frame.athlete_id.iloc[0]}|2021-10-08|H7"
            frame.to_csv(root/"validation_window_manifest.csv", index=False)
            proof = json.loads((root/"verification.json").read_text())
            proof["artifact_sha256"]["validation_window_manifest.csv"] = hashlib.sha256((root/"validation_window_manifest.csv").read_bytes()).hexdigest()
            (root/"verification.json").write_text(json.dumps(proof))
            with self.assertRaisesRegex(ValueError, "existing target keys"):
                load_development_windows(root, self.pipeline, "validation")

    def test_tensor_test_key_cannot_hide_behind_a_valid_manifest(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            needed = ["baseline_protocol.json", "normalization.json", "validation_window_manifest.csv", "verification.json"]
            for name in needed:
                (root/name).write_bytes((self.baselines/name).read_bytes())
            with np.load(self.baselines/"validation_tensors.npz", allow_pickle=False) as saved:
                pack = {name: saved[name].copy() for name in saved.files}
            pack["window_id"][0] = pack["window_id"][0].replace("2021-07", "2021-10")
            np.savez_compressed(root/"validation_tensors.npz", **pack)
            proof = json.loads((root/"verification.json").read_text())
            proof["artifact_sha256"]["validation_tensors.npz"] = hashlib.sha256((root/"validation_tensors.npz").read_bytes()).hexdigest()
            (root/"verification.json").write_text(json.dumps(proof))
            with self.assertRaisesRegex(ValueError, "Tensor forecast keys"):
                load_development_windows(root, self.pipeline, "validation")

    def test_runner_saves_six_checkpoints_metrics_and_separate_bootstrap_seed(self):
        # Bounded end-to-end I/O check; scientific runs use the unpatched100 cap.
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp)/"mlp"
            with patch("run_supervised_mlp.MLPTrainingConfig", return_value=MLPTrainingConfig(max_epochs=1, patience=1)):
                with contextlib.redirect_stdout(io.StringIO()):
                    records, summary, _ = run(self.baselines, self.pipeline, output)
            self.assertEqual(len(records), 6)
            self.assertTrue(records.checkpoint_reload_exact.all())
            self.assertEqual(len(list(output.rglob("best_checkpoint.pt"))), 6)
            intervals = pd.read_csv(output/"paired_athlete_intervals_per_seed.csv")
            self.assertEqual(set(intervals.seed), {0, 1, 2})
            self.assertEqual(set(intervals.bootstrap_seed), {1729})
            saved = pd.read_csv(output/"validation_predictions.csv")
            self.assertEqual(set(saved.window_id), set(self.val.window_id))
            self.assertTrue((saved.groupby(["variant", "seed"]).size() == 2607).all())
            self.assertEqual(set(summary.variant), {"both", "wellness_only"})
            self.assertFalse(json.loads((output/"verification.json").read_text())["test_evaluation_performed"])


if __name__ == "__main__":
    unittest.main()
