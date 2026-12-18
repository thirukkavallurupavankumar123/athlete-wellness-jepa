"""Focused registry, masking, fusion, protocol and checkpoint checks."""
from __future__ import annotations

import contextlib
import inspect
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

from run_supervised_attention import run, score_validation, VARIANTS
from synth_v0.mlp_data import load_development_windows
from synth_v0.supervised_attention import (
    ModalityEncoder, ModalityRegistry, DailyFusion, SupervisedFusion, prepare_inputs, parameter_counts,
)
from synth_v0.attention_training import (
    FusionTrainingConfig, train_fusion, reload_fusion_checkpoint, predict_standardized,
)


def valid_batch(batch=4):
    x = torch.randn(batch, 7, 26)
    x[:, :, 20:24] = 1.
    x[:, :, 24:] = torch.rand(batch, 7, 2)
    return x


class AttentionModelTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(0)

    def test_encoders_metadata_and_exact_architecture(self):
        model = SupervisedFusion()
        x = valid_batch()
        self.assertEqual(tuple(model.registry.encoder_for("training")(x[:, :, :6]).shape), (4, 7, 16))
        self.assertEqual(tuple(model.registry.encoder_for("wellness")(x[:, :, 6:20]).shape), (4, 7, 16))
        self.assertEqual(tuple(model.fusion.metadata_projection(x[:, :, 20:]).shape), (4, 7, 16))
        self.assertEqual(model.fusion.attention.num_heads, 2)
        self.assertEqual((model.gru.input_size, model.gru.hidden_size, model.gru.num_layers), (16, 16, 1))
        self.assertFalse(model.gru.bidirectional)
        self.assertEqual(list(inspect.signature(model.forward).parameters), ["x"])
        self.assertEqual(parameter_counts("attention")["total"], 5479)
        self.assertEqual(parameter_counts("concat")["total"], 4167)

    def test_daily_hidden_prediction_shapes(self):
        for kind in ["attention", "concat"]:
            model = SupervisedFusion(kind).eval()
            for batch in [1, 4, 128]:
                x = valid_batch(batch)
                states = model.daily_states(x)
                self.assertEqual(tuple(states.shape), (batch, 7, 16))
                self.assertEqual(tuple(model.final_hidden(x).shape), (batch, 16))
                self.assertEqual(tuple(model.gru(states)[1].shape), (1, batch, 16))
                self.assertEqual(tuple(model(x).shape), (batch, 7))
            for bad in [torch.zeros(2, 182), torch.zeros(2, 6, 26)]:
                with self.assertRaisesRegex(ValueError, "B,7,26"):
                    model(bad)

    def test_all_four_presence_cases_no_all_masked_call(self):
        model = SupervisedFusion().eval()
        x = valid_batch()
        x[0, :, 20:22] = torch.tensor([1., 1.])
        x[1, :, 20:22] = torch.tensor([1., 0.])
        x[2, :, 20:22] = torch.tensor([0., 1.])
        x[3, :, 20:22] = 0.
        calls = []
        def guard(module, args, kwargs):
            masks = kwargs["key_padding_mask"]
            calls.append(masks.clone())
            self.assertFalse(masks.all(1).any())
        handle = model.fusion.attention.register_forward_pre_hook(guard, with_kwargs=True)
        y = model(x)
        handle.remove()
        self.assertTrue(torch.isfinite(y).all())
        self.assertEqual(calls[0].shape, (21, 2))
        self.assertTrue((~calls[0]).sum(1).eq(1).any())
        self.assertTrue((~calls[0]).sum(1).eq(2).any())

    def test_all_empty_skips_attention_and_keeps_metadata(self):
        model = SupervisedFusion().eval()
        x = valid_batch(2)
        x[:, :, 20:22] = 0.
        with patch.object(model.fusion.attention, "forward", side_effect=AssertionError("all-masked attention")):
            states = model.daily_states(x)
            expected = model.fusion.daily_norm(model.fusion.empty_day + model.fusion.metadata_projection(x[:, :, 20:]))
            torch.testing.assert_close(states, expected, rtol=0, atol=0)
            y = model(x)
            self.assertTrue(torch.isfinite(y).all())
            altered = x.clone(); altered[:, :, 24:] = 0.
            self.assertFalse(torch.allclose(states, model.daily_states(altered)))
        model(x).square().mean().backward()
        self.assertGreater(model.fusion.empty_day.grad.abs().sum().item(), 0.)
        self.assertGreater(model.fusion.metadata_projection.weight.grad.abs().sum().item(), 0.)

    def test_absent_modality_data_cannot_influence_fused_state(self):
        for kind in ["attention", "concat"]:
            model = SupervisedFusion(kind).eval()
            x = valid_batch(2); x[:, :, 20] = 0.
            other = x.clone(); other[:, :, :6] = 12345.
            with torch.no_grad():
                torch.testing.assert_close(model(x), model(other), rtol=0, atol=0)
            x[:, :, 20:22] = 0.
            other = x.clone(); other[:, :, :20] = -999.
            with torch.no_grad():
                torch.testing.assert_close(model(x), model(other), rtol=0, atol=0)

    def test_dummy_third_modality_variable_k_and_stable_identity(self):
        registry = ModalityRegistry({"wellness": ModalityEncoder(14), "training": ModalityEncoder(6), "dummy": ModalityEncoder(3)}).eval()
        features = {name: torch.randn(2, 7, size) for name, size in [("wellness", 14), ("dummy", 3), ("training", 6)]}
        presence = {name: torch.ones(2, 7, dtype=torch.bool) for name in features}
        presence["dummy"][0, 0] = False
        tokens, masks = registry(features, presence)
        reverse = dict(reversed(list(features.items())))
        other, other_masks = registry(reverse, dict(reversed(list(presence.items()))))
        self.assertEqual(tuple(tokens.shape), (2, 7, 3, 16))
        torch.testing.assert_close(tokens, other, rtol=0, atol=0)
        torch.testing.assert_close(masks, other_masks, rtol=0, atol=0)
        for i, name in enumerate(registry.names):
            expected = registry.encoder_for(name)(features[name]) + registry.identity_for(name)
            torch.testing.assert_close(tokens[:, :, i][presence[name]], expected[presence[name]])
        for kind in ["attention", "concat"]:
            fusion = DailyFusion(3, kind).eval()
            result = fusion(tokens, masks, torch.zeros(2, 7, 6))
            self.assertEqual(tuple(result.shape), (2, 7, 16))
            self.assertTrue(torch.isfinite(result).all())
        with self.assertRaisesRegex(ValueError, "registered names"):
            registry({"dummy": features["dummy"]}, presence)

    def test_finite_nonzero_gradients_and_optimizer_updates(self):
        for kind in ["attention", "concat"]:
            model = SupervisedFusion(kind)
            x = valid_batch(6); x[0, :, 20:22] = 0.
            before = {name: p.detach().clone() for name, p in model.named_parameters()}
            optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
            (model(x) - torch.randn(6, 7)).square().mean().backward()
            for name, p in model.named_parameters():
                self.assertIsNotNone(p.grad, name)
                self.assertTrue(torch.isfinite(p.grad).all(), name)
                self.assertGreater(p.grad.abs().sum().item(), 0., name)
            nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            self.assertTrue(all(not torch.equal(before[name], p) for name, p in model.named_parameters()))

    def test_nonfinite_rejected(self):
        for value in [float("nan"), float("inf")]:
            x = valid_batch(); x[0, 0, 0] = value
            with self.assertRaisesRegex(ValueError, "Nonfinite"):
                SupervisedFusion()(x)

    def test_strict_model_neutralizes_training_token_and_metadata(self):
        for kind in ["attention", "concat"]:
            model = SupervisedFusion(kind, "wellness_only").eval()
            x = valid_batch(); other = x.clone()
            other[:, :, :6] = 999.; other[:, :, [20, 22, 24]] = 999.
            captured = []
            def hook(module, args, output):
                captured.append(output[1])
            handle = model.registry.register_forward_hook(hook)
            with torch.no_grad():
                torch.testing.assert_close(model(x), model(other), rtol=0, atol=0)
            handle.remove()
            index = model.registry.names.index("training")
            self.assertTrue(all(not mask[:, :, index].any() for mask in captured))

    def test_no_hidden_carryover_and_temporal_order_sensitivity(self):
        model = SupervisedFusion().eval(); x = valid_batch()
        with torch.no_grad():
            before = model(x).clone(); model(valid_batch())
            torch.testing.assert_close(before, model(x), rtol=0, atol=0)
            self.assertFalse(torch.allclose(before, model(x.flip(1))))

    def fixture(self, path, kind="attention"):
        x = valid_batch(24).numpy(); original = x.copy()
        rng = np.random.default_rng(5); y = rng.normal(size=(24, 7)); ids = np.array(["a"] * 16 + ["b"] * 8)
        result = train_fusion(x, y, ids, x[:12], y[:12], ids[:12], path/"best.pt", 1, "both", "fixture",
                              FusionTrainingConfig(max_epochs=4, patience=2, batch_size=8), fusion_kind=kind)
        np.testing.assert_array_equal(x, original)
        return result, x[:12]

    def test_checkpoint_restore_and_validation_selection(self):
        with tempfile.TemporaryDirectory() as directory:
            for kind in ["attention", "concat"]:
                path = Path(directory)/kind
                (_, prediction, history, record), x = self.fixture(path, kind)
                model, cp = reload_fusion_checkpoint(path/"best.pt", "both", "fixture", kind)
                np.testing.assert_array_equal(prediction, predict_standardized(model, x, 8))
                self.assertEqual(record["validation_primary_MAE"], min(row["validation_primary_MAE"] for row in history))
                with self.assertRaisesRegex(ValueError, "fusion kind"):
                    reload_fusion_checkpoint(path/"best.pt", expected_fusion_kind="wrong")

    def test_early_stopping_restores_earlier_primary_minimum(self):
        with tempfile.TemporaryDirectory() as directory, patch("synth_v0.attention_training.primary_score", side_effect=[.4, .3, .5, .6]):
            result, _ = self.fixture(Path(directory))
            self.assertEqual((result[3]["best_epoch"], result[3]["epochs_run"]), (2, 4))
            self.assertEqual(result[3]["stop_reason"], "validation_patience")

    def test_seed_reproducibility(self):
        with tempfile.TemporaryDirectory() as directory:
            torch.manual_seed(5); first, _ = self.fixture(Path(directory)/"first")
            torch.manual_seed(5); second, _ = self.fixture(Path(directory)/"second")
            np.testing.assert_array_equal(first[1], second[1]); self.assertEqual(first[2], second[2])
        x = valid_batch(2).numpy(); y = np.zeros((2, 7)); ids = np.array(["a", "a"])
        with self.assertRaisesRegex(ValueError, "explicit seeds"):
            train_fusion(x, y, ids, x, y, ids, "unused.pt", 3, "both", "fixture")
        with self.assertRaisesRegex(ValueError, "training-derived"):
            train_fusion(x, y, ids, x, y, ids, "unused.pt", 0, "wellness_only", "fixture")


class VerifiedAttentionDataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(__file__).resolve().parents[2]
        cls.baselines = root/"analysis/baselines_h7"; cls.pipeline = root/"analysis/pipeline_h7"
        cls.mlp = root/"analysis/supervised_mlp_h7"; cls.gru = root/"analysis/supervised_gru_h7"
        if not cls.gru.is_dir():
            raise unittest.SkipTest("Verified local artifacts unavailable")
        cls.val, cls.scaler, cls.manifest = load_development_windows(cls.baselines, cls.pipeline, "validation")

    def test_exact_scaler_and_forecast_keys(self):
        for root in [self.mlp, self.gru]:
            self.assertEqual((root/"normalization.json").read_bytes(), (self.baselines/"normalization.json").read_bytes())
            self.assertTrue(pd.read_csv(root/"validation_window_manifest.csv").equals(self.manifest))
        np.testing.assert_array_equal(self.val.window_id, self.manifest.window_id)
        x = prepare_inputs(self.val, "both")
        self.assertEqual(x.shape, (2607, 7, 26))
        np.testing.assert_array_equal(x[:, :, 6:20], self.val.wellness.astype(np.float32))

    def test_strict_preparation_and_identity_independence(self):
        x = prepare_inputs(self.val, "wellness_only")
        np.testing.assert_array_equal(x[:, :, :6], 0.)
        np.testing.assert_array_equal(x[:, :, [20, 22, 24]], 0.)
        metadata = self.val.metadata.copy(); metadata[:, :, [0, 2, 4]] = 0.
        other = replace(self.val, training=np.full_like(self.val.training, 99.), metadata=metadata,
                        training_present=np.zeros_like(self.val.training_present),
                        athlete_id=np.full_like(self.val.athlete_id, "changed"), team=np.full_like(self.val.team, "changed"))
        np.testing.assert_array_equal(x, prepare_inputs(other, "wellness_only"))
        bad = replace(self.val, training_present=~self.val.training_present)
        with self.assertRaisesRegex(ValueError, "presence flags"):
            prepare_inputs(bad, "both")

    def test_final_test_cannot_be_gathered_or_scored(self):
        with self.assertRaisesRegex(ValueError, "test keys are prohibited"):
            load_development_windows("missing", "missing", "test")
        other = replace(self.val, target_date=np.full(len(self.val.window_id), np.datetime64("2021-10-08")))
        with self.assertRaisesRegex(ValueError, "final test prohibited"):
            score_validation(other, other.y_raw, self.scaler.wellness_scale, other.y_raw, self.manifest)
        changed = self.manifest.copy(); changed.loc[0, "window_id"] = "test-key"
        with self.assertRaisesRegex(ValueError, "manifest keys"):
            score_validation(self.val, self.val.y_raw, self.scaler.wellness_scale, self.val.y_raw, changed)

    def test_end_to_end_twelve_exports_and_independent_verifier(self):
        from run_supervised_attention import read_json as original_read
        from tools.verify_attention_artifacts import verify
        def fixture_read(path):
            value = original_read(path)
            if Path(path).name in ["mlp_protocol.json", "protocol.json"] and "config" in value:
                value["config"] = dict(value["config"], max_epochs=1, patience=1)
            return value
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)/"attention"
            with patch("run_supervised_attention.FusionTrainingConfig", return_value=FusionTrainingConfig(max_epochs=1, patience=1)), patch("run_supervised_attention.read_json", side_effect=fixture_read), contextlib.redirect_stdout(io.StringIO()):
                records, _, _ = run(self.baselines, self.pipeline, self.mlp, self.gru, out)
            self.assertEqual(len(records), 12)
            for name in ["protocol.json", "training_config.json", "model_summary.json", "parameter_counts.json", "validation_metrics.csv", "per_variable_metrics.csv", "seed_summary.csv", "predictions_validation.csv", "coverage.csv", "checkpoint_manifest.json", "verification.json"]:
                self.assertTrue((out/name).is_file(), name)
            frame = pd.read_csv(out/"predictions_validation.csv")
            self.assertEqual(len(frame), 12 * len(self.val.window_id))
            self.assertFalse(frame.target_date.ge("2021-10-01").any())
            for variant in VARIANTS:
                for seed in [0, 1, 2]:
                    selected = frame.loc[frame.variant.eq(variant) & frame.seed.eq(seed)]
                    np.testing.assert_array_equal(selected.window_id, self.val.window_id)
            result = verify(self.baselines, self.pipeline, self.mlp, self.gru, out)
            self.assertEqual(len(result["checks"]), 12)


if __name__ == "__main__":
    unittest.main()
