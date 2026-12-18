"""Focused shape, order, missingness, leakage and checkpoint tests for GRU."""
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

from run_supervised_gru import run,score_validation
from synth_v0.mlp_data import load_development_windows
from synth_v0.supervised_gru import (
    GRUTrainingConfig,SupervisedGRU,prepare_daily_inputs,predict_standardized,
    reload_gru_checkpoint,train_gru,weighted_standardized_mse,
)


class GRUModelTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1);torch.manual_seed(0)

    def test_exact_architecture_shapes_and_parameter_count(self):
        model=SupervisedGRU()
        self.assertEqual(sum(p.numel() for p in model.parameters()),2231)
        self.assertEqual((model.gru.input_size,model.gru.hidden_size,model.gru.num_layers),(26,16,1))
        self.assertTrue(model.gru.batch_first);self.assertFalse(model.gru.bidirectional)
        self.assertEqual(model.dropout.p,.1)
        self.assertEqual(list(inspect.signature(model.forward).parameters),["x"])
        for batch in [1,5,128]:
            x=torch.zeros(batch,7,26)
            self.assertEqual(tuple(model(x).shape),(batch,7))
            self.assertEqual(tuple(model.final_hidden(x).shape),(batch,16))
            _,hidden=model.gru(x)
            self.assertEqual(tuple(hidden.shape),(1,batch,16))
            self.assertTrue(torch.isfinite(model(x)).all())
        for bad in [torch.zeros(2,182),torch.zeros(2,6,26),torch.zeros(2,7,25)]:
            with self.assertRaisesRegex(ValueError,"\\[B,7,26\\]"):model(bad)

    def test_nonfinite_rejected_finite_gradients_and_optimizer_update(self):
        model=SupervisedGRU()
        for value in [float("nan"),float("inf")]:
            x=torch.zeros(2,7,26);x[0,0,0]=value
            with self.assertRaisesRegex(ValueError,"nonfinite"):model(x)
        before={name:p.detach().clone() for name,p in model.named_parameters()}
        optimizer=torch.optim.AdamW(model.parameters(),lr=1e-3,weight_decay=1e-4)
        loss=weighted_standardized_mse(model(torch.randn(8,7,26)),torch.randn(8,7),torch.ones(8))
        loss.backward()
        for p in model.parameters():
            self.assertIsNotNone(p.grad);self.assertTrue(torch.isfinite(p.grad).all());self.assertGreater(p.grad.abs().sum().item(),0.)
        nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        optimizer.step()
        self.assertTrue(all(not torch.equal(before[name],p.detach()) for name,p in model.named_parameters()))

    def test_no_hidden_state_carryover_and_no_batch_order_dependence(self):
        model=SupervisedGRU().eval()
        x=torch.randn(4,7,26)
        with torch.no_grad():
            first=model(x).clone()
            model(torch.randn_like(x))
            np.testing.assert_array_equal(first.numpy(),model(x).numpy())
            np.testing.assert_allclose(first.numpy(),model(x.flip(0)).flip(0).numpy(),rtol=1e-6,atol=1e-7)
            separate=torch.cat([model(row[None]) for row in x])
            np.testing.assert_allclose(first.numpy(),separate.numpy(),rtol=1e-6,atol=1e-7)

    def test_temporal_order_can_change_predictions(self):
        model=SupervisedGRU().eval()
        x=torch.randn(5,7,26)
        with torch.no_grad():
            first=model(x)
            reversed_prediction=model(x.flip(1))
        self.assertFalse(torch.allclose(first,reversed_prediction,rtol=1e-5,atol=1e-6))

    def fixture_train(self,directory):
        rng=np.random.default_rng(12)
        x=rng.normal(size=(48,7,26)).astype(np.float32);y=rng.normal(size=(48,7))
        ids=np.array(["a"]*32+["b"]*16)
        original=x.copy()
        result=train_gru(x,y,ids,x[:20],y[:20],ids[:20],directory/"best.pt",1,"both","fixture",
            GRUTrainingConfig(max_epochs=6,patience=2,batch_size=16))
        np.testing.assert_array_equal(x,original)
        return result,x[:20]

    def test_checkpoint_reload_and_minimum_validation_selection(self):
        with tempfile.TemporaryDirectory() as temp:
            result,x=self.fixture_train(Path(temp))
            _,prediction,history,record=result
            restored,checkpoint=reload_gru_checkpoint(Path(temp)/"best.pt","both","fixture")
            np.testing.assert_array_equal(prediction,predict_standardized(restored,x,checkpoint["config"]["batch_size"]))
            self.assertEqual(record["validation_primary_MAE"],min(r["validation_primary_MAE"] for r in history))
            self.assertEqual(record["best_epoch"],checkpoint["epoch"])
            with self.assertRaisesRegex(ValueError,"fingerprint"):reload_gru_checkpoint(Path(temp)/"best.pt",expected_data_fingerprint="other")

    def test_patience_stops_and_restores_earlier_checkpoint(self):
        with tempfile.TemporaryDirectory() as temp:
            with patch("synth_v0.supervised_gru.primary_score",side_effect=[.4,.3,.5,.6]):
                result,_=self.fixture_train(Path(temp))
            self.assertEqual(result[3]["best_epoch"],2)
            self.assertEqual(result[3]["epochs_run"],4)
            self.assertEqual(result[3]["stop_reason"],"validation_patience")

    def test_seed_is_explicit_and_training_reproducible(self):
        with tempfile.TemporaryDirectory() as temp:
            first,_=self.fixture_train(Path(temp)/"a");second,_=self.fixture_train(Path(temp)/"b")
            np.testing.assert_array_equal(first[1],second[1]);self.assertEqual(first[2],second[2])
        x=np.zeros((2,7,26),np.float32);y=np.zeros((2,7));ids=np.array(["a","a"])
        with self.assertRaisesRegex(ValueError,"explicit seeds"):
            train_gru(x,y,ids,x,y,ids,"unused.pt",3,"both","fixture")

    def test_training_rejects_leaking_strict_variant(self):
        x=np.ones((2,7,26),np.float32);y=np.zeros((2,7));ids=np.array(["a","a"])
        with self.assertRaisesRegex(ValueError,"training-derived"):
            train_gru(x,y,ids,x,y,ids,"unused.pt",0,"wellness_only","fixture")


class VerifiedGRUDataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root=Path(__file__).resolve().parents[2]
        cls.baselines=root/"analysis/baselines_h7";cls.pipeline=root/"analysis/pipeline_h7";cls.mlp=root/"analysis/supervised_mlp_h7"
        if not cls.baselines.is_dir():raise unittest.SkipTest("Verified local export artifacts unavailable")
        cls.train,cls.scaler,cls.train_manifest=load_development_windows(cls.baselines,cls.pipeline,"train")
        cls.val,_,cls.val_manifest=load_development_windows(cls.baselines,cls.pipeline,"validation")

    def test_daily_input_order_matches_unmodified_calendar_positions(self):
        x=prepare_daily_inputs(self.train,"both")
        self.assertEqual(x.shape,(11775,7,26))
        np.testing.assert_array_equal(x[:,:,:6],self.train.training.astype(np.float32))
        np.testing.assert_array_equal(x[:,:,6:20],self.train.wellness.astype(np.float32))
        np.testing.assert_array_equal(x[:,:,20:],self.train.metadata.astype(np.float32))
        for day in range(1,7):
            later=pd.to_datetime(self.train_manifest[f"history_{day+1:02d}_date"])
            earlier=pd.to_datetime(self.train_manifest[f"history_{day:02d}_date"])
            self.assertTrue((later-earlier).eq(pd.Timedelta(days=1)).all())

    def test_strict_control_neutralizes_all_training_fields(self):
        first=prepare_daily_inputs(self.val,"wellness_only")
        np.testing.assert_array_equal(first[:,:,:6],0.);np.testing.assert_array_equal(first[:,:,[20,22,24]],0.)
        metadata=self.val.metadata.copy();metadata[:,:,[0,2,4]]=999.
        other=replace(self.val,training=np.ones_like(self.val.training)*17.,metadata=metadata,
                      training_present=~self.val.training_present,training_present_cohort=~self.val.training_present_cohort)
        np.testing.assert_array_equal(first,prepare_daily_inputs(other,"wellness_only"))
        np.testing.assert_array_equal(first[:,:,6:20],self.val.wellness.astype(np.float32))
        np.testing.assert_array_equal(first[:,:,[21,23,25]],self.val.metadata[:,:,[1,3,5]].astype(np.float32))

    def test_identity_and_team_are_not_model_inputs(self):
        altered=replace(self.val,athlete_id=np.full(len(self.val.window_id),"changed"),team=np.full(len(self.val.window_id),"changed"))
        for variant in ["both","wellness_only"]:
            np.testing.assert_array_equal(prepare_daily_inputs(self.val,variant),prepare_daily_inputs(altered,variant))

    def test_scaler_reused_exactly_and_validation_keys_match_manifest(self):
        original=json.loads((self.baselines/"normalization.json").read_text())
        self.assertEqual(original,self.scaler.to_dict())
        self.assertEqual((self.baselines/"normalization.json").read_bytes(),(self.mlp/"normalization.json").read_bytes())
        np.testing.assert_array_equal(self.val.window_id,self.val_manifest.window_id)
        np.testing.assert_array_equal(self.train.window_id,self.train_manifest.window_id)

    def test_test_keys_cannot_be_loaded_or_scored(self):
        for split in ["test","purged","out"]:
            with self.assertRaisesRegex(ValueError,"test keys are prohibited"):load_development_windows("missing","missing",split)
        contaminated=replace(self.val,target_date=np.full(len(self.val.window_id),np.datetime64("2021-10-08")))
        with self.assertRaisesRegex(ValueError,"final test prohibited"):
            score_validation(contaminated,self.val.y_raw,self.scaler.wellness_scale,self.val.y_raw,self.val_manifest)
        manifest=self.val_manifest.copy();manifest.loc[0,"window_id"]="test-key"
        with self.assertRaisesRegex(ValueError,"manifest keys"):
            score_validation(self.val,self.val.y_raw,self.scaler.wellness_scale,self.val.y_raw,manifest)

    def test_end_to_end_artifact_export_and_known_unseen_strata(self):
        with tempfile.TemporaryDirectory() as temp:
            output=Path(temp)/"gru"
            with patch("run_supervised_gru.GRUTrainingConfig",return_value=GRUTrainingConfig(max_epochs=1,patience=1)):
                # Scientific protocol equality stays enforced; only the fixture
                # reference metadata config is patched, never persisted input.
                from run_supervised_gru import read_json as original_read_json
                def fixture_read_json(path):
                    value=original_read_json(path)
                    if Path(path).name=="mlp_protocol.json":value["config"]=dict(value["config"],max_epochs=1,patience=1)
                    return value
                with patch("run_supervised_gru.read_json",side_effect=fixture_read_json),contextlib.redirect_stdout(io.StringIO()):
                    records,_,_=run(self.baselines,self.pipeline,self.mlp,output)
            self.assertEqual(len(records),6);self.assertTrue(records.checkpoint_reload_exact.all())
            required=["protocol.json","training_config.json","model_summary.json","validation_metrics.csv",
                "per_variable_metrics.csv","seed_summary.csv","predictions_validation.csv","coverage.csv","checkpoint_manifest.json","verification.json"]
            self.assertTrue(all((output/name).is_file() for name in required))
            predictions=pd.read_csv(output/"predictions_validation.csv")
            self.assertEqual(set(predictions.window_id),set(self.val.window_id))
            self.assertTrue((predictions.groupby(["variant","seed"]).size()==2607).all())
            self.assertEqual(len(list(output.rglob("best_checkpoint.pt"))),6)
            strata=pd.read_csv(output/"known_unseen_metrics.csv")
            self.assertEqual(set(strata.stratum),{"known_training_athlete","newly_appearing_athlete"})
            self.assertFalse(json.loads((output/"verification.json").read_text())["test_evaluation_performed"])


if __name__=="__main__":unittest.main()
