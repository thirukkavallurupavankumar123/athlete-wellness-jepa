"""JEPA gradient/EMA/future isolation and train-only probe contract tests."""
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

from run_jepa_attention import run
from run_supervised_attention import score_validation
from synth_v0.jepa_attention import (
    AttentionJEPA, training_loss, variance_penalty, latent_diagnostics,
    extract_representations, parameter_counts,
)
from synth_v0.jepa_probes import fit_probe, FrozenProbe, check_keys
from synth_v0.jepa_training import JEPATrainingConfig, train_jepa, reload_checkpoint
from synth_v0.mlp_data import load_development_windows
from synth_v0.supervised_attention import SupervisedFusion, prepare_inputs


def batch(n=8):
    x = torch.randn(n,7,26); x[:,:,20:24] = 1.; x[:,:,24:] = torch.rand(n,7,2)
    future = torch.cat([torch.randn(n,7),torch.ones(n,7)],dim=1)
    return x,future


class JEPAModelTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1); torch.manual_seed(0)

    def test_exact_architecture_and_parameters(self):
        torch.manual_seed(7); supervised = SupervisedFusion("attention")
        torch.manual_seed(7); model = AttentionJEPA()
        for name,module in [("registry",supervised.registry),("fusion",supervised.fusion),("gru",supervised.gru)]:
            for key,value in module.state_dict().items():
                torch.testing.assert_close(value,getattr(model.backbone,name).state_dict()[key],rtol=0,atol=0)
        self.assertEqual(parameter_counts()["online_trainable"],5632)
        self.assertEqual(parameter_counts()["frozen_target"],544)
        x,future = batch()
        self.assertEqual(tuple(model(x)["prediction"].shape),(8,16))
        self.assertEqual(tuple(model(x)["context"].shape),(8,16))
        self.assertEqual(tuple(model.encode_target(future).shape),(8,16))
        self.assertEqual(list(inspect.signature(model.forward).parameters),["history"])

    def test_initial_target_equality_frozen_optimizer_excluded_and_always_eval(self):
        model = AttentionJEPA()
        for key,value in model.online_wellness_encoder.state_dict().items():
            torch.testing.assert_close(value,model.target_encoder.state_dict()[key],rtol=0,atol=0)
        self.assertTrue(all(not p.requires_grad for p in model.target_encoder.parameters()))
        optimizer = torch.optim.AdamW(model.online_parameters(),lr=1e-3)
        ids = {id(p) for group in optimizer.param_groups for p in group["params"]}
        self.assertFalse(ids & {id(p) for p in model.target_encoder.parameters()})
        for mode in [True,False,True]:
            model.train(mode); self.assertFalse(model.target_encoder.training)
            self.assertTrue(all(not child.training for child in model.target_encoder.modules()))

    def test_online_gradient_path_target_stop_gradient_and_optimizer_updates(self):
        model = AttentionJEPA().train(); x,future = batch()
        optimizer = torch.optim.AdamW(model.online_parameters(),lr=1e-3,weight_decay=1e-4)
        target_before = [p.detach().clone() for p in model.target_encoder.parameters()]
        loss,parts = training_loss(model,x,future,torch.ones(8))
        self.assertTrue(torch.isfinite(loss)); loss.backward()
        for module in [model.backbone.registry.encoder_for("training"),model.online_wellness_encoder,
                       model.backbone.fusion.attention,model.backbone.gru,model.predictor]:
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in module.parameters()))
            self.assertGreater(sum(p.grad.abs().sum().item() for p in module.parameters()),0.)
        self.assertTrue(all(p.grad is None for p in model.target_encoder.parameters()))
        optimizer.step()
        for old,new in zip(target_before,model.target_encoder.parameters()):
            torch.testing.assert_close(old,new,rtol=0,atol=0)
        self.assertTrue(all(torch.isfinite(value) for value in parts.values()))

    def test_ema_after_step_moves_target_toward_online_exactly(self):
        model = AttentionJEPA(); x,future = batch()
        optimizer = torch.optim.AdamW(model.online_parameters(),lr=1e-3)
        training_loss(model,x,future,torch.ones(8))[0].backward(); optimizer.step()
        before = {name:p.detach().clone() for name,p in model.target_encoder.named_parameters()}
        online = dict(model.online_wellness_encoder.named_parameters())
        old_distance = sum((before[name]-p).square().sum().item() for name,p in online.items())
        model.update_ema()
        new_distance = 0.
        for name,p in model.target_encoder.named_parameters():
            torch.testing.assert_close(p,0.99*before[name]+0.01*online[name],rtol=1e-6,atol=1e-7)
            new_distance += (p-online[name]).square().sum().item()
        self.assertGreater(old_distance,0.); self.assertLess(new_distance,old_distance)
        self.assertTrue(any(not torch.equal(before[name],p) for name,p in model.target_encoder.named_parameters()))
        self.assertTrue(all(p.grad is None for p in model.target_encoder.parameters()))

    def test_ema_named_buffer_policy(self):
        model = AttentionJEPA()
        self.assertEqual(len(list(model.target_encoder.buffers())),0)
        model.online_wellness_encoder.register_buffer("test_counter",torch.tensor(8))
        model.target_encoder.register_buffer("test_counter",torch.tensor(1))
        model.update_ema()
        self.assertEqual(model.target_encoder.test_counter.item(),8)

    def test_variance_formula_constant_singleton_and_scale_invariance(self):
        z = torch.randn(32,16)
        norm = torch.nn.functional.normalize(z,dim=-1)
        expected = torch.relu(.125-torch.sqrt(norm.var(0,correction=0)+1e-4)).mean()
        torch.testing.assert_close(variance_penalty(z),expected,rtol=0,atol=0)
        torch.testing.assert_close(variance_penalty(z),variance_penalty(z*20),atol=1e-7,rtol=1e-6)
        for constant in [torch.ones(8,16),torch.zeros(8,16),torch.ones(1,16)]:
            self.assertAlmostEqual(variance_penalty(constant).item(),.115,places=6)

    def test_constant_effective_rank_zero_and_nonconstant_diagnostics(self):
        for constant in [np.ones((20,16)),np.zeros((20,16))]:
            stats = latent_diagnostics(constant)
            self.assertEqual(stats["centered_effective_rank"],0.)
            self.assertEqual(stats["normalized_mean_std_ratio"],0.)
            self.assertTrue(stats["constant_screen"])
        stats = latent_diagnostics(np.random.default_rng(3).normal(size=(100,16)))
        self.assertGreater(stats["centered_effective_rank"],2.)
        self.assertEqual(len(stats["covariance_eigenvalues"]),16)
        self.assertEqual(len(stats["raw_coordinate_std"]),16)

    def test_future_cannot_enter_context_or_prediction(self):
        model = AttentionJEPA().eval(); x,future = batch()
        other = future.clone(); other[:,:7] += 100.
        first = extract_representations(model,x.numpy(),future.numpy())
        second = extract_representations(model,x.numpy(),other.numpy())
        for latent in ["context","prediction"]:
            np.testing.assert_array_equal(first[latent],second[latent])
        self.assertFalse(np.array_equal(first["target"],second["target"]))
        with self.assertRaises(TypeError): model(x,future)
        future.requires_grad_(True)
        target = model.encode_target(future)
        self.assertFalse(target.requires_grad)

    def test_future_contract_no_target_masks_or_gaps_in_history(self):
        model = AttentionJEPA(); x,future = batch()
        for bad in [torch.zeros(8,16),torch.zeros(8,14),torch.full((8,14),float("nan"))]:
            with self.assertRaises(ValueError): model.encode_target(bad)
        before = x.clone()
        training_loss(model,x,future,torch.ones(8))
        torch.testing.assert_close(before,x,rtol=0,atol=0)

    def test_strict_training_information_isolation(self):
        model = AttentionJEPA("wellness_only").eval(); x,future = batch()
        changed = x.clone(); changed[:,:,:6] = 999.; changed[:,:,[20,22,24]] = 999.
        with torch.no_grad():
            for latent in ["context","prediction"]:
                torch.testing.assert_close(model(x)[latent],model(changed)[latent],rtol=0,atol=0)

    def test_finite_forward_and_no_hidden_carryover(self):
        model = AttentionJEPA().eval(); x,future = batch()
        x[0,:,20:22] = 0.
        first = extract_representations(model,x.numpy(),future.numpy())
        model(batch()[0]); second = extract_representations(model,x.numpy(),future.numpy())
        for name in first:
            self.assertTrue(np.isfinite(first[name]).all()); np.testing.assert_array_equal(first[name],second[name])
        for value in [float("nan"),float("inf")]:
            bad = x.clone(); bad[0,0,0] = value
            with self.assertRaises(ValueError): model(bad)


class VerifiedJEPADataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = Path(__file__).resolve().parents[2]
        cls.baselines=cls.root/"analysis/baselines_h7"; cls.pipeline=cls.root/"analysis/pipeline_h7"
        cls.mlp=cls.root/"analysis/supervised_mlp_h7"; cls.gru=cls.root/"analysis/supervised_gru_h7"; cls.attention=cls.root/"analysis/supervised_attention_h7"
        if not cls.attention.is_dir(): raise unittest.SkipTest("Verified reference artifacts unavailable")
        cls.train,cls.scaler,cls.trm = load_development_windows(cls.baselines,cls.pipeline,"train")
        cls.val,_,cls.vam = load_development_windows(cls.baselines,cls.pipeline,"validation")

    def small(self):
        from run_supervised_attention import subset_windows
        train=subset_windows(self.train,np.arange(len(self.train.window_id))<48)
        val=subset_windows(self.val,np.arange(len(self.val.window_id))<24)
        return train,val,self.trm.iloc[:48].copy(),self.vam.iloc[:24].copy()

    def test_existing_keys_scaler_and_future_not_prepared_input(self):
        check_keys(self.train,self.trm,"train"); check_keys(self.val,self.vam,"validation")
        self.assertEqual((self.baselines/"normalization.json").read_bytes(),(self.attention/"normalization.json").read_bytes())
        other=replace(self.val,target_wellness=np.zeros_like(self.val.target_wellness),y_raw=np.ones_like(self.val.y_raw)*99.)
        for variant in ["both","wellness_only"]:
            np.testing.assert_array_equal(prepare_inputs(self.val,variant),prepare_inputs(other,variant))

    def test_test_keys_rejected_before_loading_or_probe_fitting(self):
        with self.assertRaisesRegex(ValueError,"test keys are prohibited"):
            load_development_windows("missing","missing","test")
        other=replace(self.val,target_date=np.full(len(self.val.window_id),np.datetime64("2021-10-08")))
        with self.assertRaisesRegex(ValueError,"final-test"):
            check_keys(other,self.vam,"validation")
        with self.assertRaisesRegex(ValueError,"final test prohibited"):
            score_validation(other,other.y_raw,self.scaler.wellness_scale,other.y_raw,self.vam)
        bad=self.trm.copy(); bad.loc[0,"split"]="test"
        with self.assertRaisesRegex(ValueError,"manifest"):
            fit_probe(np.zeros((11775,16)),self.train,bad,np.zeros((2607,16)),self.val,self.vam,self.scaler.wellness_scale)

    def test_frozen_probe_fits_train_only_and_reloads_exactly(self):
        train,val,trm,vam=self.small(); rng=np.random.default_rng(2)
        x=rng.normal(size=(len(train.window_id),16)); vx=rng.normal(size=(len(val.window_id),16))
        first=fit_probe(x,train,trm,vx,val,vam,self.scaler.wellness_scale,alphas=[1.])
        second=fit_probe(x,train,trm,vx*100,replace(val,y_raw=val.y_raw+100),vam,self.scaler.wellness_scale,alphas=[1.])
        for name in ["coefficients","intercept","feature_mean","feature_scale"]:
            np.testing.assert_array_equal(getattr(first,name),getattr(second,name))
        self.assertEqual(first.fit_rows,len(train.window_id))
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/"probe.npz"; first.save(path)
            np.testing.assert_array_equal(first.predict(vx),FrozenProbe.load(path).predict(vx))

    def test_demeaned_probe_is_separately_fitted_residual_target(self):
        train,val,trm,vam=self.small(); rng=np.random.default_rng(3)
        x=rng.normal(size=(48,16)); vx=rng.normal(size=(24,16))
        offset=np.repeat(np.arange(48)[:,None]/20.,7,axis=1)
        vaoffset=np.ones((24,7))
        regular=fit_probe(x,train,trm,vx,val,vam,self.scaler.wellness_scale,alphas=[1.])
        residual=fit_probe(x,train,trm,vx,val,vam,self.scaler.wellness_scale,offset,vaoffset,alphas=[1.])
        self.assertFalse(np.array_equal(regular.coefficients,residual.coefficients))

    def test_checkpoint_selection_reload_representations_and_patience(self):
        train,val,trm,vam=self.small()
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/"best.pt"
            result=train_jepa(train,val,trm,vam,self.scaler.wellness_scale,path,0,"both","fixture",JEPATrainingConfig(max_epochs=3,patience=2,evaluation_every=1,batch_size=16))
            model,cp=reload_checkpoint(path,"both","fixture")
            actual=extract_representations(model,prepare_inputs(val,"both"),val.target_wellness,16)
            for latent in actual: np.testing.assert_array_equal(actual[latent],result[1]["validation"][latent])
            np.testing.assert_array_equal(result[2].predict(actual["prediction"]),FrozenProbe.load(path.with_name("selected_prediction_probe.npz")).predict(actual["prediction"]))
            self.assertEqual(result[-1]["validation_primary_MAE"],min(row["validation_primary_MAE"] for row in result[3]))
            self.assertEqual(cp["optimizer_steps"],cp["epoch"]*3)

    def test_explicit_seed_and_reproducible_training(self):
        train,val,trm,vam=self.small(); config=JEPATrainingConfig(max_epochs=1,evaluation_every=1,batch_size=16)
        with tempfile.TemporaryDirectory() as directory:
            first=train_jepa(train,val,trm,vam,self.scaler.wellness_scale,Path(directory)/"a.pt",1,"both","fixture",config)
            second=train_jepa(train,val,trm,vam,self.scaler.wellness_scale,Path(directory)/"b.pt",1,"both","fixture",config)
            np.testing.assert_array_equal(first[1]["validation"]["prediction"],second[1]["validation"]["prediction"])
            self.assertEqual(first[3],second[3])
        with self.assertRaisesRegex(ValueError,"explicit seeds"):
            train_jepa(train,val,trm,vam,self.scaler.wellness_scale,"unused.pt",3,"both","fixture",config)

    def test_patience_counts_evaluations_and_ignores_latent_loss_for_selection(self):
        train,val,trm,vam=self.small()
        sequence=[self.scaler.wellness_scale*value for value in [.4,.3,.5,.6]]
        with tempfile.TemporaryDirectory() as directory, patch("synth_v0.jepa_training.equal_athlete_mae",side_effect=sequence):
            result=train_jepa(train,val,trm,vam,self.scaler.wellness_scale,Path(directory)/"best.pt",0,"both","fixture",
                              JEPATrainingConfig(max_epochs=10,patience=2,evaluation_every=2,batch_size=16))
        record=result[-1]
        self.assertEqual((record["best_epoch"],record["epochs_run"],record["evaluations_run"]),(4,8,4))
        self.assertEqual(record["stop_reason"],"validation_probe_patience")
        self.assertEqual([row["epoch"] for row in result[3] if row["validation_evaluated"]],[2,4,6,8])

    def test_probe_evaluation_does_not_change_neural_parameters(self):
        model=AttentionJEPA().eval(); train,val,trm,vam=self.small()
        before={name:p.detach().clone() for name,p in model.named_parameters()}
        tr=extract_representations(model,prepare_inputs(train,"both"),train.target_wellness)
        va=extract_representations(model,prepare_inputs(val,"both"),val.target_wellness)
        fit_probe(tr["prediction"],train,trm,va["prediction"],val,vam,self.scaler.wellness_scale)
        for name,p in model.named_parameters(): torch.testing.assert_close(before[name],p,rtol=0,atol=0)

    def test_end_to_end_six_exports_and_independent_verifier(self):
        from tools.verify_jepa_artifacts import verify
        with tempfile.TemporaryDirectory() as directory:
            out=Path(directory)/"jepa"
            with patch("run_jepa_attention.JEPATrainingConfig",return_value=JEPATrainingConfig(max_epochs=1,evaluation_every=1)), contextlib.redirect_stdout(io.StringIO()):
                # Freeze scientific max100 check; test changes only in-memory
                # reference configuration, never prior saved evidence.
                from run_jepa_attention import read_json as original
                def fixture_read(path):
                    value=original(path)
                    if Path(path).name=="protocol.json": value["config"]["max_epochs"]=1
                    return value
                with patch("run_jepa_attention.read_json",side_effect=fixture_read):
                    records,_,_=run(self.baselines,self.pipeline,self.mlp,self.gru,self.attention,out)
            self.assertEqual(len(records),6)
            for name in ["protocol.json","training_config.json","model_summary.json","parameter_counts.json","validation_metrics.csv","per_variable_metrics.csv","seed_summary.csv","probe_metrics.csv","latent_diagnostics.csv","predictions_validation.csv","representations_train.npz","representations_validation.npz","checkpoint_manifest.json","verification.json"]:
                self.assertTrue((out/name).is_file(),name)
            result=verify(self.baselines,self.pipeline,out)
            self.assertEqual(len(result["checks"]),6)


if __name__=="__main__": unittest.main()
