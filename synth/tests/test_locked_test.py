"""Final-evaluation guard/metric tests on synthetic data only; no training."""
import ast
import csv
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from tests.test_calendar_pipeline import fixture
from synth_v0.soccermon import load_native_subjective, WELLNESS
from synth_v0.calendar_pipeline import CalendarConfig, build_calendar_days, build_window_manifest
from synth_v0.calendar_features import DayStandardizer, gather_windows
from synth_v0.calendar_baselines import MeanReference, history_predictions
from synth_v0.locked_test import (check_test_manifest, gather_locked_windows, score_locked,
    guard_unused_output, guard_unconsumed_test, verify_hashes, digest, model_specs,
    baseline_predictions, ModelSpec, predict_selected, run_final)
from synth_v0.supervised_mlp import prepare_inputs as mlp_inputs
from synth_v0.supervised_gru import prepare_daily_inputs
from synth_v0.supervised_attention import prepare_inputs as fusion_inputs, SupervisedFusion
from synth_v0.jepa_attention import AttentionJEPA
from synth_v0.jepa_probes import FrozenProbe


class LockedTestTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temp.name)
        source = cls.root/'synthetic'
        fixture(source)
        # Move a small synthetic January fixture to October; no study test file is read.
        for path in source.rglob('*.csv'):
            with path.open(newline='',encoding='utf-8') as stream: rows = list(csv.reader(stream))
            for row in rows[1:]:
                row[0] = (pd.to_datetime(row[0],format='%d.%m.%Y')+pd.Timedelta(days=273)).strftime('%d.%m.%Y')
            with path.open('w',newline='',encoding='utf-8') as stream: csv.writer(stream).writerows(rows)
        path = source/'training-load/session.json'
        sessions = json.loads(path.read_text(encoding='utf-8'))
        for rows in sessions.values():
            for row in rows:
                row['date'] = (pd.to_datetime(row['date'],format='%d.%m.%Y')+pd.Timedelta(days=273)).strftime('%d.%m.%Y')
        path.write_text(json.dumps(sessions),encoding='utf-8')
        cls.cfg = CalendarConfig()
        cls.day,_,_ = build_calendar_days(load_native_subjective(source),cls.cfg)
        cls.original = build_window_manifest(cls.day,cls.cfg)
        cls.manifest = cls.original.loc[cls.original.split.eq('test')&cls.original.cohort_inclusive].reset_index(drop=True)
        cls.scaler = DayStandardizer(np.arange(10,dtype=float),np.arange(1,11,dtype=float),{})
        cls.windows = gather_locked_windows(cls.day,cls.manifest,cls.scaler,cls.cfg)
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls): cls.temp.cleanup()

    def test_manifest_exact_count_keys_and_purge(self):
        check_test_manifest(self.manifest,self.original,self.cfg,len(self.manifest))
        with self.assertRaises(ValueError): check_test_manifest(self.manifest,self.original,self.cfg)
        bad = self.manifest.iloc[::-1]
        with self.assertRaises(ValueError): check_test_manifest(bad,self.original,self.cfg,len(bad))

    def test_non_test_and_changed_history_rejected(self):
        bad = self.manifest.copy(); bad.loc[0,'split']='val'
        with self.assertRaises(ValueError): gather_locked_windows(self.day,bad,self.scaler,self.cfg)
        bad = self.manifest.copy(); bad.loc[0,'history_01_date']+=pd.Timedelta(days=1)
        with self.assertRaises(ValueError): gather_locked_windows(self.day,bad,self.scaler,self.cfg)
        with self.assertRaises(ValueError): gather_locked_windows(self.day,self.manifest,self.scaler,replace(self.cfg,history_days=8))

    def test_saved_transform_shapes_and_no_refit(self):
        before = self.scaler.mean.copy(),self.scaler.scale.copy()
        with patch.object(DayStandardizer,'fit',side_effect=AssertionError('No scaler refit')):
            pack = gather_locked_windows(self.day,self.manifest,self.scaler,self.cfg)
        n = len(pack.window_id)
        self.assertEqual(pack.training.shape,(n,7,6)); self.assertEqual(pack.wellness.shape,(n,7,14))
        self.assertEqual(pack.metadata.shape,(n,7,6)); self.assertEqual(pack.flat_features().shape,(n,182))
        np.testing.assert_array_equal(self.scaler.mean,before[0]); np.testing.assert_array_equal(self.scaler.scale,before[1])
        np.testing.assert_allclose(pack.y_standardized,(pack.y_raw-self.scaler.wellness_mean)/self.scaler.wellness_scale)
        self.assertTrue(np.isfinite(pack.flat_features()).all())

    def test_gather_matches_existing_algorithm_without_changing_development_guard(self):
        # Only synthetic rows are relabeled to exercise the existing gather algorithm.
        with patch('synth_v0.calendar_features.validate_window_manifest'):
            equivalent = gather_windows(self.day,self.manifest.assign(split='val'),self.scaler,self.cfg)
        for name in self.windows.__dataclass_fields__:
            np.testing.assert_array_equal(getattr(equivalent,name),getattr(self.windows,name))
        with self.assertRaises(ValueError): gather_windows(self.day,self.manifest,self.scaler,self.cfg)

    def test_strict_masking_all_existing_preparations(self):
        for prepare in [mlp_inputs,prepare_daily_inputs,fusion_inputs]:
            strict = prepare(self.windows,'wellness_only').reshape(-1,7,26)
            self.assertTrue((strict[:,:,:6]==0).all()); self.assertTrue((strict[:,:,[20,22,24]]==0).all())
            both = prepare(self.windows,'both').reshape(-1,7,26)
            np.testing.assert_array_equal(strict[:,:,6:20],both[:,:,6:20])
            np.testing.assert_array_equal(strict[:,:,[21,23,25]],both[:,:,[21,23,25]])

    def test_future_values_never_enter_history(self):
        selected = self.manifest.iloc[[-1]].copy()
        first = gather_locked_windows(self.day,selected,self.scaler,self.cfg)
        changed = self.day.copy(); changed.loc[selected.target_day_index,WELLNESS]+=1
        second = gather_locked_windows(changed,selected,self.scaler,self.cfg)
        np.testing.assert_array_equal(first.flat_features(),second.flat_features())
        self.assertFalse(np.array_equal(first.y_raw,second.y_raw))

    def test_hash_change_and_path_escape_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); path = root/'frozen.txt'; path.write_text('original')
            sha = digest(path); verify_hashes(root,{'frozen.txt':sha})
            path.write_text('changed')
            with self.assertRaises(ValueError): verify_hashes(root,{'frozen.txt':sha})
            with self.assertRaises(ValueError): verify_hashes(root,{'../frozen.txt':sha})

    def test_existing_output_and_global_consumption_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); out = root/'final'; out.mkdir()
            guard_unused_output(out); guard_unconsumed_test(root)
            (out/'RUN_LOCK.json').write_text('{}')
            with self.assertRaises(ValueError): guard_unused_output(out)
            (root/'LOCKED_FINAL_TEST_H7.json').write_text('{}')
            with self.assertRaises(ValueError): guard_unconsumed_test(root)
            with patch('synth_v0.locked_test.preflight',side_effect=AssertionError('Must reject before preflight')):
                with self.assertRaises(ValueError): run_final(root,root/'different',Path(__file__).parents[1])

    def test_primary_metric_uses_athletes_and_saved_scale(self):
        prediction = self.windows.y_raw.copy()
        ids = self.windows.athlete_id
        prediction[ids==ids[0]]+=2; prediction[ids!=ids[0]]+=4
        result = score_locked(self.windows,prediction,self.scaler,prediction,self.manifest)
        score = result.loc[result.variable.eq('ALL')].iloc[0]
        self.assertAlmostEqual(score.equal_athlete_MAE_std,float((3/self.scaler.wellness_scale).mean()))
        self.assertAlmostEqual(score.equal_athlete_RMSE_std,float((3/self.scaler.wellness_scale).mean()))

    def test_score_rejects_wrong_keys_dates_and_nonfinite(self):
        pred = self.windows.y_raw.copy()
        with self.assertRaises(ValueError): score_locked(self.windows,pred,self.scaler,pred,self.manifest.iloc[::-1])
        with self.assertRaises(ValueError): score_locked(replace(self.windows,target_date=np.full(len(pred),np.datetime64('2021-09-01'))),pred,self.scaler,pred,self.manifest)
        pred[0,0]=np.nan
        with self.assertRaises(ValueError): score_locked(self.windows,pred,self.scaler,pred,self.manifest)

    def test_no_training_fitting_optimizer_or_selection_call(self):
        source = (Path(__file__).parents[1]/'synth_v0/locked_test.py').read_text(encoding='utf-8')
        tree = ast.parse(source)
        calls = [node.func.attr if isinstance(node.func,ast.Attribute) else node.func.id if isinstance(node.func,ast.Name) else '' for node in ast.walk(tree) if isinstance(node,ast.Call)]
        forbidden = {'fit','fit_ridge','fit_probe','train_mlp','train_gru','train_fusion','train_jepa','backward','step','update_ema','AdamW','save'}
        self.assertFalse(forbidden.intersection(calls))

    def test_frozen_model_set_and_seeds(self):
        specs = model_specs()
        self.assertEqual(len(specs),30)
        self.assertEqual({s.seed for s in specs},{0,1,2})
        self.assertEqual(len({(s.name,s.seed) for s in specs}),30)
        self.assertEqual({s.name for s in specs},
                         {f'{family}_{variant}' for family in ['attention','concat','gru','mlp','jepa']
                          for variant in ['both','wellness_only']})
        self.assertEqual(ModelSpec('attention_both','attention','both',0,'attention').directory({'attention':Path('root')}),Path('root/attention_both/seed_0'))

    def test_neural_inference_frozen_no_grad_and_hidden_carry(self):
        model = SupervisedFusion('attention').eval().requires_grad_(False)
        spec = ModelSpec('attention_both','attention','both',0,'attention')
        before = {name:value.clone() for name,value in model.state_dict().items()}
        prediction = predict_selected(spec,model,None,self.windows,self.scaler)
        self.assertEqual(prediction.shape,self.windows.y_raw.shape)
        np.testing.assert_array_equal(prediction,predict_selected(spec,model,None,self.windows,self.scaler))
        for name,value in model.state_dict().items(): self.assertTrue(torch.equal(value,before[name]))
        self.assertTrue(all(p.grad is None for p in model.parameters()))
        model.train()
        with self.assertRaises(ValueError): predict_selected(spec,model,None,self.windows,self.scaler)

    def test_jepa_uses_saved_probe_and_never_future_or_ema(self):
        model = AttentionJEPA().eval().requires_grad_(False)
        probe = FrozenProbe(np.zeros(16),np.ones(16),np.ones((16,7)),np.zeros(7),np.ones(7),np.zeros((6,7)),'synthetic',1)
        spec = ModelSpec('jepa_both','jepa','both',0)
        with patch.object(model,'encode_target',side_effect=AssertionError('No future branch')), patch.object(model,'update_ema',side_effect=AssertionError('No EMA update')):
            first = predict_selected(spec,model,probe,self.windows,self.scaler)
            changed = replace(self.windows,y_raw=self.windows.y_raw+10,target_wellness=self.windows.target_wellness+10)
            second = predict_selected(spec,model,probe,changed,self.scaler)
        np.testing.assert_array_equal(first,second)

    def test_changed_historical_parameter_flags_reject_before_inference(self):
        model = SupervisedFusion('attention').eval()
        model._historical_requires_grad_flags = {name:p.requires_grad for name,p in model.named_parameters()}
        model.requires_grad_(False)
        spec = ModelSpec('attention_both','attention','both',0,'attention')
        with patch.object(model,'forward',side_effect=AssertionError('Must reject before inference')):
            with self.assertRaisesRegex(ValueError,'requires_grad flags'):
                predict_selected(spec,model,None,self.windows,self.scaler)

    def test_frozen_history_baselines_fallback_and_no_fit(self):
        table = pd.DataFrame([[3.]*7],index=['absent'],columns=WELLNESS)
        means = MeanReference(table,np.arange(7,dtype=float),{'absent'})
        pack = replace(self.windows,history_raw=np.full_like(self.windows.history_raw,np.nan))
        with patch.object(MeanReference,'fit',side_effect=AssertionError('No fit')):
            result = baseline_predictions(pack,means,{})
        for value in result.values(): np.testing.assert_array_equal(value,np.broadcast_to(means.population_mean,pack.y_raw.shape))

    def test_independent_audit_uses_athlete_rmse_not_pooled_mse(self):
        from tools.verify_final_test_artifacts import independent_errors
        frame = pd.DataFrame({'athlete_id':['a','a','b']})
        for name in WELLNESS:
            frame[f'actual_{name}'] = 0.
            frame[f'prediction_{name}'] = [0.,2.,4.]
        result = independent_errors(frame,np.ones(7))
        np.testing.assert_allclose(result['equal_athlete_MAE_raw'],2.5)
        np.testing.assert_allclose(result['equal_athlete_RMSE_raw'],(np.sqrt(2)+4)/2)
        np.testing.assert_allclose(result['sample_MAE_raw'],2.)
        np.testing.assert_allclose(result['sample_RMSE_raw'],np.sqrt(20/3))


if __name__=='__main__': unittest.main()
