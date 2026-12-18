"""Numerical identity/metric safeguards, entirely synthetic and validation-only."""
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from synth_v0.soccermon import WELLNESS
from synth_v0.numerical_reproducibility import (
    PREDICTION_ATOL_STANDARDIZED, PRIMARY_METRIC_ATOL, verify_validation_forecasts,
    validation_diagnostic, reject_test_during_diagnostic,
)
from synth_v0.locked_test import (verify_hashes,digest,run_final,gather_locked_windows,
    score_locked,ModelSpec,predict_selected)
from synth_v0.supervised_attention import SupervisedFusion


class NumericalReproducibilityTests(unittest.TestCase):
    def setUp(self):
        self.windows = SimpleNamespace(window_id=np.array(['a|2021-07-08|H7','a|2021-07-09|H7']),
            athlete_id=np.array(['a','a']),target_date=np.array(['2021-07-08','2021-07-09'],dtype='datetime64[D]'),
            y_raw=np.ones((2,7)))
        self.scaler = SimpleNamespace(wellness_mean=np.zeros(7),wellness_scale=np.ones(7))
        self.prediction = np.full((2,7),2.)
        self.saved = pd.DataFrame({'window_id':self.windows.window_id,'athlete_id':self.windows.athlete_id,
                                   'target_date':self.windows.target_date.astype(str)})
        for i,name in enumerate(WELLNESS):
            self.saved[f'truth_{name}'] = self.windows.y_raw[:,i]
            self.saved[f'prediction_{name}'] = self.prediction[:,i]

    def compare(self,pred=None,saved=None,score=1.):
        return verify_validation_forecasts(self.windows,self.scaler,self.saved if saved is None else saved,
                                           self.prediction if pred is None else pred,score)

    def test_wrong_checkpoint_hash_fails(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'best_checkpoint.pt'; path.write_bytes(b'selected checkpoint')
            verify_hashes(directory,{path.name:digest(path)})
            with self.assertRaises(ValueError): verify_hashes(directory,{path.name:'0'*64})

    def test_wrong_scaler_hash_fails(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'normalization.json'; path.write_text('{"mean":0}')
            sha = digest(path); path.write_text('{"mean":1}')
            with self.assertRaises(ValueError): verify_hashes(directory,{path.name:sha})

    def test_wrong_validation_keys_ids_and_dates_fail(self):
        for column,new in [('window_id','wrong'),('athlete_id','other'),('target_date','2021-07-10')]:
            frame = self.saved.copy(); frame.loc[0,column] = new
            with self.assertRaises(ValueError): self.compare(saved=frame)
        with self.assertRaises(ValueError): self.compare(saved=self.saved.iloc[::-1])

    def test_exact_predictions_and_metric_pass(self):
        result = self.compare()
        self.assertEqual(result['metric_absolute_difference'],0.)
        self.assertEqual(result['standardized_prediction_difference']['max_absolute_difference'],0.)

    def test_bounded_float32_scale_drift_passes_with_metric_agreement(self):
        tiny = self.prediction.copy(); tiny[:,0]+=[3.13e-7,-3.13e-7]
        result = self.compare(pred=tiny)
        self.assertLess(result['metric_absolute_difference'],PRIMARY_METRIC_ATOL)
        self.assertLess(result['standardized_prediction_difference']['max_absolute_difference'],PREDICTION_ATOL_STANDARDIZED)
        self.assertEqual(result['standardized_prediction_difference']['count_gt_1e_7'],2)

    def test_prediction_drift_above_tolerance_fails_even_if_metric_matches(self):
        bad = self.prediction.copy(); bad[:,0]+=[2e-6,-2e-6]
        with self.assertRaisesRegex(ValueError,'prediction drift'): self.compare(pred=bad)

    def test_metric_drift_fails_even_if_every_prediction_is_within_tolerance(self):
        tiny = self.prediction+5e-9
        with self.assertRaisesRegex(ValueError,'metric drift'): self.compare(pred=tiny)

    def test_changed_saved_score_or_truth_fails(self):
        with self.assertRaisesRegex(ValueError,'metric drift'): self.compare(score=1.00001)
        frame = self.saved.copy(); frame.loc[0,'truth_readiness']+=1.
        with self.assertRaisesRegex(ValueError,'truth'): self.compare(saved=frame)

    def test_nan_and_wrong_shape_fail(self):
        invalid = self.prediction.copy(); invalid[0,0]=np.nan
        with self.assertRaises(ValueError): self.compare(pred=invalid)
        with self.assertRaises(ValueError): self.compare(pred=np.ones((2,16)))

    def test_test_dates_are_rejected_by_validation_guard(self):
        self.windows.target_date=np.array(['2021-10-08','2021-10-09'],dtype='datetime64[D]')
        with self.assertRaisesRegex(ValueError,'final test prohibited'): self.compare()

    def test_test_scoring_gathering_and_execution_blocked_in_diagnostic_context(self):
        with validation_diagnostic(),patch('synth_v0.locked_test.preflight',side_effect=AssertionError('Must not enter test preflight')):
            for call in [lambda: run_final('unused','unused','unused'),
                         lambda: gather_locked_windows(None,None,None,None),
                         lambda: score_locked(None,None,None,None,None)]:
                with self.assertRaisesRegex(ValueError,'blocked during validation diagnostics'): call()
        reject_test_during_diagnostic()

    def test_eval_no_grad_preserves_original_parameter_flags_and_weights(self):
        torch.set_num_threads(1); torch.manual_seed(0)
        model = SupervisedFusion('attention').eval()
        flags = [p.requires_grad for p in model.parameters()]
        before = {name:value.clone() for name,value in model.state_dict().items()}
        pack = SimpleNamespace(window_id=np.array(['a','b']),training=np.zeros((2,7,6)),
            wellness=np.ones((2,7,14)),metadata=np.zeros((2,7,6)),training_present=np.zeros((2,7),bool),
            wellness_present=np.ones((2,7),bool))
        pack.metadata[:,:,1]=1; pack.metadata[:,:,3]=1
        spec = ModelSpec('attention_both','attention','both',0,'attention')
        pred = predict_selected(spec,model,None,pack,self.scaler)
        self.assertEqual(pred.shape,(2,7))
        self.assertEqual([p.requires_grad for p in model.parameters()],flags)
        self.assertTrue(all(p.grad is None for p in model.parameters()))
        for name,value in model.state_dict().items(): self.assertTrue(torch.equal(value,before[name]))
        model.train()
        with self.assertRaises(ValueError): predict_selected(spec,model,None,pack,self.scaler)
        model.eval(); model.head[3].train()
        with self.assertRaises(ValueError): predict_selected(spec,model,None,pack,self.scaler)


if __name__=='__main__': unittest.main()
