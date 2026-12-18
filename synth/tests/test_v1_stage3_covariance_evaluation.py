import copy
import unittest
import numpy as np
import pandas as pd
from synth_v1.stage3_covariance.evaluation import gates
from synth_v1.stage3_covariance.diagnostics import representation_statistics,gradient_statistics
from synth_v1.stage2.models import build_model
import torch

def gate_fixture():
    scores=[];comparisons=[];representations=[]
    for seed in (0,1,2):
        for condition,value in [('reference',.6),('covariance',.59)]:
            scores.append(dict(condition=condition,variant='both',encoder_seed=seed,probe='ridge',probe_seed=-1,primary_mae=value))
            for p in (0,1,2):scores.append(dict(condition=condition,variant='both',encoder_seed=seed,probe='mlp',probe_seed=p,primary_mae=value-.01))
            representations.append(dict(condition=condition,variant='both',split='validation',latent='prediction',encoder_seed=seed,
                centered_effective_rank=4 if condition=='reference' else 5,covariance_mse_sample_scaled=1 if condition=='reference' else .7,
                normalized_covariance_trace_population=.8))
    for probe in ('ridge','mlp'):
        for variable in ['ALL','v1','v2']:
            comparisons.append(dict(model=f'covariance/both/{probe}',reference=f'reference/both/{probe}',cohort='inclusive',metric='MAE',variable=variable,
                delta=-.01,relative_improvement=.01/.6,delta_ci_low=-.02,delta_ci_high=-.001))
    return pd.DataFrame(comparisons),pd.DataFrame(scores),representations

class EvaluationTests(unittest.TestCase):
    def test_gates_separate_representation_preservation_promotion(self):
        c,s,r=gate_fixture();review={'no_unresolved_instability':True,'identity_replay_passed':True,'budget_and_parameters_unchanged':True}
        g=gates(c,s,r,review);self.assertTrue(g['reference_promotion_gate_passed'])
        c.loc[:,'delta_ci_high']=.003
        g=gates(c,s,r,review);self.assertTrue(g['representation_gate_passed']);self.assertFalse(g['forecast_preservation_gate_passed'])
        self.assertFalse(g['reference_promotion_gate_passed'])
        c.loc[:,'delta_ci_high']=.001;c.loc[:,'delta']=0.
        g=gates(c,s,r,review);self.assertTrue(g['forecast_preservation_gate_passed']);self.assertFalse(g['reference_promotion_gate_passed'])

    def test_rank_only_and_best_seed_cannot_pass(self):
        c,s,r=gate_fixture();review={'no_unresolved_instability':True,'identity_replay_passed':True,'budget_and_parameters_unchanged':True}
        for row in r:
            if row['condition']=='covariance':row['covariance_mse_sample_scaled']=1.1
        self.assertFalse(gates(c,s,r,review)['representation_gate_passed'])
        s.loc[(s.condition=='covariance')&(s.encoder_seed==2),'primary_mae']=.7
        self.assertFalse(gates(c,s,r,review)['forecast_preservation_gate_passed'])
        self.assertFalse(gates(c,s,r)['reference_promotion_gate_passed'])

    def test_statistics_and_offline_gradients_leave_state_unchanged(self):
        z=np.random.default_rng(1).normal(size=(128,64));stats=representation_statistics(z)
        q=z/np.linalg.norm(z,axis=1,keepdims=True);c=np.cov(8*q,rowvar=False,ddof=1)
        self.assertAlmostEqual(stats['covariance_mse_sample_scaled'],np.square(c[~np.eye(64,dtype=bool)]).mean(),places=12)
        torch.manual_seed(0);m=build_model(64,'both');m.eval();before=copy.deepcopy(m.state_dict())
        x=torch.randn(8,7,26);x[:,:,20:24]=1.;x[:,:,24:]=0.;y=torch.cat([torch.randn(8,7),torch.ones(8,7)],1)
        rng=torch.get_rng_state();g=gradient_statistics(m,x,y,torch.ones(8))
        self.assertGreater(g['base_gradient_norm'],0);self.assertGreater(g['weighted_covariance_gradient_norm'],0)
        self.assertTrue(torch.equal(rng,torch.get_rng_state()))
        for k,v in before.items():self.assertTrue(torch.equal(v,m.state_dict()[k]))
