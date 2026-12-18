import os
import tempfile
from pathlib import Path
from unittest.mock import patch
import unittest
import numpy as np
import pandas as pd
import torch
from synth_v0.calendar_features import CalendarWindows
from synth_v1.stage2.training import train_generalized as stage2_train, JEPATrainingConfig
from synth_v1.stage3_covariance.training import train_generalized
from synth_v1.stage3_covariance.artifacts import guard_checkpoint_path
from synth_v1.stage3_covariance.config import OUTPUT_ROOT

def fixture(n,split):
    rng=np.random.default_rng(8 if split=='train' else 9)
    t=np.concatenate([rng.normal(size=(n,7,3)),np.ones((n,7,3))],2)
    w=np.concatenate([rng.normal(size=(n,7,7)),np.ones((n,7,7))],2)
    meta=np.concatenate([np.ones((n,7,4)),np.zeros((n,7,2))],2)
    y=rng.normal(size=(n,7));ids=np.array([f'athlete_{i%3}' for i in range(n)])
    dates=np.datetime64('2021-06-01' if split=='train' else '2021-07-08')+np.arange(n)
    keys=np.array([f'{split}_{i}' for i in range(n)])
    windows=CalendarWindows(t,w,meta,np.ones((n,7),bool),np.ones((n,7),bool),y,y.copy(),
        np.concatenate([y,np.ones_like(y)],1),w[:,:,:7].copy(),ids,np.repeat('team',n),dates,keys,np.ones(n,bool))
    manifest=pd.DataFrame({'window_id':keys,'athlete_id':ids,'target_date':dates,'split':'train' if split=='train' else 'val'})
    return windows,manifest

def exact_tree(a,b):
    if isinstance(a,torch.Tensor):return torch.equal(a,b)
    if isinstance(a,dict):return a.keys()==b.keys() and all(exact_tree(a[k],b[k]) for k in a)
    if isinstance(a,(tuple,list)):return len(a)==len(b) and all(exact_tree(x,y) for x,y in zip(a,b))
    return a==b

class ParityTests(unittest.TestCase):
    def test_disabled_loop_and_audit_snapshots_do_not_change_optimization(self):
        fixtures=Path(os.environ.get('SYNTH_STAGE3_FIXTURES',str(OUTPUT_ROOT/'fixtures')))
        fixtures.mkdir(parents=True,exist_ok=True)
        root=Path(tempfile.mkdtemp(prefix='parity_',dir=fixtures))
        train,tm=fixture(24,'train');val,vm=fixture(15,'validation')
        cfg=JEPATrainingConfig(max_epochs=3,evaluation_every=1,patience=2,batch_size=8)
        for variant in ('both','wellness_only'):
            original_path=root/variant/'original/best.pt'
            # Synthetic control only, redirected into Stage-3 fixtures. No historical write.
            with patch('synth_v1.stage2.artifacts.guard_checkpoint_path',guard_checkpoint_path):
                original=stage2_train(train,val,tm,vm,np.ones(7),original_path,0,variant,'synthetic',cfg)
            for audit in (False,True):
                path=root/variant/f'new_{audit}/best.pt'
                new=train_generalized(train,val,tm,vm,np.ones(7),path,0,variant,'synthetic',cfg,covariance_coefficient=0.,audit_snapshots=audit)
                self.assertEqual(original[5],new[5])
                for old_row,new_row in zip(original[3],new[3]):
                    self.assertEqual(old_row,{k:new_row[k] for k in old_row})
                for split in ('train','validation'):
                    for latent in ('context','prediction','target'):np.testing.assert_array_equal(original[1][split][latent],new[1][split][latent])
                a=torch.load(original_path,weights_only=True);b=torch.load(path,weights_only=True)
                for key in ('model_state','optimizer_state','torch_rng_state','batch_rng_state','optimizer_steps'):
                    self.assertTrue(exact_tree(a[key],b[key]),key)
            # Enabled treatment also has identical optimization with/without snapshots.
            paths=[root/variant/f'enabled_{flag}/best.pt' for flag in (False,True)]
            for flag,path in zip((False,True),paths):
                train_generalized(train,val,tm,vm,np.ones(7),path,0,variant,'synthetic',cfg,audit_snapshots=flag)
            a,b=[torch.load(p,weights_only=True) for p in paths]
            for key in ('model_state','optimizer_state','torch_rng_state','batch_rng_state'):
                self.assertTrue(exact_tree(a[key],b[key]),key)
