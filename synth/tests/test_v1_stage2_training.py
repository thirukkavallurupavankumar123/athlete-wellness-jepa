import tempfile
from pathlib import Path
import unittest
import numpy as np
import pandas as pd
import torch
from synth_v0.calendar_features import CalendarWindows
from synth_v0.jepa_training import train_jepa, JEPATrainingConfig
from synth_v1.stage2.training import train_generalized, train_reference
from synth_v1.stage2.config import OUTPUT_ROOT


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


class TrainingTests(unittest.TestCase):
    def test_generalized_loop_and_wrapper_exact_v0_fixture_parity(self):
        OUTPUT_ROOT.mkdir(parents=True,exist_ok=True)
        train,tm=fixture(24,'train');val,vm=fixture(15,'validation')
        cfg=JEPATrainingConfig(max_epochs=3,evaluation_every=1,patience=2,batch_size=8)
        with tempfile.TemporaryDirectory(prefix='fixture_',dir=OUTPUT_ROOT) as temporary:
            root=Path(temporary)
            results=[]
            for name,runner,extra in [('original',train_jepa,{}),('wrapper',train_reference,{}),('generalized',train_generalized,{'dimension':16})]:
                results.append(runner(train,val,tm,vm,np.ones(7),root/name/'best.pt',0,'both','synthetic-fixture',cfg,**extra))
            original=results[0]
            for other in results[1:]:
                self.assertEqual(original[3],other[3]);self.assertEqual(original[5],other[5])
                for split in ('train','validation'):
                    for latent in ('context','prediction','target'):
                        np.testing.assert_array_equal(original[1][split][latent],other[1][split][latent])
                for key,value in original[0].state_dict().items():
                    self.assertTrue(torch.equal(value,other[0].state_dict()[key]))
            self.assertEqual(original[5]['optimizer_steps_run'],len(original[3])*3)
