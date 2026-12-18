import unittest
import numpy as np
import torch
from synth_v0.jepa_probes import fit_probe as original_ridge
from synth_v1.stage1_probe import Stage1ProbeConfig, train_probe as original_mlp
from synth_v1.stage2.probes import fit_probe, Stage2ProbeConfig, train_probe, CapacityMLP
from test_v1_stage2_training import fixture


class ProbeTests(unittest.TestCase):
    def test_ridge_exact_parity_and_64_shape(self):
        train,tm=fixture(24,'train');val,vm=fixture(15,'validation');rng=np.random.default_rng(7)
        x,vx=rng.normal(size=(24,16)),rng.normal(size=(15,16))
        a=original_ridge(x,train,tm,vx,val,vm,np.ones(7));b=fit_probe(x,train,tm,vx,val,vm,np.ones(7))
        for key in vars(a):np.testing.assert_array_equal(getattr(a,key),getattr(b,key))
        np.testing.assert_array_equal(a.predict(vx),b.predict(vx))
        p=fit_probe(np.tile(x,(1,4)),train,tm,np.tile(vx,(1,4)),val,vm,np.ones(7))
        self.assertEqual(p.predict(np.tile(vx,(1,4))).shape,(15,7))

    def test_mlp_stage1_exact_parity(self):
        rng=np.random.default_rng(3);x,vx=rng.normal(size=(24,16)),rng.normal(size=(15,16))
        args=(x,x[:,:7],np.array(['a']*16+['b']*8),vx,vx[:,:7],np.array(['a']*8+['b']*7),np.zeros(7),np.ones(7))
        for seed in (0,1,2):
            a,ca,ha=original_mlp(*args,Stage1ProbeConfig(max_epochs=4,batch_size=8),seed)
            b,cb,hb=train_probe(*args,Stage2ProbeConfig(max_epochs=4,batch_size=8),seed)
            self.assertEqual(ha,hb);self.assertEqual(ca['epoch'],cb['epoch'])
            self.assertTrue(all(torch.equal(v,b.state_dict()[k]) for k,v in a.state_dict().items()))
            self.assertTrue(all(not p.requires_grad for p in b.parameters()))
        self.assertEqual(sum(p.numel() for p in CapacityMLP(64).parameters()),2311)
