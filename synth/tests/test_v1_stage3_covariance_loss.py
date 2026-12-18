import copy
import unittest
import numpy as np
import torch
from synth_v1.stage2.models import build_model, parameter_counts
from synth_v1.stage2.losses import training_loss as original_loss
from synth_v1.stage3_covariance.losses import covariance_penalty, training_loss

class LossTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1);torch.manual_seed(17)

    def test_exact_equation_against_numpy(self):
        p=torch.randn(11,64,requires_grad=True)
        z=p.detach().numpy().astype(float)
        z=8*z/np.maximum(np.linalg.norm(z,axis=1,keepdims=True),1e-12)
        expected=(np.cov(z,rowvar=False,ddof=1)[~np.eye(64,dtype=bool)]**2).mean()
        actual=covariance_penalty(p)
        self.assertAlmostEqual(float(actual.detach()),expected,places=6)
        actual.backward();self.assertTrue(torch.isfinite(p.grad).all());self.assertGreater(float(p.grad.norm()),0)
        torch.testing.assert_close(actual.detach(),covariance_penalty(p.detach()*3),rtol=2e-6,atol=1e-7)

    def test_diagonal_excluded_and_scaling_and_denominator(self):
        p=torch.cat([torch.eye(64),-torch.eye(64)])
        self.assertEqual(covariance_penalty(p).item(),0.)
        p=torch.stack([torch.ones(64),-torch.ones(64)])
        self.assertAlmostEqual(covariance_penalty(p).item(),4.,places=5)

    def test_small_batch_and_invalid_inputs(self):
        for n in (0,1):
            p=torch.ones(n,64,requires_grad=True);loss=covariance_penalty(p)
            self.assertEqual(loss.item(),0.);loss.backward();self.assertTrue(torch.equal(p.grad,torch.zeros_like(p)))
        for p in (torch.ones(2,16),torch.ones(2,64,dtype=torch.float64),torch.full((2,64),float('nan'))):
            with self.assertRaises(ValueError):covariance_penalty(p)

    def test_disabled_exact_loss_gradients_and_rng_both_variants(self):
        for variant in ('both','wellness_only'):
            original=build_model(64,variant);new=copy.deepcopy(original)
            x=torch.randn(8,7,26);x[:,:,20:24]=1.;x[:,:,24:]=0.
            future=torch.cat([torch.randn(8,7),torch.ones(8,7)],1);weights=torch.arange(1.,9.)/4.5
            rng=torch.get_rng_state();a,ca=original_loss(original,x,future,weights);a.backward();after=torch.get_rng_state()
            torch.set_rng_state(rng);b,cb=training_loss(new,x,future,weights,0.);b.backward()
            self.assertTrue(torch.equal(a,b));self.assertTrue(torch.equal(after,torch.get_rng_state()))
            for k in ca:self.assertTrue(torch.equal(ca[k],cb[k]),k)
            self.assertEqual(cb['covariance'].item(),0.);self.assertEqual(cb['weighted_covariance'].item(),0.)
            for (n,p),(m,q) in zip(original.named_parameters(),new.named_parameters()):
                self.assertEqual(n,m)
                if p.grad is None:self.assertIsNone(q.grad)
                else:self.assertTrue(torch.equal(p.grad,q.grad),n)

    def test_enabled_single_forward_target_and_ema(self):
        m=build_model(64,'both');calls=[];hook=m.register_forward_hook(lambda *args:calls.append(1))
        x=torch.randn(8,7,26);x[:,:,20:24]=1.;x[:,:,24:]=0.
        y=torch.cat([torch.randn(8,7),torch.ones(8,7)],1)
        old={k:v.clone() for k,v in m.target_encoder.state_dict().items()}
        loss,parts=training_loss(m,x,y,torch.ones(8))
        self.assertEqual(len(calls),1);hook.remove()
        self.assertTrue(torch.equal(loss,parts['alignment']+parts['prediction_variance']+parts['online_future_variance']+.01*parts['covariance']))
        loss.backward();self.assertTrue(all(p.grad is None and not p.requires_grad for p in m.target_encoder.parameters()))
        opt=torch.optim.AdamW(m.online_parameters(),lr=.001,weight_decay=.0001);opt.step()
        self.assertTrue(all(torch.equal(v,old[k]) for k,v in m.target_encoder.state_dict().items()))
        online={k:v.clone() for k,v in m.online_wellness_encoder.state_dict().items()};m.update_ema()
        for k,v in m.target_encoder.state_dict().items():self.assertTrue(torch.equal(v,old[k].mul(.99).add_(online[k],alpha=.01)))
        m.train();self.assertFalse(m.target_encoder.training)
        self.assertEqual(parameter_counts(64)['online_trainable'],72896)
        self.assertEqual(sum(p.numel() for p in m.parameters()),75552)
