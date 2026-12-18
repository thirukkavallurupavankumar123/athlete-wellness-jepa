import unittest
import torch
from synth_v0.jepa_attention import training_loss as original_loss, variance_penalty as original_variance
from synth_v1.stage2.losses import training_loss, variance_penalty
from synth_v1.stage2.models import build_model


class LossTests(unittest.TestCase):
    def test_exact_16_loss_and_gradients(self):
        torch.set_num_threads(1);torch.manual_seed(0)
        model=build_model(16,'both').train()
        x=torch.zeros(6,7,26);x[:,:,20:24]=1
        future=torch.cat((torch.randn(6,7),torch.ones(6,7)),1)
        w=torch.tensor([.5,.5,.5,1.,1.5,2.])
        torch.manual_seed(12);a,parts=original_loss(model,x,future,w);a.backward()
        grads={n:p.grad.clone() for n,p in model.named_parameters() if p.grad is not None}
        model.zero_grad(set_to_none=True)
        torch.manual_seed(12);b,new=training_loss(model,x,future,w);b.backward()
        self.assertTrue(torch.equal(a,b));self.assertTrue(all(torch.equal(v,new[k]) for k,v in parts.items()))
        self.assertTrue(all(torch.equal(p.grad,grads[n]) for n,p in model.named_parameters() if p.grad is not None))
        self.assertTrue(all(p.grad is None for p in model.target_encoder.parameters()))

    def test_variance_dimension_threshold_singleton_and_original_parity(self):
        z=torch.randn(13,16)
        self.assertTrue(torch.equal(variance_penalty(z),original_variance(z)))
        for d in (16,64):
            value=variance_penalty(torch.ones(1,d))
            self.assertAlmostEqual(float(value),.5/d**.5-.01,places=6)
        with self.assertRaises(ValueError):variance_penalty(torch.empty(0,64))
