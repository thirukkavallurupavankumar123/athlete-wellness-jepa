import unittest
import torch
from synth_v0.jepa_attention import AttentionJEPA
from synth_v1.stage2.models import build_model, parameter_counts


class ModelTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(3)
        self.x = torch.randn(4,7,26)
        self.x[:,:,3:6] = 1
        self.x[:,:,13:20] = 1
        self.x[:,:,20:24] = 1
        self.x[:,:,24:] = 0

    def test_exact_16_factory_and_parameter_counts(self):
        torch.manual_seed(0); a = AttentionJEPA()
        torch.manual_seed(0); b = build_model(16,'both')
        self.assertTrue(all(torch.equal(v,b.state_dict()[k]) for k,v in a.state_dict().items()))
        for d,online,ema in [(16,5632,544),(64,72896,2656)]:
            c = parameter_counts(d)
            self.assertEqual((c['online_trainable'],c['frozen_target']),(online,ema))

    def test_shapes_and_final_hidden_without_pooling(self):
        for d in (16,64):
            m = build_model(d,'both').eval()
            with torch.no_grad():
                daily = m.backbone.daily_states(self.x)
                seq, hidden = m.backbone.gru(daily)
                out = m(self.x)
            self.assertEqual(tuple(seq.shape),(4,7,d))
            self.assertTrue(torch.equal(hidden[-1],out['context']))
            self.assertEqual(tuple(out['prediction'].shape),(4,d))

    def test_strict_removes_training_and_metadata_and_empty_days_finite(self):
        for d in (16,64):
            m = build_model(d,'wellness_only').eval()
            changed = self.x.clone();changed[:,:,:6] += 100;changed[:,:,[20,22,24]] += 100
            with torch.no_grad():
                a,b=m(self.x)['prediction'],m(changed)['prediction']
                empty=m(torch.zeros_like(self.x))['prediction']
            self.assertTrue(torch.equal(a,b));self.assertTrue(torch.isfinite(empty).all())

    def test_target_freeze_train_mode_and_ema_equation(self):
        for d in (16,64):
            m=build_model(d,'both');m.train()
            self.assertFalse(m.target_encoder.training)
            self.assertTrue(all(not p.requires_grad for p in m.target_encoder.parameters()))
            old={k:v.clone() for k,v in m.target_encoder.state_dict().items()}
            with torch.no_grad():
                for p in m.online_wellness_encoder.parameters():p.add_(.1)
            expected={k:v.mul(.99).add(m.online_wellness_encoder.state_dict()[k],alpha=.01) for k,v in old.items()}
            m.update_ema()
            self.assertTrue(all(torch.equal(v,expected[k]) for k,v in m.target_encoder.state_dict().items()))
            self.assertFalse({id(p) for p in m.online_parameters()} & {id(p) for p in m.target_encoder.parameters()})

    def test_future_never_accepted_by_forecast(self):
        with self.assertRaises(TypeError):build_model(64,'both')(self.x,torch.ones(4,14))
        with self.assertRaises(ValueError):build_model(32,'both')
