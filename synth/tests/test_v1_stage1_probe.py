import unittest
import numpy as np
import torch
from synth_v1.stage1_probe import (Stage1ProbeConfig, FrozenLatentMLP, athlete_weights,
                                   weighted_mse, train_probe, predict_probe)


class ProbeTests(unittest.TestCase):
    def test_global_athlete_weights_and_minibatch_loss(self):
        weights = athlete_weights(['a', 'a', 'a', 'b'])
        np.testing.assert_allclose(weights, [2/3, 2/3, 2/3, 2])
        p = torch.ones((2, 7))
        self.assertAlmostEqual(float(weighted_mse(p, torch.zeros_like(p), torch.tensor(weights[:2]))), 2/3)

    def test_model_starts_trainable_and_has_only_775_parameters(self):
        model = FrozenLatentMLP()
        self.assertTrue(all(p.requires_grad for p in model.parameters()))
        self.assertEqual(sum(p.numel() for p in model.parameters()), 775)
        self.assertEqual(tuple(model(torch.zeros(3, 16)).shape), (3, 7))

    def test_training_selection_freezing_replay_and_determinism(self):
        rng = np.random.default_rng(45)
        x, vx = rng.normal(size=(32, 16)), rng.normal(size=(12, 16))
        y, vy = x[:, :7]*.5, vx[:, :7]*.5
        ids, vids = np.array(['a']*24+['b']*8), np.array(['c']*8+['d']*4)
        originals = [z.copy() for z in (x, y, vx, vy)]
        config = Stage1ProbeConfig(max_epochs=6, patience=3, batch_size=8)
        args = (x, y, ids, vx, vy, vids, np.zeros(7), np.ones(7), config, 0)
        model, selected, history = train_probe(*args)
        other, second, history2 = train_probe(*args)
        self.assertEqual(history, history2)
        best = min(history, key=lambda row: row['validation_equal_athlete_standardized_mae'])
        self.assertEqual(selected['epoch'], best['epoch'])
        self.assertTrue(all(not p.requires_grad for p in model.parameters()))
        torch.manual_seed(0)
        initial = FrozenLatentMLP()
        self.assertTrue(any(not torch.equal(v, initial.state_dict()[k]) for k, v in selected['model_state'].items()))
        np.testing.assert_array_equal(predict_probe(model, vx, np.zeros(7), np.ones(7)), predict_probe(other, vx, np.zeros(7), np.ones(7)))
        for before, after in zip(originals, (x, y, vx, vy)):
            np.testing.assert_array_equal(before, after)

    def test_other_architecture_rejected(self):
        with self.assertRaises(ValueError):
            train_probe(None, None, None, None, None, None, None, None, Stage1ProbeConfig(input_dim=64), 0)


if __name__ == '__main__':
    unittest.main()
