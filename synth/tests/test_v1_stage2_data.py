import copy
import unittest
import numpy as np
from synth_v1.stage2.data import load_development, validate_pack
from synth_v0.supervised_attention import prepare_inputs


class DataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data,cls.scaler=load_development()

    def test_real_development_contract_and_strict_neutralization(self):
        for split,(w,m) in self.data.items():
            x=prepare_inputs(w,'wellness_only')
            self.assertTrue((x[:,:,:6]==0).all());self.assertTrue((x[:,:,[20,22,24]]==0).all())
            np.testing.assert_array_equal(x[:,:,6:20],w.wellness.astype(np.float32))
        self.assertEqual(len(self.data['train'][0].window_id),11775)

    def test_incomplete_future_and_wrong_keys_rejected(self):
        w,m=self.data['validation'];bad=copy.deepcopy(w);bad.target_wellness[0,7]=0
        with self.assertRaises(ValueError):validate_pack(bad,m,self.scaler,'validation')
        with self.assertRaises(ValueError):validate_pack(w,m.iloc[::-1],self.scaler,'validation')
        with self.assertRaises(ValueError):validate_pack(w,m,self.scaler,'test')
