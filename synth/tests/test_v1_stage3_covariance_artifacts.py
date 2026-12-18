import os
import subprocess
import sys
import unittest
from pathlib import Path
from synth_v1.stage3_covariance.artifacts import validate_output
from synth_v1.stage3_covariance.config import REPO,REFERENCE,OUTPUT_ROOT,read_config
from synth_v1.stage2.data import load_development

class ArtifactTests(unittest.TestCase):
    def test_config_and_data_contract(self):
        cfg=read_config();self.assertEqual(cfg['jepa_fits'],6);self.assertEqual(cfg['mlp_fits'],18)
        data,_=load_development();self.assertEqual(len(data['train'][0].window_id),11775)
        self.assertEqual(len(data['validation'][0].window_id),2607)

    def test_output_roots(self):
        for path in (REFERENCE/'new.pt',REPO/'synth_v0/new.pt',OUTPUT_ROOT,OUTPUT_ROOT/'../stage2_capacity/new.pt'):
            with self.assertRaises(ValueError):validate_output(path)
        with self.assertRaises(ValueError):validate_output(OUTPUT_ROOT,new=True)

    def test_reject_synthetic_forbidden_reads_and_protected_mutations(self):
        script='''from pathlib import Path
from synth_v1.stage3_covariance.artifacts import install_access_guard
from synth_v1.stage3_covariance.config import OUTPUT_ROOT,REFERENCE
import os
guard=install_access_guard({}, {},OUTPUT_ROOT/'synthetic_guard_output')
for path,mode in [(OUTPUT_ROOT/'synthetic_consumed_final_test_fixture.npz','rb'),(REFERENCE/'synthetic_protected_fixture','w')]:
    try: open(path,mode)
    except PermissionError: pass
    else: raise AssertionError('Forbidden file open allowed')
try: os.remove(REFERENCE/'synthetic_protected_fixture')
except PermissionError: pass
else: raise AssertionError('Protected deletion allowed')
assert guard['denied']==3
'''
        result=subprocess.run([sys.executable,'-B','-c',script],cwd=REPO,text=True,capture_output=True)
        self.assertEqual(result.returncode,0,result.stderr)
