import unittest
import subprocess
import sys
from synth_v1.stage2.artifacts import validate_output, guard_checkpoint_path
from synth_v1.stage2.config import REPO,OUTPUT_ROOT,STAGE1_ROOT,read_config


class ArtifactTests(unittest.TestCase):
    def test_audit_guard_rejects_unlisted_reads_and_protected_writes(self):
        script='''from synth_v1.stage2.artifacts import install_access_guard
from synth_v1.stage2.config import REPO,OUTPUT_ROOT
guard=install_access_guard({}, {}, OUTPUT_ROOT/'synthetic_allowed_output')
import sys
from pathlib import Path
with open(Path(sys.prefix)/'pyvenv.cfg','r') as handle:
    assert handle.read()
for path,mode in [(REPO/'synth_v0/jepa_attention.py','r'),(REPO/'synth_v0/jepa_attention.py','w'),(REPO.parent/'analysis/final_test_h7/nonexistent_stage2_guard_fixture.npz','rb')]:
    try:
        open(path,mode)
    except PermissionError:
        pass
    else:
        raise AssertionError('Forbidden open was allowed')
assert guard['denied_opens']==3
assert guard['runtime_read_opens']>0
'''
        result=subprocess.run([sys.executable,'-B','-c',script],cwd=REPO,text=True,capture_output=True)
        self.assertEqual(result.returncode,0,result.stderr)

    def test_protected_output_paths_rejected(self):
        for p in [REPO/'synth_v0/x.pt',STAGE1_ROOT/'x.pt',OUTPUT_ROOT/'../../jepa_attention_h7/x.pt',OUTPUT_ROOT]:
            with self.assertRaises(ValueError):validate_output(p)
        with self.assertRaises(ValueError):guard_checkpoint_path(REPO/'synth_v0/jepa_attention.py')

    def test_approved_matrix(self):
        matrix=read_config()
        self.assertEqual(matrix['dimensions'],[16,64]);self.assertEqual(matrix['probe_seeds'],[0,1,2])
