import copy
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
import pandas as pd
from synth_v1.stage1_artifacts import (REPO, OUTPUT_ROOT, key_hash, input_registry,
    validate_keys, validate_output_path, load_prediction_latents, check_identities, sha256)
from run_v1_probe_audit import write_config_snapshot


class ArtifactTests(unittest.TestCase):
    def test_protocol_snapshot_preserves_bytes_and_hash(self):
        with tempfile.TemporaryDirectory() as temp:
            source, dest = Path(temp)/'source.json', Path(temp)/'copy.json'
            for raw in (b'{\n  "value": 1\n}\n', b'{\r\n  "value": 1\r\n}\r\n'):
                source.write_bytes(raw)
                write_config_snapshot(source, dest)
                self.assertEqual(source.read_bytes(), dest.read_bytes())
                self.assertEqual(sha256(source), sha256(dest))

    def setUp(self):
        self.config = json.loads((REPO/'configs/v1/stage1_probe_audit.json').read_text())
        self.data = {'window_id': np.array(['a', 'b']), 'athlete_id': np.array(['x', 'y']),
                     'target_date': np.array(['2021-07-08', '2021-09-30'], dtype='datetime64[D]')}
        self.manifest = pd.DataFrame(self.data).assign(split='val')
        self.expected = {'rows': 2, 'athletes': 2, 'dates': ['2021-07-08', '2021-09-30'],
                         'ordered_window_id_sha256': key_hash(self.data['window_id'])}

    def test_consumed_split_paths_and_target_latents_rejected_before_open(self):
        input_registry(self.config)
        for field, value in [('split', 'test'), ('member', 'target'), ('path', 'F:/synth/analysis/final_test_h7/forbidden.npz')]:
            config = copy.deepcopy(self.config)
            config['identity']['records'][0]['representations'][0][field] = value
            with self.assertRaises(ValueError):
                input_registry(config)

    def test_wrong_manifest_order_dates_and_labels_rejected(self):
        validate_keys(self.data, self.manifest, 'validation', self.expected)
        for manifest in [self.manifest.iloc[::-1], self.manifest.assign(split='test'),
                         self.manifest.assign(target_date=pd.to_datetime(['2021-10-08', '2021-10-09']))]:
            with self.assertRaises(ValueError):
                validate_keys(self.data, manifest, 'validation', self.expected)
        with self.assertRaises(ValueError):
            validate_keys(self.data, self.manifest, 'test', self.expected)

    def test_output_cannot_escape_v1_or_overwrite(self):
        for path in [REPO/'synth_v0', OUTPUT_ROOT/'../../jepa_attention_h7', OUTPUT_ROOT]:
            with self.assertRaises(ValueError):
                validate_output_path(path)
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaises(ValueError):
                validate_output_path(temp)

    def test_hash_mutation_fails_closed(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/'synthetic.txt'
            path.write_text('before')
            registry = {str(path): sha256(path)}
            check_identities(registry)
            path.write_text('after')
            with self.assertRaises(ValueError):
                check_identities(registry)

    def test_context_and_target_members_are_not_loaded(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/'synthetic_validation.npz'
            # Loading these object members with allow_pickle=False would raise.
            np.savez(path, **self.data, prediction=np.zeros((2, 16), np.float32), truth=np.zeros((2, 7)),
                     context=np.array([object()], object), target=np.array([object()], object))
            loaded = load_prediction_latents({'path': str(path), 'split': 'validation', 'member': 'prediction'},
                                             self.manifest, self.expected)
            self.assertEqual(set(loaded), {'prediction', 'truth', 'window_id', 'athlete_id', 'target_date'})


if __name__ == '__main__':
    unittest.main()
