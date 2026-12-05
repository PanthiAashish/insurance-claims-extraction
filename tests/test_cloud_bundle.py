"""Ensure the cloud runner actually receives the selected data corpus."""

import hashlib
import json
import tempfile
import unittest
import zipfile
from pathlib import Path

from build_cloud_bundle import ROOT, build_bundle


class CloudBundleTests(unittest.TestCase):
    def test_selected_v2_corpus_replaces_default_data_and_preserves_hashes(self):
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / 'v2.zip'
            build_bundle(ROOT / 'training_data_v2', destination, 'insurance_claims_v2')
            with zipfile.ZipFile(destination) as bundle:
                prefix = 'insurance_claims_v2/'
                manifest = json.loads(bundle.read(prefix + 'cloud_bundle_manifest.json'))
                for name, checksum in manifest['files'].items():
                    self.assertEqual(hashlib.sha256(bundle.read(prefix + name)).hexdigest(), checksum)
                for name in ('train.json', 'validation.json', 'manifest.json'):
                    self.assertEqual(bundle.read(prefix + 'training_data/' + name), (ROOT / 'training_data_v2' / name).read_bytes())
                self.assertNotEqual(bundle.read(prefix + 'training_data/train.json'), (ROOT / 'training_data/train.json').read_bytes())
                self.assertEqual(manifest['training_data_source'], 'training_data_v2')
                self.assertIn(prefix + 'run_cloud_training.py', bundle.namelist())
                self.assertIn(prefix + 'generate_training_data_v2.py', bundle.namelist())


if __name__ == '__main__':
    unittest.main()
