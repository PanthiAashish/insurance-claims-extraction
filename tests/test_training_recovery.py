"""Validate checkpoint selection and rejection of incompatible training resumes."""

import copy
import json
import tempfile
import unittest
from pathlib import Path

from training_recovery import check_resume, latest_checkpoint


class RecoveryTests(unittest.TestCase):
    def test_selects_latest_complete_checkpoint_and_ignores_partial_writes(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for step in (25, 50, 100):
                directory = root / 'checkpoints' / f'checkpoint-{step}'
                directory.mkdir(parents=True)
                (directory / 'trainer_state.json').write_text(json.dumps({'global_step': step}))
                for name in ('adapter_config.json', 'adapter_model.safetensors', 'optimizer.pt', 'scheduler.pt', 'rng_state.pth'):
                    (directory / name).write_bytes(b'fixture')
            (root / 'checkpoints/checkpoint-100/optimizer.pt').write_bytes(b'')
            self.assertEqual(latest_checkpoint(root).name, 'checkpoint-50')
            (root / 'checkpoints/checkpoint-50/trainer_state.json').write_text('{')
            self.assertEqual(latest_checkpoint(root).name, 'checkpoint-25')
            self.assertIsNone(latest_checkpoint(root / 'absent'))

    def test_resume_rejects_data_settings_and_software_changes(self):
        metadata = {'model': 'fixture', 'train_sha256': 'data-a', 'compute_dtype': 'float16',
                    'gpu': 'T4', 'training_arguments': {'learning_rate': 0.0001, 'seed': 42},
                    'environment': {'torch': 'fixture-v1'}}
        check_resume(metadata, copy.deepcopy(metadata))
        for key, value in (('train_sha256', 'data-b'), ('gpu', 'A100')):
            changed = copy.deepcopy(metadata)
            changed[key] = value
            with self.assertRaisesRegex(ValueError, key):
                check_resume(metadata, changed)
        changed = copy.deepcopy(metadata)
        changed['training_arguments']['learning_rate'] = 0.01
        with self.assertRaisesRegex(ValueError, 'learning_rate'):
            check_resume(metadata, changed)
        changed = copy.deepcopy(metadata)
        changed['environment']['torch'] = 'fixture-v2'
        with self.assertRaisesRegex(ValueError, 'torch'):
            check_resume(metadata, changed)


if __name__ == '__main__':
    unittest.main()
