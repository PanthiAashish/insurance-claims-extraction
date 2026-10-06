"""Create a source-and-data ZIP for a standalone CUDA VM."""

import hashlib
import json
import zipfile
from pathlib import Path

from build_finetuning_notebook import FILES
from build_colab_notebook import project_file

ROOT = Path(__file__).resolve().parent.parent
DESTINATION = ROOT / 'generated/insurance_claims_cloud.zip'
EXTRA_FILES = ['run_cloud_training.py', 'cloud_training/README.md',
               'tests/test_completion_loss.py', 'tests/test_training_recovery.py']


def main():
    DESTINATION.parent.mkdir(parents=True, exist_ok=True)
    checksums = {}
    with zipfile.ZipFile(DESTINATION, 'w', zipfile.ZIP_DEFLATED) as bundle:
        for name in FILES + EXTRA_FILES:
            payload = project_file(name).read_bytes()
            checksums[name] = hashlib.sha256(payload).hexdigest()
            bundle.writestr(f'insurance_claims/{name}', payload)
        bundle.writestr('insurance_claims/cloud_bundle_manifest.json', json.dumps({'files': checksums}, indent=2) + '\n')
    print(f'Built {DESTINATION.name} ({DESTINATION.stat().st_size / 1024**2:.2f} MiB).')


if __name__ == '__main__':
    main()
