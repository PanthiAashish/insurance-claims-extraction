"""Create a source-and-data ZIP for a standalone CUDA VM."""

import argparse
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


def build_bundle(data_dir=ROOT / 'training_data', destination=DESTINATION, folder='insurance_claims'):
    """Map the selected corpus to the trainer's standard training_data paths."""
    data_dir, destination = Path(data_dir), Path(destination)
    if not folder or Path(folder).name != folder or folder in ('.', '..'):
        raise ValueError('Bundle folder must be a single directory name.')
    files = {name: project_file(name) for name in FILES + EXTRA_FILES}
    for name in ('train.json', 'validation.json', 'manifest.json'):
        files[f'training_data/{name}'] = data_dir / name
    for name in ('provenance.json', 'checks.json'):
        if (data_dir / name).exists():
            files[f'training_data/{name}'] = data_dir / name
    data_manifest = json.loads((data_dir / 'manifest.json').read_text())
    if data_manifest.get('generator') == 'independent fact-first synthetic corpus v2':
        files['generate_training_data_v2.py'] = ROOT / 'scripts/generate_training_data_v2.py'
        files['RUN_V2.md'] = ROOT / 'docs/cloud_training/v2.md'
    # Verify content hashes before building a GPU package with expensive inputs.
    from extraction_utils import content_hash
    for split in ('train', 'validation'):
        rows = json.loads((data_dir / f'{split}.json').read_text())
        if content_hash(rows) != data_manifest[f'{split}_sha256']:
            raise ValueError(f'{split} does not match the selected data manifest.')
    missing = [str(path) for path in files.values() if not path.is_file()]
    if missing:
        raise ValueError(f'Missing package files: {missing}')
    destination.parent.mkdir(parents=True, exist_ok=True)
    checksums = {}
    with zipfile.ZipFile(destination, 'w', zipfile.ZIP_DEFLATED) as bundle:
        for name, path in files.items():
            payload = path.read_bytes()
            checksums[name] = hashlib.sha256(payload).hexdigest()
            bundle.writestr(f'{folder}/{name}', payload)
        manifest = {'files': checksums, 'training_data_source': str(data_dir.resolve().relative_to(ROOT)) if data_dir.resolve().is_relative_to(ROOT) else data_dir.name,
                    'packaged_data_directory': 'training_data',
                    'train_sha256': data_manifest['train_sha256'],
                    'validation_sha256': data_manifest['validation_sha256']}
        bundle.writestr(f'{folder}/cloud_bundle_manifest.json', json.dumps(manifest, indent=2) + '\n')
    print(f'Built {destination.name} ({destination.stat().st_size / 1024**2:.2f} MiB).')
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=ROOT / 'training_data')
    parser.add_argument('--output', type=Path, default=DESTINATION)
    parser.add_argument('--folder', default='insurance_claims')
    args = parser.parse_args()
    build_bundle(args.data_dir, args.output, args.folder)


if __name__ == '__main__':
    main()
