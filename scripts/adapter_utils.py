"""Verify a trained adapter before loading it for benchmark inference."""

import json
from pathlib import Path

from claims_schema import PROMPT_SHA256, SCHEMA_SHA256
from extraction_utils import file_hash


def validate_adapter(adapter_path, expected_revision):
    directory = Path(adapter_path)
    summary_path = directory.parent / 'training_summary.json'
    summary = json.loads(summary_path.read_text())
    for key, value in (
        ('status', 'complete'), ('model_revision', expected_revision),
        ('prompt_sha256', PROMPT_SHA256), ('schema_sha256', SCHEMA_SHA256),
        ('benchmark_used_for_training', False), ('pilot', False),
    ):
        if summary.get(key) != value:
            raise ValueError(f'Adapter has incompatible {key}. Use a completed full training run.')
    hashes = {path.name: file_hash(path) for path in sorted(directory.iterdir()) if path.is_file()}
    if not hashes or hashes != summary.get('adapter_files_sha256'):
        raise ValueError('Adapter files do not match the completed training record.')
    return summary, hashes
