"""Inspect training checkpoints and verify resume compatibility."""

import json
from pathlib import Path


def latest_checkpoint(output_dir):
    candidates = []
    for path in (Path(output_dir) / 'checkpoints').glob('checkpoint-*'):
        try:
            step = int(path.name.split('-')[-1])
            state = json.loads((path / 'trainer_state.json').read_text())
            required = ('adapter_config.json', 'adapter_model.safetensors',
                        'optimizer.pt', 'scheduler.pt', 'rng_state.pth')
            if state.get('global_step') != step or not all(
                (path / name).is_file() and (path / name).stat().st_size > 0 for name in required
            ):
                continue
        except (ValueError, OSError):
            continue
        candidates.append((step, path))
    return max(candidates, default=(0, None), key=lambda item: item[0])[1]


def check_resume(previous, proposed):
    keys = ('model', 'model_revision', 'prompt_sha256', 'schema_sha256',
            'train_sha256', 'validation_sha256', 'benchmark_sha256',
            'compute_dtype', 'gpu', 'loss_scope', 'logit_scope', 'attention_implementation')
    for key in keys:
        if previous.get(key) != proposed.get(key):
            raise ValueError(f'Resume has incompatible {key}; use a new output directory.')
    argument_keys = ('num_train_epochs', 'max_steps', 'gradient_accumulation_steps',
                     'learning_rate', 'seed', 'data_seed', 'warmup_ratio',
                     'lr_scheduler_type', 'per_device_train_batch_size')
    for key in argument_keys:
        if previous['training_arguments'].get(key) != proposed['training_arguments'].get(key):
            raise ValueError(f'Resume has incompatible training setting {key}.')
    for package in ('torch', 'transformers', 'peft', 'bitsandbytes', 'accelerate'):
        if previous.get('environment', {}).get(package) != proposed.get('environment', {}).get(package):
            raise ValueError(f'Resume has incompatible {package} version; restore the recorded environment.')
    for key in ('r', 'lora_alpha', 'lora_dropout', 'bias', 'task_type'):
        if previous.get('lora', {}).get(key) != proposed.get('lora', {}).get(key):
            raise ValueError(f'Resume has incompatible adapter setting {key}.')
    old_loss = previous.get('source_files_sha256', {}).get('completion_loss.py')
    new_loss = proposed.get('source_files_sha256', {}).get('completion_loss.py')
    if old_loss != new_loss:
        raise ValueError('Resume has incompatible loss implementation; use a new output directory.')
