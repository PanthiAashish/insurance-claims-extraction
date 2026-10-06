"""Package the training workflow, synthetic data, and completed baselines for Colab."""

import hashlib
import json
from pathlib import Path

from build_colab_notebook import markdown_cell, source_cell, project_file
from claims_schema import PROTOCOL_ID

ROOT = Path(__file__).resolve().parent.parent
BUNDLE = ROOT / 'generated/finetuning_bundle'
NOTEBOOK = ROOT / 'notebooks/qwen_finetuning_colab.ipynb'
FILES = [
    'claims_schema.py', 'extraction_utils.py', 'score_utils.py',
    'baseline_gpt4o.py', 'baseline_qwen.py', 'run_eval.py',
    'generate_training_data.py', 'train_qwen.py', 'adapter_utils.py', 'completion_loss.py', 'training_recovery.py',
    'evaluate_finetuned_qwen.py', 'requirements.txt', 'requirements-gpu.txt',
    'requirements-training.txt', 'artifacts/dataset.json',
    'artifacts/gpt4o_results.json', 'artifacts/qwen_results.json',
    'training_data/train.json', 'training_data/validation.json', 'training_data/manifest.json',
]

RUNNER_SOURCE = '''import subprocess, sys, time
from collections import deque

def run_script(*arguments):
    log_directory = run_root / 'logs'
    log_directory.mkdir(parents=True, exist_ok=True)
    log_path = log_directory / f'{pathlib.Path(str(arguments[0])).stem}_{time.time_ns()}.log'
    command = [sys.executable, '-u', *map(str, arguments)]
    tail = deque(maxlen=40)
    with log_path.open('w') as log:
        with subprocess.Popen(command, cwd=str(workdir), stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True, bufsize=1) as process:
            for line in process.stdout:
                print(line, end='', flush=True)
                log.write(line)
                log.flush()
                tail.append(line)
            return_code = process.wait()
    print('Process log:', log_path)
    if return_code:
        raise RuntimeError(f'Process exited with status {return_code}. Log: {log_path}\\n'
                           + ''.join(tail))

run_script('-m', 'pip', 'install', '-q', '-r', workdir / 'requirements-training.txt')
'''

RUN_SELECTION_SOURCE = '''def select_run(storage, recover_run, drive_connected):
    if not isinstance(recover_run, str):
        raise ValueError('RECOVER_RUN must be a directory name string or an empty string.')
    choice = recover_run.strip()
    if choice and not drive_connected:
        raise RuntimeError('Google Drive is not mounted. A saved Drive run cannot be recovered from temporary Colab storage.')
    existing_runs = sorted(path for path in storage.glob('*') if path.is_dir())
    for path in existing_runs:
        summary_path = path / 'full/training_summary.json'
        status = 'not started'
        if summary_path.exists():
            try:
                status = json.loads(summary_path.read_text()).get('status', 'unknown')
            except (ValueError, OSError):
                status = 'unreadable summary'
        saved = len(list((path / 'full/checkpoints').glob('checkpoint-*/trainer_state.json')))
        print(path.name, '| full training:', status, '| checkpoint records:', saved)
    if choice:
        available = {path.name: path for path in existing_runs}
        if choice not in available:
            raise ValueError('RECOVER_RUN does not match a listed run directory.')
        return available[choice]
    directory = storage / datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%f')
    directory.mkdir(parents=True, exist_ok=False)
    return directory
'''


def main():
    absent = [name for name in FILES if not project_file(name).exists()]
    if absent:
        raise SystemExit(f'Missing files: {absent}. Generate training data and complete both baselines first.')
    BUNDLE.mkdir(parents=True, exist_ok=True)
    checksums = {}
    for name in FILES:
        payload = project_file(name).read_bytes()
        (BUNDLE / Path(name).name).write_bytes(payload)
        checksums[name] = hashlib.sha256(payload).hexdigest()
    manifest_name = 'finetuning_bundle_manifest.json'
    manifest = (json.dumps({'protocol': PROTOCOL_ID, 'files': checksums}, indent=2) + '\n').encode()
    (BUNDLE / manifest_name).write_bytes(manifest)
    manifest_hash = hashlib.sha256(manifest).hexdigest()
    targets = {Path(name).name: name for name in FILES}
    setup = f'''# Set the saved run directory name to recover it; an empty string creates a new run.
RECOVER_RUN = ""

import hashlib, json, pathlib, platform
import torch
from google.colab import files, drive
if platform.system() == 'Darwin' or not torch.cuda.is_available():
    raise RuntimeError('Select a Colab T4 or A100 GPU runtime.')
print('GPU:', torch.cuda.get_device_name(0))
print('Upload all files inside finetuning_bundle together.')
uploaded = files.upload()
expected = {checksums!r}
targets = {targets!r}
if set(uploaded) != set(targets) | {{{manifest_name!r}}}:
    raise ValueError('Upload exactly all files from the matching finetuning_bundle folder.')
if hashlib.sha256(uploaded[{manifest_name!r}]).hexdigest() != {manifest_hash!r}:
    raise ValueError('Manifest does not match this notebook.')
if json.loads(uploaded[{manifest_name!r}])['files'] != expected:
    raise ValueError('Unexpected manifest file list.')
workdir = pathlib.Path('/content/insurance_claims_training')
workdir.mkdir(parents=True, exist_ok=True)
for filename, name in targets.items():
    if hashlib.sha256(uploaded[filename]).hexdigest() != expected[name]:
        raise ValueError(f'Checksum mismatch: {{filename}}')
    destination = workdir / name
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(uploaded[filename])
drive_connected = False
try:
    drive.mount('/content/drive')
    drive_connected = pathlib.Path('/content/drive/MyDrive').is_dir()
except Exception as error:
    print('Google Drive mount error:', error)
if drive_connected:
    storage = pathlib.Path('/content/drive/MyDrive/insurance_claims_training')
else:
    storage = pathlib.Path('/content/insurance_claims_training_runs')
    print('Output storage: temporary Colab filesystem.')
    print('Export artifacts before runtime deletion to retain them.')
from datetime import datetime, timezone
{RUN_SELECTION_SOURCE}
run_root = select_run(storage, RECOVER_RUN, drive_connected)
print('Checkpoints, adapters, and training records will be saved to:', run_root)
'''
    cells = [
        markdown_cell('# Insurance claim extraction with Qwen QLoRA\n\n'
                      'This notebook trains a QLoRA adapter for Qwen2.5-7B-Instruct and measures extraction '
                      'accuracy, training duration, and inference latency. The dataset contains 1,000 '
                      'template-generated training claims and 200 validation claims. The 30-claim evaluation '
                      'benchmark is excluded from training and checkpoint selection. Validation claims share '
                      'the training template family; validation loss measures performance within that family.\n\n'
                      'Use a **T4 or A100 GPU** runtime. Upload every file in `finetuning_bundle/` when prompted. '
                      'Run the timing pilot and review its duration estimate before starting full training. '
                      'The workflow uses stored GPT-4o results and makes no OpenAI API requests.\n\n'
                      'Output storage is Google Drive when mounted, or the temporary Colab filesystem otherwise. '
                      'Artifacts in temporary storage must be exported before runtime deletion. To recover a run, '
                      'set `RECOVER_RUN` in the setup cell to its directory name and mount Drive. Leave the setting '
                      'empty to create a new run. Completed stages are reused; interrupted training '
                      'resumes from a compatible checkpoint. A run without a saved checkpoint requires a new '
                      'training directory. A summary marked running records a previous state and does not '
                      'establish that a process is still active.'),
        source_cell(setup),
        source_cell(RUNNER_SOURCE),
        markdown_cell('## Timing pilot\n\n'
                      'Run five optimizer steps using 40 training claims and eight validation claims. Each '
                      'optimizer step accumulates gradients from eight examples. This run checks the training '
                      'configuration and GPU memory requirements and estimates full-training duration. Its '
                      'adapter is excluded from benchmark evaluation and final checkpoint selection. '
                      'The loss projects only supervised answer positions into the vocabulary; the complete '
                      'prompt remains available as context.'),
        source_cell("run_script('train_qwen.py', '--output-dir', run_root / 'pilot', '--max-steps', '5', '--train-limit', '40', '--validation-limit', '8', '--resume')\n"
                    "import math\n"
                    "pilot = json.loads((run_root / 'pilot/training_summary.json').read_text())\n"
                    "train_count = len(json.loads((workdir / 'training_data/train.json').read_text()))\n"
                    "estimated_steps = math.ceil(train_count / 8) * 2\n"
                    "print(f\"Pilot training time: {pilot['training_wall_time_s'] / 60:.1f} minutes\")\n"
                    "print(f\"Rough full-training projection: {pilot['seconds_per_optimizer_step'] * estimated_steps / 3600:.2f} hours\")\n"
                    "print('This projection is approximate: full validation, sequence lengths, initialization, and GPU load can change it.')\n"),
        markdown_cell('## Full training\n\n'
                      'Train for two epochs and select the checkpoint with the lowest synthetic validation loss. '
                      'The progress display reports elapsed time and estimated remaining time. Training duration '
                      'depends on GPU hardware, sequence lengths, validation, and checkpoint writes. '
                      'Benchmark scores are not used to select a checkpoint. New full runs evaluate and save '
                      'every 25 optimizer steps. Recovery restores adapter weights, optimizer, scheduler, and '
                      'random state from the latest complete checkpoint. Resumed runs preserve their recorded '
                      'checkpoint schedule and require matching data, GPU type, and training package versions. '
                      'Training uses expandable CUDA allocation segments and periodic cache release to limit '
                      'memory fragmentation. Cache release can increase training duration.'),
        source_cell("run_script('train_qwen.py', '--output-dir', run_root / 'full', '--epochs', '2', '--resume')\n"),
        markdown_cell('## Final benchmark\n\n'
                      'Evaluate the selected adapter on all 30 benchmark claims using the shared extraction '
                      'prompt and baseline decoding settings. The report compares GPT-4o, base Qwen, and adapted '
                      'Qwen using field metrics, schema validity, training duration, and inference latency. '
                      'The base-to-adapter latency ratio requires matching GPU type, compute dtype, quantization, '
                      'and timing scope.'),
        source_cell("run_script('evaluate_finetuned_qwen.py', '--adapter', run_root / 'full/adapter', '--output', run_root / 'qwen_finetuned_results.json')\n"
                    "import shutil\n"
                    "shutil.copy2(run_root / 'qwen_finetuned_results.json', workdir / 'artifacts/qwen_finetuned_results.json')\n"
                    "run_script('run_eval.py', '--include-finetuned')\n"
                    "shutil.copy2(workdir / 'artifacts/results.json', run_root / 'results.json')\n"),
        markdown_cell('## Artifact export\n\n'
                      'Export the trained adapter, training summaries, raw benchmark responses, and comparison '
                      'report as a ZIP archive. Place `qwen_finetuned_results.json` and `results.json` in the '
                      'project’s `artifacts/` directory. Preserve the adapter directory beside '
                      '`training_summary.json`; inference verifies the adapter checksums against that record. '
                      'Drive-backed run directories retain checkpoints independently of this export.'),
        source_cell("import zipfile\n"
                    "export = pathlib.Path('/content/qwen_finetuning_outputs.zip')\n"
                    "with zipfile.ZipFile(export, 'w', zipfile.ZIP_DEFLATED) as output:\n"
                    "    for path in sorted((run_root / 'full/adapter').iterdir()):\n"
                    "        if path.is_file():\n"
                    "            output.write(path, 'qwen_adapter/adapter/' + path.name)\n"
                    "    output.write(run_root / 'full/training_summary.json', 'qwen_adapter/training_summary.json')\n"
                    "    output.write(run_root / 'pilot/training_summary.json', 'pilot_training_summary.json')\n"
                    "    output.write(run_root / 'qwen_finetuned_results.json', 'qwen_finetuned_results.json')\n"
                    "    output.write(run_root / 'results.json', 'results.json')\n"
                    "files.download(str(export))\n"),
    ]
    notebook = {
        'cells': cells, 'nbformat': 4, 'nbformat_minor': 5,
        'metadata': {'accelerator': 'GPU', 'colab': {'provenance': [], 'gpuType': 'T4'},
                     'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
                     'language_info': {'name': 'python'}, 'bundle_manifest_sha256': manifest_hash},
    }
    NOTEBOOK.write_text(json.dumps(notebook, indent=1) + '\n')
    print(f'Built {NOTEBOOK.name} and {BUNDLE.name}/ with {len(FILES)} verified source/data files.')


if __name__ == '__main__':
    main()
