"""Train and compare Qwen on a Linux CUDA VM with persistent run directories."""

from __future__ import annotations

import argparse
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path

SCRIPT_DIRECTORY = Path(__file__).resolve().parent
ROOT = SCRIPT_DIRECTORY.parent if SCRIPT_DIRECTORY.name == 'scripts' else SCRIPT_DIRECTORY


def commands(run_dir, pilot_only=False):
    run_dir = Path(run_dir)
    if pilot_only:
        return [[sys.executable, '-u', str(SCRIPT_DIRECTORY / 'train_qwen.py'), '--output-dir', str(run_dir / 'pilot'),
                 '--max-steps', '5', '--train-limit', '40', '--validation-limit', '8', '--resume']]
    evaluation = run_dir / 'evaluation'
    return [
        [sys.executable, '-u', str(SCRIPT_DIRECTORY / 'train_qwen.py'), '--output-dir', str(run_dir / 'training'), '--resume'],
        [sys.executable, '-u', str(SCRIPT_DIRECTORY / 'baseline_qwen.py'), '--output', str(evaluation / 'qwen_results.json')],
        [sys.executable, '-u', str(SCRIPT_DIRECTORY / 'evaluate_finetuned_qwen.py'), '--adapter', str(run_dir / 'training/adapter'),
         '--output', str(evaluation / 'qwen_finetuned_results.json')],
        [sys.executable, '-u', str(SCRIPT_DIRECTORY / 'run_eval.py'), '--run-dir', str(evaluation), '--include-finetuned'],
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True,
                        help='Persistent directory for a new run or an existing compatible cloud run.')
    parser.add_argument('--pilot-only', action='store_true')
    parser.add_argument('--dry-run', action='store_true', help='Print commands without creating files or using a GPU.')
    args = parser.parse_args()
    run_dir = args.run_dir.resolve()
    plan = commands(run_dir, args.pilot_only)
    if args.dry_run:
        for command in plan:
            print(shlex.join(command))
        return
    if run_dir == ROOT or ROOT in run_dir.parents and run_dir.parts[len(ROOT.parts)] in ('artifacts', 'training_data', 'archive'):
        raise ValueError('Use a separate run directory; benchmark, training data, and archives are preserved.')
    run_dir.mkdir(parents=True, exist_ok=True)
    logs = run_dir / 'logs'
    logs.mkdir(exist_ok=True)
    if not args.pilot_only:
        evaluation = run_dir / 'evaluation'
        evaluation.mkdir(exist_ok=True)
        source = ROOT / 'artifacts/gpt4o_results.json'
        target = evaluation / source.name
        if target.exists() and target.read_bytes() != source.read_bytes():
            raise ValueError('Existing GPT-4o responses differ; choose a new run directory.')
        if not target.exists():
            shutil.copy2(source, target)
    for command in plan:
        log_path = logs / f'{Path(command[2]).stem}_{time.time_ns()}.log'
        print(shlex.join(command), flush=True)
        with log_path.open('w') as log:
            with subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT, text=True, bufsize=1) as process:
                for line in process.stdout:
                    print(line, end='', flush=True)
                    log.write(line)
                    log.flush()
                return_code = process.wait()
        if return_code:
            raise SystemExit(f'Command failed with status {return_code}. Process log: {log_path}')
    print(f'Outputs saved to {run_dir}', flush=True)


if __name__ == '__main__':
    main()
