"""Paired claim bootstrap and error summary from compatible saved runs."""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from extraction_utils import check_run, load_examples, validate_output, write_json
from score_utils import aggregate, score_example

ROOT = Path(__file__).resolve().parents[1]


def load_scores(path: Path, examples: list) -> list[dict]:
    payload = json.loads(path.read_text())
    check_run(payload, examples)
    if payload['metadata'].get('status') != 'complete' or len(payload['results']) != len(examples):
        raise ValueError(f'{path}: a complete run is required for paired analysis')
    return [
        score_example(validate_output(row['raw_output'])['prediction'] or {}, example['ground_truth'])
        for row, example in zip(payload['results'], examples)
    ]


def paired_summary(base: list[dict], tuned: list[dict], *, n_boot=10000, seed=43) -> dict:
    if len(base) != len(tuned) or not base or n_boot < 100:
        raise ValueError('Paired scores need equal nonzero lengths and at least 100 resamples.')
    n = len(base)
    rng = random.Random(seed)
    delta = []
    for _ in range(n_boot):
        indices = [rng.randrange(n) for _ in range(n)]
        delta.append(100 * (
            aggregate([tuned[i] for i in indices])['field_f1']
            - aggregate([base[i] for i in indices])['field_f1']
        ))
    delta.sort()

    def detail(rows):
        return {
            'field_f1': aggregate(rows)['field_f1'],
            'exact_claims': sum(row['exact_match'] for row in rows),
            'mismatch_types': dict(Counter(kind for row in rows for _, kind, _, _ in row['mismatches'])),
        }

    return {
        'n_claims': n, 'base': detail(base), 'adapted': detail(tuned),
        'gain_percentage_points': round(100 * (aggregate(tuned)['field_f1'] - aggregate(base)['field_f1']), 2),
        'paired_bootstrap': {
            'replicates': n_boot, 'seed': seed,
            'interval_95_percentage_points': [round(delta[int(0.025*n_boot)], 2),
                                              round(delta[int(0.975*n_boot)], 2)],
            'fraction_nonpositive': round(sum(x <= 0 for x in delta) / n_boot, 4),
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, default=ROOT / 'artifacts/dataset.json')
    parser.add_argument('--run-dir', type=Path, default=ROOT / 'reports/qwen_v2')
    parser.add_argument('--output', type=Path, help='Optional JSON output; prints summary either way.')
    parser.add_argument('--replicates', type=int, default=10000)
    parser.add_argument('--seed', type=int, default=43)
    args = parser.parse_args()
    examples = load_examples(args.dataset)
    base = load_scores(args.run_dir / 'qwen_results.json', examples)
    tuned = load_scores(args.run_dir / 'qwen_finetuned_results.json', examples)
    result = paired_summary(base, tuned, n_boot=args.replicates, seed=args.seed)
    if args.output:
        write_json(args.output, result)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
