"""Run the trained Qwen adapter using the unchanged baseline inference path."""

import argparse
from pathlib import Path

from adapter_utils import validate_adapter
from baseline_qwen import MODEL_REVISION, load_extractor
from extraction_utils import content_hash, file_hash, load_examples, run_benchmark


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--adapter', type=Path, required=True)
    parser.add_argument('--dataset', type=Path, default=Path('artifacts/dataset.json'))
    parser.add_argument('--output', type=Path, default=Path('artifacts/qwen_finetuned_results.json'))
    parser.add_argument('--limit', type=int)
    args = parser.parse_args()
    examples = load_examples(args.dataset)
    summary, _ = validate_adapter(args.adapter, MODEL_REVISION)
    if summary['benchmark_sha256'] != content_hash(examples):
        raise ValueError('Evaluation dataset differs from the benchmark excluded during training.')
    extract, settings = load_extractor(args.adapter)
    settings['dataset_file_sha256'] = file_hash(args.dataset)
    run_benchmark(extract, examples, args.output, settings, args.limit)


if __name__ == '__main__':
    main()
