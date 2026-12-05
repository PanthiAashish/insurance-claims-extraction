"""Run the trained Qwen adapter using the unchanged baseline inference path."""

import argparse
from pathlib import Path

from adapter_utils import validate_adapter
from baseline_qwen import MODEL_REVISION, load_extractor
from extraction_utils import content_hash, file_hash, load_examples, run_benchmark
from train_qwen import check_splits


def verify_evaluation_separation(summary, examples, train, validation):
    """Accept a new test set only when it is separate from the adapter data."""
    if summary['train_sha256'] != content_hash(train):
        raise ValueError('Training data does not match the adapter record.')
    if summary['validation_sha256'] != content_hash(validation):
        raise ValueError('Validation data does not match the adapter record.')
    check_splits(train, validation, examples)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--adapter', type=Path, required=True)
    parser.add_argument('--dataset', type=Path, default=Path('artifacts/dataset.json'))
    parser.add_argument('--output', type=Path, default=Path('artifacts/qwen_finetuned_results.json'))
    parser.add_argument('--train', type=Path, default=Path('training_data_v2/train.json'),
                        help='Training split recorded by this adapter.')
    parser.add_argument('--validation', type=Path, default=Path('training_data_v2/validation.json'),
                        help='Validation split recorded by this adapter.')
    parser.add_argument('--limit', type=int)
    args = parser.parse_args()
    examples = load_examples(args.dataset)
    summary, _ = validate_adapter(args.adapter, MODEL_REVISION)
    verify_evaluation_separation(summary, examples, load_examples(args.train), load_examples(args.validation))
    extract, settings = load_extractor(args.adapter)
    settings['dataset_file_sha256'] = file_hash(args.dataset)
    run_benchmark(extract, examples, args.output, settings, args.limit)


if __name__ == '__main__':
    main()
