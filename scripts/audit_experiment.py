"""Verify dataset separation and estimate comparable costs from saved run records."""

import argparse
import json
from pathlib import Path

from extraction_utils import content_hash, file_hash, load_examples, schema_errors, write_json
from train_qwen import check_splits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, default=Path('reports/qwen1000'))
    parser.add_argument('--gpu-hourly-usd', type=float, default=0.74)
    args = parser.parse_args()
    if args.gpu_hourly_usd <= 0:
        raise ValueError('GPU hourly rate must be positive.')
    paths = {'benchmark': Path('artifacts/dataset.json'),
             'train': Path('training_data/train.json'),
             'validation': Path('training_data/validation.json')}
    splits = {name: load_examples(path) for name, path in paths.items()}
    check_splits(splits['train'], splits['validation'], splits['benchmark'])
    manifest = json.loads(Path('training_data/manifest.json').read_text())
    for name in ('train', 'validation'):
        if content_hash(splits[name]) != manifest[f'{name}_sha256']:
            raise ValueError(f'{name} does not match the generation manifest.')
    if file_hash(Path('scripts/generate_training_data.py')) != manifest['generator_sha256']:
        raise ValueError('Generator does not match the saved manifest.')
    narrative_ids = {name: {content_hash(row['claim_text'].strip().lower()) for row in rows}
                     for name, rows in splits.items()}
    answer_ids = {name: {content_hash(row['ground_truth']) for row in rows}
                  for name, rows in splits.items()}
    audit = {
        'benchmark_source': 'https://huggingface.co/datasets/Cleanlab/insurance-claims-extraction',
        'upstream_split': 'train; reserved entirely for project evaluation',
        'splits': {name: {'count': len(rows), 'file_sha256': file_hash(paths[name]),
                         'content_sha256': content_hash(rows),
                         'schema_valid_answers': sum(not schema_errors(row['ground_truth']) for row in rows)}
                   for name, rows in splits.items()},
        'normalized_narrative_overlap_counts': {
            'train_validation': len(narrative_ids['train'] & narrative_ids['validation']),
            'train_benchmark': len(narrative_ids['train'] & narrative_ids['benchmark']),
            'validation_benchmark': len(narrative_ids['validation'] & narrative_ids['benchmark'])},
        'exact_answer_benchmark_overlap_counts': {
            name: len(answer_ids[name] & answer_ids['benchmark']) for name in ('train', 'validation')},
        'generator_manifest_verified': True,
        'benchmark_used_for_generation': manifest['benchmark_used_for_generation'],
        'limitations': ['Exact checks do not establish absence of paraphrases or semantic overlap.',
                       'Public benchmark exposure during model pretraining cannot be ruled out.',
                       'Synthetic training and validation share a template family.']}
    report = json.loads((args.run_dir / 'results.json').read_text())
    training = json.loads((args.run_dir / 'training_summary.json').read_text())
    expected = {'benchmark': 'benchmark_sha256', 'train': 'train_sha256', 'validation': 'validation_sha256'}
    for split, key in expected.items():
        if training[key] != content_hash(splits[split]):
            raise ValueError(f'Training record mismatch for {split}.')
    gpt = json.loads((args.run_dir / 'gpt4o_results.json').read_text())['results']
    tokens = {key: sum(row[key] for row in gpt) for key in
              ('prompt_tokens', 'completion_tokens', 'cached_prompt_tokens')}
    rates = {'input': 2.50, 'cached_input': 1.25, 'output': 10.00}
    api_cost = ((tokens['prompt_tokens'] - tokens['cached_prompt_tokens']) * rates['input']
                + tokens['cached_prompt_tokens'] * rates['cached_input']
                + tokens['completion_tokens'] * rates['output']) / 1_000_000
    inference = []
    for row in report['results']:
        cost = api_cost if row['label'].startswith('GPT') else row['total_inference_time_s'] * args.gpu_hourly_usd / 3600
        inference.append({'model': row['label'], 'measured_claims': row['n'],
                          'measured_inference_seconds': row['total_inference_time_s'],
                          'estimated_inference_usd': cost,
                          'sequential_seconds_per_1000': row['total_inference_time_s'] * 1000 / row['n'],
                          'estimated_inference_usd_per_1000': cost * 1000 / row['n']})
    cost = {
        'basis': 'USD per 1,000 sequential claims with the same narrative set, prompt, schema, and 1024-token output cap',
        'gpu': training['gpu'], 'gpu_hourly_usd': args.gpu_hourly_usd,
        'gpu_rate_source': 'User-reported deployed Runpod offer; not an invoice',
        'api_rates_usd_per_million_tokens': rates,
        'api_rate_source': 'https://developers.openai.com/api/docs/models/gpt-4o',
        'api_rate_checked_date': '2026-10-05', 'api_tokens_for_30_claims': tokens,
        'training_loop_seconds': training['training_wall_time_s'],
        'training_loop_estimated_usd': training['training_wall_time_s'] * args.gpu_hourly_usd / 3600,
        'training_preparation_export_seconds': training['total_wall_time_s'],
        'training_preparation_export_estimated_usd': training['total_wall_time_s'] * args.gpu_hourly_usd / 3600,
        'inference': inference,
        'amortization': 'For N claims: adapted cost = inference cost + one-time training preparation/export cost; multiply by 1000/N for cost per 1000.',
        'limitations': ['These are modeled costs, not verified billed expenses.',
                       'GPU cost excludes loading for inference, installation, idle time, storage, transfer, taxes, pilots, and failed attempts.',
                       'API cost uses saved successful-response tokens and current standard rates; unrecorded failed/retried request charges are excluded.',
                       'API latency includes transport and SDK retries; local latency includes tokenization, synchronized generation, and decoding but excludes loading.',
                       'Projections assume serial execution and the same claim mix; they are not measured 1000-claim throughput.']}
    write_json(args.run_dir / 'data_audit.json', audit)
    write_json(args.run_dir / 'cost_accounting.json', cost)
    print('Verified split counts, schema validity, generator hashes, and zero exact benchmark overlaps.')
    print(json.dumps(cost, indent=2))


if __name__ == '__main__':
    main()
