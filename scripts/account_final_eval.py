"""Model final-set serial inference costs from saved, complete run records."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from extraction_utils import check_run, load_examples, write_json


def account(examples, runs, *, input_rate, cached_rate, output_rate, gpu_hourly_rate,
            rate_date, gpu_rate_source):
    for name, payload in runs.items():
        check_run(payload, examples)
        if payload['metadata'].get('status') != 'complete' or len(payload['results']) != len(examples):
            raise ValueError(f'{name}: cost requires a complete matching run')
    gpt = runs['gpt4o']['results']
    prompt = sum(row['prompt_tokens'] for row in gpt)
    cached = sum(row.get('cached_prompt_tokens', 0) for row in gpt)
    completion = sum(row['completion_tokens'] for row in gpt)
    if cached > prompt:
        raise ValueError('Cached tokens exceed input tokens.')
    api_cost = ((prompt-cached)*input_rate + cached*cached_rate + completion*output_rate)/1_000_000
    costs = {}
    for name, payload in runs.items():
        elapsed = sum(row['latency_s'] for row in payload['results'])
        usd = api_cost if name == 'gpt4o' else elapsed*gpu_hourly_rate/3600
        costs[name] = {'claims': len(examples), 'measured_inference_seconds': round(elapsed, 3),
                       'modeled_inference_usd': round(usd, 6),
                       'modeled_usd_per_1000_sequential_claims': round(usd*1000/len(examples), 4)}
    return {
        'basis': 'USD per 1,000 sequential claims of the same measured final-set mix',
        'api_rates_usd_per_million_tokens': {'uncached_input': input_rate,
                                            'cached_input': cached_rate, 'output': output_rate},
        'api_rate_checked_date': rate_date,
        'api_token_totals': {'prompt': prompt, 'cached_prompt': cached, 'completion': completion},
        'gpu_hourly_usd': gpu_hourly_rate, 'gpu_rate_source': gpu_rate_source,
        'inference': costs,
        'training_cost': 'Report separately from the adapter training record and actual bill, if available.',
        'limitations': [
            'Modeled costs are not invoices.',
            'GPU estimates use measured generation time and omit model loading, setup, idle storage, transfers and failed attempts.',
            'API estimates use saved successful-response tokens and omit unrecorded failed requests or retries.',
            'API request wall time includes network effects; GPU generation time excludes model loading.',
            'Per-1000 values are serial extrapolations, not measured 1000-claim throughput.',
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--api-input-rate', type=float, required=True)
    parser.add_argument('--api-cached-rate', type=float, required=True)
    parser.add_argument('--api-output-rate', type=float, required=True)
    parser.add_argument('--api-rate-date', required=True)
    parser.add_argument('--gpu-hourly-rate', type=float, required=True)
    parser.add_argument('--gpu-rate-source', required=True)
    args = parser.parse_args()
    rates = (args.api_input_rate, args.api_cached_rate, args.api_output_rate,
             args.gpu_hourly_rate)
    if any(rate < 0 for rate in rates) or args.gpu_hourly_rate == 0:
        parser.error('Rates must be nonnegative and the GPU rate must be positive.')
    examples = load_examples(args.dataset)
    runs = {name: json.loads((args.run_dir / f'{name}_results.json').read_text())
            for name in ('gpt4o', 'qwen', 'qwen_finetuned')}
    result = account(examples, runs, input_rate=args.api_input_rate,
                     cached_rate=args.api_cached_rate, output_rate=args.api_output_rate,
                     gpu_hourly_rate=args.gpu_hourly_rate, rate_date=args.api_rate_date,
                     gpu_rate_source=args.gpu_rate_source)
    output = args.output or args.run_dir / 'cost_accounting.json'
    write_json(output, result)
    print(f'Saved {output}')


if __name__ == '__main__':
    main()
