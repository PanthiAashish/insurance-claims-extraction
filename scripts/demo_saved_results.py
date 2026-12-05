"""Read-only recording demo: rescore saved responses without model inference."""

import argparse
import json
from pathlib import Path

from extraction_utils import check_run, load_examples, validate_output
from run_eval import MODEL_LABELS, QWEN_MODEL_REVISION, evaluate
from score_utils import aggregate, score_example


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--example', action='store_true', help='Show and validate one saved prediction instead of the final table.')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    examples = load_examples(root / 'artifacts/dataset.json')
    run_dir = root / 'reports/qwen_v2'
    if args.example:
        payload = json.loads((run_dir / 'qwen_finetuned_results.json').read_text())
        check_run(payload, examples)
        checks = validate_output(payload['results'][0]['raw_output'])
        scores = aggregate([score_example(checks['prediction'], examples[0]['ground_truth'])])
        print('Example 0: saved prediction from the completed revised QLoRA run.\n')
        print('NARRATIVE EXCERPT\n' + examples[0]['claim_text'][:650] + '\n[excerpt ends]\n')
        print('SAVED PREDICTION\n' + json.dumps(checks['prediction'], indent=2))
        print(f'\nParseable JSON: {checks["raw_valid_json"]}')
        print(f'Schema compliant: {checks["schema_valid"]}')
        print(f'Field F1 for this claim: {scores["field_f1"]:.2%}')
        print('Schema compliance alone does not establish factual correctness.')
        print('This command validates a saved response. It does not generate a new prediction.')
        return
    print('Re-evaluating saved responses. No model inference or API calls.\n')
    print(f'{"Model":<22} {"Claims":>7} {"Field F1":>11} {"Schema":>10} {"Mean time":>12}')
    for model, label in [
        ('gpt4o', MODEL_LABELS['gpt4o']),
        ('qwen', MODEL_LABELS['qwen']),
        ('qwen_finetuned', 'Qwen QLoRA, revised data'),
    ]:
        result = evaluate(
            run_dir / f'{model}_results.json', label, examples,
            expected_model_revision=QWEN_MODEL_REVISION if model.startswith('qwen') else None,
        )
        short_label = {'gpt4o': 'GPT-4o', 'qwen': 'Base Qwen', 'qwen_finetuned': 'Revised QLoRA Qwen'}[model]
        print(f'{short_label:<22} {result["n"]:>7} {result["field_f1"]:>10.2%}'
              f' {result["schema_validity"]:>9.2%} {result["avg_latency_s"]:>10.2f}s')
    print('\nLatency comes from the recorded inference runs, not this rescoring command.')


if __name__ == '__main__':
    main()
