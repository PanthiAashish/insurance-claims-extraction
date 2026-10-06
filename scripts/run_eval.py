"""Evaluate runs only when their prompt, schema, and dataset fingerprints match."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import statistics
from collections import defaultdict
from pathlib import Path

from claims_schema import PROMPT_SHA256, PROTOCOL_ID, SCHEMA_SHA256
from baseline_qwen import MODEL_REVISION as QWEN_MODEL_REVISION
from extraction_utils import (
    DEFAULT_DATASET, DEFAULT_RUN_DIR, check_run, content_hash,
    load_examples, validate_output, write_json,
)
from score_utils import aggregate, bootstrap_ci, flatten, score_example

MODEL_LABELS = {
    "gpt4o": "GPT-4o (zero-shot, shared schema)",
    "qwen": "Qwen2.5-7B-Instruct (zero-shot, 4-bit, shared schema)",
}


def per_field_metrics(predictions: list, truths: list) -> dict:
    groups = defaultdict(list)
    for prediction, truth in zip(predictions, truths):
        pred, target = flatten(prediction), flatten(truth)
        for key in sorted(set(pred) | set(target)):
            field = re.sub(r"\.\d+(?=\.|$)", ".*", key)
            groups[field].append(score_example({key: pred.get(key)}, {key: target.get(key)}))
    return {
        key: {
            **aggregate(scores),
            "support": sum(score["tp"] + score["fn"] for score in scores),
            **{count: sum(score[count] for score in scores) for count in ("tp", "fp", "fn", "tn")},
        }
        for key, scores in sorted(groups.items())
    }


def evaluate(
    path: Path, label: str, examples: list, allow_partial=False,
    expected_model_revision=None,
) -> dict:
    payload = json.loads(Path(path).read_text())
    if not isinstance(payload, dict) or "metadata" not in payload:
        raise ValueError("This file is not a benchmark run with reproducibility metadata.")
    check_run(payload, examples)
    if (expected_model_revision is not None
            and payload["metadata"]["settings"].get("model_revision") != expected_model_revision):
        raise ValueError(
            f"{path}: model snapshot differs; expected {expected_model_revision}."
        )
    results = payload["results"]
    complete = len(results) == len(examples) and payload["metadata"].get("status") == "complete"
    if not results:
        raise ValueError(f"{path}: no model responses have been saved.")
    if not complete and not allow_partial:
        raise ValueError(f"{path}: incomplete run; resume it or explicitly pass --allow-partial.")
    # Raw responses are authoritative, not previously cached validation flags.
    checks = [validate_output(row["raw_output"]) for row in results]
    predictions = [
        check["prediction"] if isinstance(check["prediction"], dict) else {}
        for check in checks
    ]
    truths = [examples[index]["ground_truth"] for index in range(len(results))]
    scores = [score_example(pred, truth) for pred, truth in zip(predictions, truths)]
    metrics = aggregate(scores)
    lo, hi = bootstrap_ci(scores)
    n = len(results)
    latencies = sorted(row['latency_s'] for row in results)
    return {
        "label": label, "complete": complete, **metrics, "f1_ci": [lo, hi],
        "json_validity": round(sum(check["raw_valid_json"] for check in checks) / n, 4),
        "schema_validity": round(sum(check["schema_valid"] for check in checks) / n, 4),
        "schema_and_field_exact_match_rate": round(sum(
            check["schema_valid"] and score["exact_match"]
            for check, score in zip(checks, scores)
        ) / n, 4),
        "avg_latency_s": round(sum(row["latency_s"] for row in results) / n, 3),
        "median_latency_s": round(statistics.median(latencies), 3),
        "p95_latency_s": round(latencies[max(0, math.ceil(0.95 * n) - 1)], 3),
        "total_inference_time_s": round(sum(latencies), 3),
        "sequential_seconds_per_1000_claims": round(sum(latencies) / n * 1000, 1),
        "truncated_responses": sum(bool(row.get("truncated")) for row in results),
        "total_prompt_tokens": sum(row.get("prompt_tokens", 0) for row in results),
        "total_completion_tokens": sum(row.get("completion_tokens", 0) for row in results),
        "per_field": per_field_metrics(predictions, truths),
        "validation_failures": [
            {"example_index": index, "parse_error": check["parse_error"],
             "schema_errors": check["schema_errors"]}
            for index, check in enumerate(checks) if not check["schema_valid"]
        ],
        "settings": payload["metadata"]["settings"],
        "run_metadata": {
            key: payload["metadata"].get(key) for key in (
                "protocol", "started_at", "completed_at", "prompt_sha256",
                "schema_sha256", "dataset_sha256", "n_examples",
                "environment", "source_files_sha256", "source_provenance_note",
                "run_id",
            )
        },
    }


def training_comparison(rows):
    by_label = {row['label']: row for row in rows}
    base = by_label.get(MODEL_LABELS['qwen'])
    gpt = by_label.get(MODEL_LABELS['gpt4o'])
    tuned = by_label.get('Qwen2.5-7B-Instruct (QLoRA fine-tuned, 4-bit, shared schema)')
    if not all((base, gpt, tuned)) or not all(row['complete'] for row in (base, gpt, tuned)):
        return None
    initial_gap = gpt['field_f1'] - base['field_f1']
    training = tuned['settings'].get('training_summary', {})
    timing_keys = ('gpu', 'compute_dtype', 'quantization', 'latency_scope')
    comparable = all(base['settings'].get(key) is not None
                     and base['settings'].get(key) == tuned['settings'].get(key)
                     for key in timing_keys)
    return {
        'field_f1_gain_percentage_points': round((tuned['field_f1'] - base['field_f1']) * 100, 2),
        'fraction_of_gpt4o_f1_gap_closed': round((tuned['field_f1'] - base['field_f1']) / initial_gap, 4) if initial_gap > 0 else None,
        'training_wall_time_s': training.get('training_wall_time_s'),
        'training_total_wall_time_s': training.get('total_wall_time_s'),
        'training_timing_complete': training.get('timing_complete', True),
        'training_gpu': training.get('gpu'),
        'base_and_tuned_timing_hardware_and_scope_match': comparable,
        'tuned_to_base_latency_ratio': round(tuned['avg_latency_s'] / base['avg_latency_s'], 3) if comparable and base['avg_latency_s'] > 0 else None,
        'timing_note': '1,000-claim times are sequential projections, not measured batch throughput. Hardware/scope match does not control runtime load or software differences.',
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    parser.add_argument("--allow-partial", action="store_true", help="Clearly label an incomplete comparison.")
    parser.add_argument('--include-finetuned', action='store_true', help='Require the fine-tuned run in a three-model comparison.')
    args = parser.parse_args()
    examples = load_examples(args.dataset)
    rows, missing = [], []
    labels = dict(MODEL_LABELS)
    if args.include_finetuned or (args.run_dir / 'qwen_finetuned_results.json').exists():
        labels['qwen_finetuned'] = 'Qwen2.5-7B-Instruct (QLoRA fine-tuned, 4-bit, shared schema)'
    for model, label in labels.items():
        path = args.run_dir / f"{model}_results.json"
        if not path.exists():
            missing.append(model)
            continue
        rows.append(evaluate(
            path, label, examples, args.allow_partial,
            expected_model_revision=QWEN_MODEL_REVISION if model.startswith('qwen') else None,
        ))
    if not rows:
        raise SystemExit("No corrected baseline results exist yet. Run the baseline scripts first.")
    if missing and not args.allow_partial:
        raise SystemExit(f"Missing corrected runs: {', '.join(missing)}. Use --allow-partial to report available runs.")
    comparison_complete = not missing and all(row["complete"] for row in rows)
    report = {
        "protocol": PROTOCOL_ID, "comparison_complete": comparison_complete,
        "prompt_sha256": PROMPT_SHA256, "schema_sha256": SCHEMA_SHA256,
        "dataset_sha256": content_hash(examples), "expected_n": len(examples),
        "evaluation_source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "bootstrap": {"method": "example-level bootstrap", "replicates": 2000, "seed": 0},
        "missing_models": missing, "results": rows,
        'fine_tuning_comparison': training_comparison(rows),
    }
    for row in rows:
        print(f"\n{row['label']} — {row['n']}/{len(examples)} examples")
        print(f"JSON parsing: {row['json_validity']:.1%}; schema compliance: {row['schema_validity']:.1%}")
        print(f"Field F1: {row['field_f1']:.3f}, 95% CI {row['f1_ci']}")
        print(f"Average latency: {row['avg_latency_s']:.2f}s")
        training = row['settings'].get('training_summary')
        if training:
            print(f"Training time: {training['training_wall_time_s'] / 60:.1f} minutes on {training['gpu']}")
            if not training.get('timing_complete', True):
                print('Recorded training time is a lower bound because an earlier runtime ended without a final timing record.')
    destination = args.run_dir / "results.json"
    write_json(destination, report)
    print(f"\nSaved {destination}; comparison complete: {comparison_complete}")


if __name__ == "__main__":
    main()
