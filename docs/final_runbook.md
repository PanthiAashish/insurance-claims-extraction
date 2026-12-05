# Final evaluation runbook

This is the execution checklist for [the final protocol](final_protocol.md). As of December 4, 2026, the 50 external narratives are **unlabeled candidates**. No final-set model score exists yet.

## Source and annotation

Download the pinned Apache 2.0 [GNOTHEIA v2](https://huggingface.co/datasets/gratex/GNOTHEIA-synthetic-insurance-dataset-v2) parquet file. The selector requires SHA-256 `d9f14419b47923656c8a5d10e37e49977bd28d4b903f638c8ea7f2e732db7cfb` and records source revision `deaf8028cf6de823d8edbe229202a625d58bd793`.

Install `requirements-external-data.txt` for the local parquet preparation step; CUDA dependencies are only needed for Qwen inference.

```bash
curl -L --fail -o /tmp/gnotheia_v2_data.parquet \
  https://huggingface.co/datasets/gratex/GNOTHEIA-synthetic-insurance-dataset-v2/resolve/deaf8028cf6de823d8edbe229202a625d58bd793/data.parquet
python3 scripts/prepare_external_candidates.py --source /tmp/gnotheia_v2_data.parquet
PYTHONPATH=scripts python3 scripts/audit_external_candidates.py
```

The first audit selected 50 narratives, 10 per source event, with zero flags against the 30 Cleanlab examples and both training/validation corpora at a 5-word Jaccard threshold of 0.8. This is an automated screen, not a semantic-independence proof.

An unreviewed worksheet is available at `artifacts/final_eval/annotations_draft.json`; follow the [annotation guide](final_annotation_guide.md). Regenerate the worksheet only if no annotation work has started with `PYTHONPATH=scripts python3 scripts/start_external_annotations.py`. The script refuses to overwrite an existing worksheet.

`artifacts/final_eval/literal_suggestions.json` contains unreviewed regex suggestions extracted **only from the first-notice text**: 37 policy numbers and 47 self-identified reporter names across the 50 candidates. Check each against context before copying it into the worksheet. The script `scripts/suggest_literal_fields.py` regenerates this aid without calling an API.

An optional `scripts/draft_external_annotations.py` can suggest labels using `gpt-4.1-mini`; its output is explicitly unreviewed and cannot be frozen directly. On December 4, 2026, a one-row test call returned `credit_balance_exhausted` before producing a draft. The worksheet therefore contains no model-generated suggestions. Human annotation can proceed without API access.

Create a JSON annotation list with exactly one object per candidate. Each object needs `source_row_id`, schema-compliant `ground_truth`, `review_status: "approved"`, `review_method: "independent"` or `"separated_second_pass"`, `reviewer`, `reviewed_at`, and `support`. `support` maps every non-null flattened path to a literal excerpt from that candidate's narrative. Example support keys: `header.reported_by`, `policy_details.policy_number`, and `insured_objects.0.make_model`. Keep annotation notes explaining ambiguous and null choices. The reviewer must read **only the selected first-notice narrative** for reference values; structured source fields are a cross-check after annotation, never extra facts supplied to the model.

Once all labels are reviewed, freeze them. The command refuses a partial, schema-invalid, unsupported, or unapproved annotation set and refuses to overwrite an existing freeze.

```bash
PYTHONPATH=scripts python3 scripts/freeze_final_eval.py \
  --annotations artifacts/final_eval/annotations_reviewed.json \
  --output-dir artifacts/final_eval/frozen
```

Record the resulting manifest hash in `docs/final_protocol.md` before model inference. Resolve any similarity flags before freezing. A second reviewer is preferable; a separated self-review must be disclosed.

## Inference on the frozen set

Run on a Linux CUDA machine with the required packages and the existing V2 adapter. Its verified backup is `cloud_runs/qwen_v2/qwen_v2_results.tar.gz`; extracted adapter path is `qwen_v2/training/adapter`. Do not retrain or choose a checkpoint using the final evaluation set. Use a new output directory and run the two Qwen conditions on the **same GPU setup**.

```bash
python -u scripts/baseline_qwen.py \
  --dataset artifacts/final_eval/frozen/dataset.json \
  --output reports/final_eval/qwen_results.json
python -u scripts/evaluate_finetuned_qwen.py \
  --dataset artifacts/final_eval/frozen/dataset.json \
  --train training_data_v2/train.json \
  --validation training_data_v2/validation.json \
  --adapter qwen_v2/training/adapter \
  --output reports/final_eval/qwen_finetuned_results.json
```

Run the API condition with an authorized API key and the same frozen dataset. It makes billable requests; record the invoice or rate sheet used later for cost accounting.

```bash
python3 scripts/baseline_gpt4o.py --api-key-stdin \
  --dataset artifacts/final_eval/frozen/dataset.json \
  --output reports/final_eval/gpt4o_results.json
```

Each script checkpoints individual responses and rejects incompatible resumes. Preserve raw results and logs. The old `scripts/run_cloud_training.py` workflow should not be used for this task because it is designed around the original 30 claims and copies their GPT-4o responses.

## Analysis after all three runs complete

```bash
python3 scripts/run_eval.py \
  --dataset artifacts/final_eval/frozen/dataset.json \
  --run-dir reports/final_eval --include-finetuned
python3 scripts/analyze_v2_pair.py \
  --dataset artifacts/final_eval/frozen/dataset.json \
  --run-dir reports/final_eval \
  --output reports/final_eval/paired_analysis.json
```

For cost accounting, supply rates **checked at run time** rather than copying the historical October 2026 prices. Example shape:

```bash
python3 scripts/account_final_eval.py \
  --dataset artifacts/final_eval/frozen/dataset.json \
  --run-dir reports/final_eval \
  --api-input-rate INPUT_USD_PER_MILLION \
  --api-cached-rate CACHED_USD_PER_MILLION \
  --api-output-rate OUTPUT_USD_PER_MILLION \
  --api-rate-date YYYY-MM-DD \
  --gpu-hourly-rate GPU_USD_PER_HOUR \
  --gpu-rate-source 'provider offer or invoice reference'
```

The command writes modeled serial inference costs only. Report one-time training expense and actual billed costs separately. Then complete the prespecified narrative-grounded error review, final report, code video, and public evidence checks in [final_to.md](../final_to.md).
