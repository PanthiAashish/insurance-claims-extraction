# Final independent evaluation: frozen data, inference pending

No independent-set model results exist yet. A 50-claim synthetic reference set has been frozen at dataset content SHA-256 `5d78ac9068535d41ecfbcf69183483f55405f43832fedf5a78794e5d4b3c1915`. Labels were source-assisted and given a separate Codex assistant review; there was **no independent human reviewer**. Do not cite this folder as evidence that the three-model evaluation has been completed.

## Completed locally

- Selected 50 first-notice narratives from the pinned, Apache-2.0 [GNOTHEIA v2 dataset](https://huggingface.co/datasets/gratex/GNOTHEIA-synthetic-insurance-dataset-v2), restricted to 10 building-policy cases in each of five event categories. Selection and source SHA-256 are in `artifacts/final_eval/candidates.json`.
- Audited normalized narrative overlap and 5-word Jaccard similarity against the Cleanlab 30 and both synthetic training/validation corpora. `candidate_overlap_audit.json` has zero flags at threshold 0.8; the maximum nearest cross-corpus score is very low. Semantic and pretraining overlap cannot be ruled out.
- Created a 50-row source-assisted annotation set with literal narrative support for every non-null field. A separate check covered all 50 rows, the schema, source-text hashes, support excerpts, visible policy IDs, and category coverage. See `label_review.json` and `artifacts/final_eval/frozen/`.
- Created an annotation guide, a freeze validator, a new-set evaluator path, generic paired analysis, and cost accounting.
- Ran 43 local tests successfully; four optional PyTorch-dependent tests were skipped.

## Required before final results

1. If possible, have a human independently audit at least 10 source-assisted labels; otherwise retain and disclose the current review limit.
2. Run fresh GPT-4o, base Qwen, and adapted Qwen inference on the frozen set. The configured OpenAI API key still returned `credit_balance_exhausted` on December 5, and the old Runpod GPU pod is stopped. API credits and CUDA access are external prerequisites for those model runs.
3. Produce the paired statistics, narrative-grounded error review, and current cost accounting, then update the final report and presentation with the new results.

See [the protocol](../../docs/final_protocol.md), [annotation guide](../../docs/final_annotation_guide.md), [runbook](../../docs/final_runbook.md), and [full project plan](../../final_to.md).
