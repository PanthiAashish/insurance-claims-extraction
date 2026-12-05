# Final independent evaluation: preparation status

No independent-set model results exist yet. The selected external claims are **unlabeled annotation candidates**, and the freeze gate rejects the current draft worksheet. Do not cite this folder as evidence that a 50-claim evaluation has been completed.

## Completed locally

- Selected 50 first-notice narratives from the pinned, Apache-2.0 [GNOTHEIA v2 dataset](https://huggingface.co/datasets/gratex/GNOTHEIA-synthetic-insurance-dataset-v2), restricted to 10 building-policy cases in each of five event categories. Selection and source SHA-256 are in `artifacts/final_eval/candidates.json`.
- Audited normalized narrative overlap and 5-word Jaccard similarity against the Cleanlab 30 and both synthetic training/validation corpora. `candidate_overlap_audit.json` has zero flags at threshold 0.8; the maximum nearest cross-corpus score is very low. Semantic and pretraining overlap cannot be ruled out.
- Created a 50-row annotation worksheet, an annotation guide, a freeze validator, a new-set evaluator path, generic paired analysis, cost accounting, and a video storyboard.
- Ran 43 local tests successfully; four optional PyTorch-dependent tests were skipped.

## Required before final results

1. Label all 50 narratives from their first-notice text, attach support quotes, and review the references. Use a second reviewer for at least 10 if available; otherwise disclose a separated self-review.
2. Freeze and hash the reviewed dataset. Resolve any overlap or label-quality flags.
3. Run fresh GPT-4o, base Qwen, and adapted Qwen inference on that exact dataset. The configured OpenAI API key returned `credit_balance_exhausted` during a one-row drafting test, and the local Mac has no supported CUDA inference path. API credits and a CUDA machine are external prerequisites for those model runs.
4. Produce the paired statistics, narrative-grounded error review, current cost accounting, final report, and code demonstration. Publish the referenced artifacts before using the repository URL as submission evidence.

See [the protocol](../../docs/final_protocol.md), [annotation guide](../../docs/final_annotation_guide.md), [runbook](../../docs/final_runbook.md), and [full project plan](../../final_to.md).
