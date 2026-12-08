# Final evaluation on 50 separately sourced synthetic claims

All three model runs completed on December 7, 2026, using the frozen dataset content SHA-256 `5d78ac9068535d41ecfbcf69183483f55405f43832fedf5a78794e5d4b3c1915`. The reference labels were source-assisted and given a separate Codex assistant review; there was **no independent human reviewer**. The results test a different synthetic source, not real insurer claims or guaranteed separation from base-model pretraining data.

| Model | Field F1 | Schema compliance | Mean seconds per claim |
| --- | ---: | ---: | ---: |
| GPT-4o | 86.10% | 100% | 2.84 |
| Base Qwen2.5-7B-Instruct | 55.40% | 96% | 7.88 |
| Revised QLoRA Qwen | 68.32% | 98% | 13.51 |

The adapted-minus-base gain is 12.92 field-F1 points, with a 10,000-resample claim-paired 95% interval of +9.61 to +16.11 points. Qwen timings are measured on the same RTX A6000 GPU class; GPT-4o timing includes API transport. The [15-narrative review](error_review.md) describes model mistakes and label/scoring ambiguities. A separate [post hoc two-label sensitivity](label_sensitivity.json) leaves the frozen primary scores unchanged.

The [modeling decision memo](modeling_decision.md) records the next controlled experiment and explains why the completed V2 adapter remains the project's reported checkpoint.

## Completed locally

- Selected 50 first-notice narratives from the pinned, Apache-2.0 [GNOTHEIA v2 dataset](https://huggingface.co/datasets/gratex/GNOTHEIA-synthetic-insurance-dataset-v2), restricted to 10 building-policy cases in each of five event categories. Selection and source SHA-256 are in `artifacts/final_eval/candidates.json`.
- Audited normalized narrative overlap and 5-word Jaccard similarity against the Cleanlab 30 and both synthetic training/validation corpora. `candidate_overlap_audit.json` has zero flags at threshold 0.8; the maximum nearest cross-corpus score is very low. Semantic and pretraining overlap cannot be ruled out.
- Created a 50-row source-assisted annotation set with literal narrative support for every non-null field. A separate check covered all 50 rows, the schema, source-text hashes, support excerpts, visible policy IDs, and category coverage. See `label_review.json` and `artifacts/final_eval/frozen/`.
- Created an annotation guide, a freeze validator, a new-set evaluator path, generic paired analysis, and cost accounting.
- Saved and verified complete raw runs at `gpt4o_results.json`, `qwen_results.json`, and `qwen_finetuned_results.json`. Regenerated [metrics](results.json), [paired analysis](paired_analysis.json), and [modeled cost](cost_accounting.json) from the saved responses.
- Ran 44 local tests successfully; four optional PyTorch-dependent tests were skipped.

## Remaining limitations and submission

An independent human label audit and evaluation on de-identified real claims are future work. The user still needs to submit the revised report, slides, and accessible video to Canvas or another permitted platform. The local V2 adapter archive is not in this Git repository.

See [the protocol](../../docs/final_protocol.md), [annotation guide](../../docs/final_annotation_guide.md), [runbook](../../docs/final_runbook.md), and [full project plan](../../final_to.md).
