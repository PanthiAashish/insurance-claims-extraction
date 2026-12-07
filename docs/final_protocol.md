# Final independent evaluation protocol

**Status: dataset frozen before final-set model inference on December 5, 2026; all three model runs completed December 7, 2026.** The 50 reference answers were drafted with source structured fields, checked against literal evidence in each first-notice narrative, and given a separate assistant QA pass. There was no independent human label reviewer. The frozen dataset content SHA-256 is `5d78ac9068535d41ecfbcf69183483f55405f43832fedf5a78794e5d4b3c1915`. Raw outputs and regenerated scores are in `reports/final_eval/`; results from these labels must disclose their source-assisted provenance and review limit. The prespecified narrative-grounded error review is pending.

## Research question and fixed conditions

Does the existing V2 QLoRA adapter improve field-level extraction accuracy over its base Qwen2.5-7B-Instruct model on independently sourced claim narratives, and how does each compare with GPT-4o? A negative or uncertain result is valid. Use the existing adapter selected by synthetic validation loss; do not select another checkpoint using final-set results.

The three conditions are base `Qwen/Qwen2.5-7B-Instruct` at pinned revision `a09a35458c702b33eeacc393d103063234e8bc28`, the same model plus the completed V2 adapter, and `gpt-4o` through the API. Use `scripts/claims_schema.py` and its shared prompt unchanged. Qwen uses 4-bit NF4 and greedy, unconstrained decoding. GPT-4o uses temperature zero and JSON mode. All conditions permit at most 1,024 output tokens. Record actual API resolved-model ID, GPU, software versions, and run hashes. The two Qwen runs should use the same GPU class and environment.

## Dataset and labels

The source is [GNOTHEIA Synthetic Insurance Dataset v2](https://huggingface.co/datasets/gratex/GNOTHEIA-synthetic-insurance-dataset-v2), Apache 2.0, pinned to revision `deaf8028cf6de823d8edbe229202a625d58bd793`. Its card describes 2,305 synthetic English insurance claim contexts with first-notice documents and structured claim/policy fields. `scripts/prepare_external_candidates.py` restricts selection to building-policy (`PBI`) cases and deterministically selects 10 first-notice narratives from each of five source events: fire, water leakage, storm, burglary, and vandalism. Two source rows were excluded before inference for malformed or contradictory first-notice text; the selector records their IDs and reasons. Restricting to building policies reduces ambiguous mapping of many household contents to this project's insured-object schema, but narrows the population to property-building claims. The source row ID, policy product, event, and structured source fields are never shown to the evaluated models.

`scripts/draft_source_assisted_labels.py` proposed reference values from the source structure only when corresponding evidence appeared in the selected first-notice text. The category and location decisions were then reviewed against narrative excerpts. `scripts/review_source_assisted_labels.py` performed a separate 50-row check of text hashes, schema validity, every non-null evidence excerpt, visible policy identifiers, and category coverage. The reviewer is disclosed as a Codex assistant, **not an independent human**. The review summary is in `reports/final_eval/label_review.json`; each row's excerpt and decision notes are in `artifacts/final_eval/annotations_reviewed.json`. Nine general water leaks retain null incident category because the existing enum lacks one; two storms retain null location because indoor and outdoor damage coexist. This is a source-assisted synthetic reference set, not expert-annotated real claims.

Annotate only what the selected first-notice text supports under the unchanged schema. Use null for unavailable or ambiguous values, including any incident category that does not fit the existing enum. Do not force a source identifier into a format the narrative does not support. Do not use supporting documents, source structured fields, or outside knowledge to fill missing facts. Record which narrative span supports each non-null label and an explanation for ambiguous fields. Independently review at least 20% of rows if a second reviewer is available; otherwise do a separated second pass and disclose its limits. Check all dates, monetary amounts, IDs, and null decisions. Resolve disagreement before freezing.

Record provenance, annotation/review decisions, exclusions, count, source and output hashes, and freeze time. Run `scripts/audit_external_candidates.py` against both synthetic corpora and the Cleanlab 30. Review all exact and near-duplicate flags manually. The current audit uses normalized text and 5-word Jaccard at 0.8; its zero flags do not rule out paraphrases or pretraining exposure. The new set is synthetic and from a different generator; do not claim performance on real insurer data.

## Metrics and analysis

The **primary metric** is pooled field-level F1 computed by the unchanged `scripts/score_utils.py`. A correct non-null value is TP; a missing reference value predicted as non-null is FP; a reference value missed by the model is FN. A wrong non-null value, including an incorrect date or amount, contributes **one FP and one FN**. Strings are trimmed and lowercased; other values are compared exactly; insured-object array position matters. Report full-answer exact match, JSON parsing, schema compliance, and per-field precision/recall/F1 as secondary outcomes.

Calculate adapted-minus-base F1 on the same claims with a 10,000-replicate, claim-paired bootstrap and seed 43; report the percentile 95% interval. Report separate model intervals and the paired difference, but do not interpret the fraction of bootstrap samples below zero as a p-value. The 50-claim target remains a small synthetic evaluation; explain precision limits and domain shift.

Prespecify manual error review before opening outputs: at least 15 distinct narratives spanning cases helped and harmed by adaptation, shared failures, wrong dates/amounts, object errors, and schema failures. If a stratum has fewer than planned, review all available. Classify model error, reference ambiguity/error, and scoring-format penalty separately. Keep the original frozen labels and primary score if a later correction is necessary; report a transparent sensitivity score on corrected labels.

## Cost and timing

Use the same final claim mix for all models. Report measured inference time and modeled USD per 1,000 **sequential** claims. GPT-4o cost uses recorded uncached/cached input and completion tokens at dated published rates; Qwen cost uses measured GPU seconds and the documented hourly rate. Record actual invoices separately if available. One-time training, loading, idle storage, setup, failed requests, and retries must not be silently folded into a claim of measured inference cost. Compare base versus adapted Qwen timing on matching hardware; API timing includes network effects and is an operational observation.

## Run gates

1. References, assistant review, overlap decisions, and dataset freeze are complete. Seek an independent human audit if possible; report that none was available for the current score.
2. Run a small fixture through all code paths; reject any old-dataset output or adapter/training mismatch.
3. Run complete fresh responses for all three conditions on the frozen set and retain raw output and metadata.
4. Regenerate metrics and paired analysis from raw outputs, perform the prespecified error review, and publish the final report and code demo.

The existing Cleanlab 30 remain a development comparison. Do not use final-set errors to revise training, prompts, or schema and then call a second score on the same set an untouched final test.
