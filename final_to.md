# Final project plan: insurance claims extraction

**Goal.** Deliver a defensible final comparison of base Qwen2.5-7B-Instruct, the existing QLoRA-adapted Qwen, and GPT-4o for extracting structured insurance-claim data. The final claim should follow the evidence, including a possible null or negative fine-tuning result. The practical grading goal is 90+, but the plan does not assume that a model improvement or a particular grade can be guaranteed.

**Scope.** This plan covers this insurance-claims repository only. Comments about a workout application or feedback-theme rankings concern other work and are excluded.

**Implementation status (December 5, 2026).** Fifty externally sourced synthetic first-notice narratives now have source-assisted, narrative-supported labels and a separate Codex assistant review. The set is frozen at content SHA-256 `5d78ac9068535d41ecfbcf69183483f55405f43832fedf5a78794e5d4b3c1915`; the overlap audit found zero flags against the original benchmark and both synthetic corpora. No independent human reviewer was available, and no new model score has been claimed. The remaining critical path is fresh inference for all three conditions, paired analysis, manual model-error review, and updating the final submission. The API account still reports no credits, and the old Runpod GPU is stopped.

## 1. Current implementation and evidence

| Component | What exists now | Final-project implication |
| --- | --- | --- |
| Dataset and contract | `artifacts/dataset.json` freezes Cleanlab's 30 synthetic claims; `scripts/claims_schema.py` defines the Pydantic schema and shared prompt. | The 30 claims are a development comparison because their errors informed the revised training data. Keep their results, but do not present them as independent confirmation. |
| Training data | `training_data/` and `training_data_v2/` each contain 1,000 training and 200 validation examples, with generators, manifests, and exact-overlap checks. V2 holds out document layouts but shares some wording. | Document provenance and limits. Audit near duplicates and label quality; exact hashes alone do not prove semantic independence. |
| Model runs | `scripts/baseline_qwen.py`, `scripts/baseline_gpt4o.py`, `scripts/train_qwen.py`, and `scripts/evaluate_finetuned_qwen.py` implement the three conditions. V2 training and both Qwen evaluations finished on an RTX 6000 Ada; the saved GPT-4o baseline was reused. | The corrected Qwen baseline is complete. A new test set needs fresh inference for **all three** conditions; previous GPT-4o outputs belong to the old 30 claims. |
| Validation and scoring | `scripts/extraction_utils.py` stores raw outputs, fingerprints runs, checks JSON/schema, and resumes matching runs. `scripts/score_utils.py` compares flattened fields; a wrong non-null value adds one FP and one FN. `scripts/run_eval.py` reports F1, intervals, exact match, schema compliance, and latency. | Preserve the primary scoring rules. Explain amount/date scoring with concrete examples. Add tests for new-dataset and error cases. |
| Existing findings | `reports/qwen_v2/` records 84.39% base-Qwen F1, 86.31% adapted-Qwen F1, and 91.91% GPT-4o F1 on the 30 claims. Paired adapted-minus-base interval: −0.26 to +4.20 percentage points. | The observed 1.92-point gain is uncertain and cannot establish generalization. The final result must use an independent set and paired uncertainty. |
| Error analysis | `reports/qwen_v2/error_review.md` lists all 30 claims and field mismatch counts, but only three cases were checked manually against source narratives in that review. | Expand narrative-grounded manual review and distinguish model errors, reference errors, and strict-format penalties. |
| Cost and presentation | `reports/qwen1000/cost_accounting.json` models USD per 1,000 serial claims using old rates and timing. Progress Report 4 names the repository URL but says much evidence is local and uncommitted. The latest published video is a short saved-output walkthrough. | Recalculate from the final run with dated rates and actual bill evidence where available. Publish the evidence and record a narrated code walkthrough. |

### Implementation blockers to resolve before the new run

1. `scripts/evaluate_finetuned_qwen.py` requires the evaluation dataset hash to equal the **original** 30-claim benchmark hash. Change this guard to verify the adapter's training provenance and the new set's separation without requiring the old hash. Keep a regression test proving a mismatched or contaminated set is rejected.
2. `scripts/run_cloud_training.py` hardcodes the old dataset paths and copies old GPT-4o responses into its run directory. Add an explicit new-evaluation workflow or run the existing model scripts with `--dataset` and fresh output paths. Never pair old responses with new claims.
3. `scripts/analyze_v2_pair.py` is fixed to 30 rows and `reports/qwen_v2/`. Generalize paired analysis to accept a dataset and run directory, and resample the same claim indices for compared models.
4. `scripts/audit_experiment.py` hardcodes the first corpus, benchmark, historical API prices, and GPU rate. Make the final audit accept recorded run inputs/rates or provide a separate final-run accounting script. Keep historical cost files unchanged.
5. The README still contains some first-run language implying the revised training experiment is pending or that the first-run decline is the current result. Align its summary with the completed V2 run and final evaluation once those results exist.

## 2. Next steps, in order

### Step 1 — Lock the final protocol and source the evaluation set

**Deliverable:** `docs/final_protocol.md` specifying the research question, model/checkpoint IDs, unchanged prompt and schema hashes, decoding settings, primary metric, paired analysis, error categories, and rules for handling ambiguous labels. State in advance that the existing adapter is fixed and that the new set will not guide checkpoint selection or revisions before its primary comparison.

**Dataset target:** At least **50 new, labeled claims** in a source separate from the Cleanlab 30 and both synthetic generators. Prefer an independently authored, publicly usable corpus that can be mapped to this schema. If available sources lack required fields, label them null rather than inventing facts. A newly generated set from the same templates would test another template sample, not broad generalization; label it honestly as such. Do not include private claim narratives without permission and appropriate de-identification.

**Exit check:** Record source/license or authoring method, actual count, claim IDs, narrative and answer files, annotation guide, provenance, freeze timestamp, and content hashes. If 50 defensible claims cannot be sourced, report the achievable count and narrow the conclusion rather than silently filling the target with template variants.

### Step 2 — Validate labels and separation before inference

**Deliverables:** A frozen dataset under `artifacts/final_eval/`, an annotation guide, and a machine-readable audit in `reports/final_eval/`.

- Run schema validation, date and amount checks, duplicate detection, and exact overlap checks against the original benchmark and both train/validation corpora.
- Add a documented near-duplicate review using text similarity plus manual inspection of flagged pairs. Save thresholds, flagged pairs, decisions, and exclusions. State that this cannot rule out model pretraining exposure.
- Have a second reviewer independently label or verify a substantial prespecified subset, ideally at least 20%, then adjudicate disagreements. If no second reviewer is available, conduct a blinded second pass and disclose that it is not independent annotation. Audit every amount/date and every ambiguous or null field for textual support.
- Freeze the final answers and audit **before opening model outputs**. Record every later correction separately, with both original and corrected scoring if a material reference error is found.

**Exit check:** At least 50 usable rows if feasible, all references schema-valid, no accepted overlap, review log complete, and dataset hash recorded in the protocol.

### Step 3 — Make the harness accept the frozen set

**Deliverable:** Small, reviewable changes to the evaluator/orchestration code and meaningful tests.

- Remove the old-benchmark-only condition in the adapted-model evaluator while retaining protection against training/evaluation overlap and adapter mismatch.
- Run the same frozen claim order, prompt, schema, and 1,024-token output allowance across all three conditions. Record the API JSON mode versus Qwen unconstrained decoding as an explicit difference.
- Use unique final-run directories. Save raw responses, metadata, resolved model version, prompt/schema/dataset hashes, token counts, finish reasons, durations, and software/hardware details. Check completion and hashes before scoring.
- Test a wrong date, wrong amount, missing value, extra value, multiple insured objects, invalid JSON, schema violation, incomplete run, and accidental reuse of old-dataset results. Do not rewrite the established 30-claim scores.

**Exit check:** A dry run on a tiny separate fixture passes, and no old response can be accepted as belonging to the final dataset.

### Step 4 — Run the three-condition independent experiment

**Deliverables:** `reports/final_eval/{gpt4o,qwen,qwen_finetuned}_results.json`, `results.json`, run logs, and a run manifest.

- Evaluate the existing base Qwen and V2 adapter on the **same CUDA GPU and software environment**, with the same Qwen inference settings. Run GPT-4o on the same claim texts through its API; capture the actual resolved model and token usage.
- Complete all rows or label the comparison incomplete. Preserve failed attempts and retries in the run record rather than dropping them from the cost story.
- Calculate pooled field precision/recall/F1, per-field results, JSON validity, schema compliance, full-answer exact match, and median/p95 latency. Use a claim-paired bootstrap interval for adapted-minus-base F1; give the interval and actual sample size, without treating a bootstrap fraction as a p-value.

**Exit check:** Three complete, hash-compatible raw-output files and a reproducible metrics table. This is the main new experimental progress missing from the previous report.

### Step 5 — Explain errors, tradeoffs, and limitations

**Deliverables:** `reports/final_eval/error_review.md`, `paired_analysis.md`, and `cost_accounting.json`.

- Review a prespecified spread of claims: cases helped by adaptation, harmed by adaptation, shared failures, schema failures, and amount/date/object errors. Aim to inspect at least 15 distinct narratives, or all failures if fewer. Quote only short, permitted excerpts and link each case to its saved row.
- Classify wrong, missed, and extra values. Explain that a wrong non-null value contributes both FP and FN to F1. Report exact object position handling and any sensitivity analysis separately from the unchanged primary scorer.
- Compute USD per 1,000 **sequential claims of this same measured mix** for each inference condition. Date the API token prices and GPU hourly rate; show token counts, measured GPU seconds, formulas, and exclusions. Keep one-time training cost separate and show an amortized example. Reconcile with actual invoices if available; otherwise label estimates clearly.
- Compare Qwen latency on the same GPU directly. Describe API latency as end-to-end hosted request time and Qwen latency as local generation time; do not call it a controlled model-speed comparison. Repeat a small timing subset if practical, logging warm-up and measurement scope.

**Exit check:** The final interpretation distinguishes an observed difference from a demonstrated generalizable effect and states whether the quality, latency, and cost tradeoff favors adaptation for this task.

### Step 6 — Final report, repository, and video

**Deliverables:** Final written report, reproducibility instructions, published repository evidence, and a narrated demonstration video.

- Report dataset access/count, provenance, annotation and contamination checks; the three conditions and their settings; training examples and review; primary and paired metrics; manual errors; costs/latency; limitations; and a clear conclusion. Show a status table for every deliverable promised in Progress Report 4, with direct artifact links.
- Include the repository URL: `https://github.com/PanthiAashish/insurance-claims-extraction`. Check that all cited lightweight code, data permitted for release, reports, and run outputs are committed and visible there. Keep large adapters or restricted data behind a documented, stable access method; do not claim public reproducibility from local-only files.
- Record a 5–8 minute code-on-screen walkthrough: raw claim and reference; `claims_schema.py`; data generation/provenance; `train_qwen.py` completion-only QLoRA and checkpoint selection; `baseline_qwen.py`/`evaluate_finetuned_qwen.py`; `validate_output` and `score_example`; one incorrect date or amount scored as FP+FN; final results and paired interval; repository URL. State clearly when showing saved inference rather than a live GPU run.
- Run the repository's unit suite and regenerate final metrics from saved raw outputs before submission. Verify every report number and link against the published artifacts.

**Exit check:** A grader can follow one claim from text to model output to validation to field score, reproduce the aggregate table without a GPU, and see exactly which claims support the final conclusion.

## 3. Schedule and priorities

These are relative work blocks; assign calendar dates once the final submission deadline is known.

| Block | Primary outcome | Gate before moving on |
| --- | --- | --- |
| 1: immediately | Protocol and independent-source decision | Source is usable, labeling rules are written, and the set will not reuse training templates. |
| 2: next | 50-claim target, labels, review, overlap audit, freeze | Dataset and references pass validation; provenance and hashes are saved. |
| 3: next | Harness changes, focused tests, fixture dry run | New dataset can be evaluated safely; old outputs cannot be mixed in. |
| 4: next | Complete three-model run and saved outputs | All conditions have complete, matching run metadata. |
| 5: next | Paired statistics, manual errors, cost and latency | Every headline number is recomputed from saved evidence. |
| 6: final | Report, code demo, repository publication | Links work, promised deliverables are accounted for, and claims match the evidence. |

**Priority if time is constrained:** Protect Blocks 1–4 and a concise analysis in Block 5. An additional fine-tuning configuration is lower priority than the independent test. If time remains after the primary analysis, run one predeclared, focused training ablation selected using training/validation data only; identify its hypothesis and keep its test evaluation separate from the fixed two-Qwen primary comparison. Do not use final-set errors to tune and then present the same set as untouched confirmation.

## 4. What a strong final conclusion looks like

Answer four questions with the saved evidence: (1) How accurately does each model extract supported facts on new claims? (2) Is the adapted Qwen improvement over base Qwen large and precise enough to be credible? (3) Which fields improve or regress, and why do the narratives support that judgment? (4) What quality, latency, and cost tradeoff follows under the documented deployment assumptions? A carefully supported negative result meets the research objective better than an unsupported claim that fine-tuning succeeded.
