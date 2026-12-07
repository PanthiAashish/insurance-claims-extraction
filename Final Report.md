# Final Report: Insurance Claims Extraction with Small and Large Language Models

**Student:** Aashish Panthi  
**Instructor:** Ning Zhang  
**Repository:** https://github.com/PanthiAashish/insurance-claims-extraction  

## Abstract

I studied whether task-specific fine-tuning helps a 7-billion-parameter language model extract structured facts from insurance claim narratives. I built a shared schema and evaluator, two synthetic training corpora, and two QLoRA adapters. On the original 30-claim development benchmark, the revised adapter gained 1.92 field-F1 points over base Qwen, with a paired 95% interval of −0.26 to +4.20 points. I then froze 50 first-notice narratives from a separate synthetic source and ran fresh GPT-4o, base Qwen, and revised-adapter Qwen responses. On that set, field F1 was 86.10%, 55.40%, and 68.32%, respectively. The adapter gained 12.92 points over base Qwen; its claim-paired 95% interval was +9.61 to +16.11 points. It remained below GPT-4o and took longer per claim than base Qwen. The 50 references were source-assisted and assistant-reviewed, without an independent human reviewer, so this is evidence on a different synthetic source rather than proof of real-claim performance.

## 1. Initial plan

My [approved proposal](docs/project_original.md) asked whether parameter-efficient fine-tuning could narrow the accuracy gap between a small open-weight model and a larger API model on insurance-claim extraction. I planned three conditions on the same evaluation claims: base Qwen2.5-7B-Instruct, the same model after LoRA or QLoRA training, and GPT-4o without task-specific training. I intended to compare extraction accuracy, JSON validity, latency, and cost. I also planned a public code repository and a shareable trained checkpoint. If time allowed, I proposed a data-size study, a live comparison demo, or downstream claim classification.

The original plan assumed I could obtain a public claims benchmark, generate separate training examples, and train on Colab. Those assumptions required verification. The [revised proposal](docs/project.md) documented the benchmark's actual size, the training-data source and separation checks, and a common basis for estimating API and GPU costs. I kept the same three-condition research question throughout the semester.

## 2. What I built

### Benchmark, schema, and extraction contract

I downloaded the public [Cleanlab insurance-claims-extraction dataset](https://huggingface.co/datasets/Cleanlab/insurance-claims-extraction). It contains 30 synthetic narratives with nested reference answers. I froze those rows in [artifacts/dataset.json](artifacts/dataset.json) and validated every reference against a shared Pydantic schema. The upstream split is called `train`, but I reserved all 30 rows for project evaluation and did not use them for optimizer updates or checkpoint selection.

The schema and prompt in [scripts/claims_schema.py](scripts/claims_schema.py) define claim headers, policy details, insured objects, and incident details. The prompt tells each model to use null for missing or ambiguous facts, preserve object order, format dates as `YYYY-MM-DD`, and avoid invented identifiers or amounts. All three conditions received the same claim text and schema. Reference answers were used only by the evaluator.

### Baselines and scoring

The GPT-4o baseline uses temperature zero and JSON mode. Base Qwen uses a pinned Qwen2.5-7B-Instruct revision, 4-bit NF4 quantization, and greedy generation. Both receive a 1,024-token output allowance. JSON mode and unconstrained generation are different output settings, so the comparison measures the complete deployed conditions rather than isolating model weights alone.

The runner in [scripts/extraction_utils.py](scripts/extraction_utils.py) stores each raw response, timing and token information, dataset and prompt hashes, model settings, and validation results. It can resume an interrupted run only when the dataset, settings, and source fingerprints match. The evaluator in [scripts/run_eval.py](scripts/run_eval.py) re-parses raw responses and reports field precision, recall, F1, JSON parsing, schema compliance, full-answer exact match, and latency.

The field scorer in [scripts/score_utils.py](scripts/score_utils.py) flattens nested answers into field paths. A correct non-null value is a true positive. An omitted value is a false negative, and an extra value is a false positive. A **wrong non-null date, amount, category, or text value counts as one false positive and one false negative**. Matching nulls are true negatives. Strings are trimmed and lowercased before comparison; insured-object array order matters. I retained this rule across experiments so the scores are directly comparable within each run.

### Synthetic data and two QLoRA experiments

The first training corpus contained 1,000 generated claims and 200 validation claims. A deterministic, fact-first generator created a structured answer and rendered a short narrative from it. The generator did not call an external model or read benchmark narratives. I recorded the seed, code and data hashes, schema checks, and zero exact normalized narrative or full-answer overlaps with the benchmark. Exact matching does not rule out semantic similarity.

I trained Qwen using 4-bit QLoRA with rank 16, alpha 32, dropout 0.05, learning rate 0.0001, two epochs, and an effective batch size of eight. Only assistant completion tokens contributed to loss. Colab T4 memory limits and disconnections disrupted early attempts. I added memory-saving and recovery measures, then completed the first training run on a Runpod RTX 4090. Its checkpoint was selected by synthetic validation loss. The completed run and its raw outputs are recorded in [reports/qwen1000](reports/qwen1000/README.md).

The first adapted model improved schema compliance from 90% to 100% but reduced observed field F1 from 83.22% for base Qwen to 80.67%. An error review showed many more omitted values from the adapter. The first corpus used repetitive, explicit statements and the validation split shared the same template family. These findings motivated a second, broader corpus; they did not prove a single cause for the decline.

The second corpus also contained 1,000 training and 200 validation claims. It varied document layouts, date expressions, reporter versus policyholder identity, missing fields, multiple objects, and damage estimates. Validation held out document layouts, although some fact sentences and vocabulary remained shared. Automated checks covered regeneration, schema validity, dates, and exact overlap. I manually reviewed eight narrative/answer pairs across the layouts; that limited sample did not establish that all synthetic labels were realistic or semantically correct. The data and checks are documented in [training_data_v2](training_data_v2/README.md).

I completed the second two-epoch, 250-step QLoRA run on an RTX 6000 Ada. Checkpoint 75 was chosen by synthetic validation loss. The training loop took 93.8 minutes. I reran both base and adapted Qwen on that same GPU with the shared prompt and scorer; the previously saved GPT-4o outputs were reused for the same 30 claims. The completed archive was downloaded and checksum-verified. Settings and results are in [reports/qwen_v2](reports/qwen_v2/README.md).

## 3. Results and interpretation

### Final 50-claim evaluation

I selected 50 building-policy first-notice narratives from the public [GNOTHEIA v2 synthetic dataset](https://huggingface.co/datasets/gratex/GNOTHEIA-synthetic-insurance-dataset-v2), ten from each of five source events. I excluded two malformed or contradictory notices before inference. Their source-assisted reference answers were checked against literal narrative excerpts and then reviewed by a separate Codex assistant pass. No independent human label reviewer was available. The set was frozen at content SHA-256 `5d78ac9068535d41ecfbcf69183483f55405f43832fedf5a78794e5d4b3c1915` before any final-set model outputs. An overlap audit found no exact or flagged near-duplicate matches against my fine-tuning files or the original 30 claims; this says nothing about inaccessible base-model pretraining corpora. The [protocol](docs/final_protocol.md), [label review](reports/final_eval/label_review.json), and [raw outputs](reports/final_eval/results.json) preserve the decisions and results.

| Condition | Claims | Field F1 | 95% bootstrap interval | Schema compliance | Mean latency per claim |
| --- | ---: | ---: | --- | ---: | ---: |
| GPT-4o, zero-shot | 50 | 86.10% | 83.74–88.37% | 100% | 2.84 s |
| Base Qwen2.5-7B-Instruct | 50 | 55.40% | 52.01–58.79% | 96% | 7.88 s |
| QLoRA Qwen, revised corpus | 50 | 68.32% | 65.66–70.76% | 98% | 13.51 s |

The revised adapter exceeded base Qwen by **12.92 field-F1 points**. A 10,000-resample, claim-paired bootstrap gave a 95% interval of **+9.61 to +16.11 points**. That interval excludes zero for this frozen synthetic set. GPT-4o still led adapted Qwen by 17.78 points. Full-answer exact match was 4% for GPT-4o and zero for both Qwen conditions. The two Qwen runs used the same RTX A6000 GPU class and software versions. The adapter took about 1.71 times as long per claim. GPT-4o's API timing includes transport; it is not a controlled hardware speed comparison.

The [15-narrative error review](reports/final_eval/error_review.md) found a recurring difference: base Qwen invented more IDs, dates, amounts, property values, and policy details. The adapted model reduced extra non-null field mismatches from 326 to 241 and wrong-value mismatches from 57 to 21, but still invented some values and sometimes omitted a supported `flat` or `house` descriptor. One adapted response used `fire`, outside the incident-type enum; two base responses used `residential_property`, outside the location enum. Several source notices describe water leaks that do not fit the available category list, so a plausible `burst_pipe_flood` prediction is penalized against a frozen null reference. Two notices explicitly identify the named narrator as policyholder even though the frozen name field is null. I kept the primary scores unchanged and ran a separate [post hoc two-label sensitivity check](reports/final_eval/label_sensitivity.json): the adapted-minus-base gain was 12.93 points with the same rounded +9.61 to +16.11 interval. Other category and object-representation questions remain.

At [dated public token rates](https://developers.openai.com/api/docs/models/gpt-4o) of $2.50 per million uncached input tokens, $1.25 cached input, and $10 output, the recorded 137,330 prompt tokens (86,912 cached) and 11,245 completion tokens imply about **$0.35** for 50 successful GPT-4o responses. Using the [Runpod RTX A6000 GPU rate](https://www.runpod.io/articles/guides/ai-server-cost) of $0.69 per hour and measured generation time, the same-workload model is about **$0.08** for base Qwen and **$0.13** for adapted Qwen. The corresponding serial extrapolations are $6.94, $1.51, and $2.59 per 1,000 claims. These are [modeled inference costs](reports/final_eval/cost_accounting.json), not bills; GPU loading, idle time, storage, failed requests, and adapter training are separate. The estimates make the accuracy, latency, and operating-cost tradeoff concrete without implying that the GPU pod's actual spend was only its generation time.

### Earlier 30-claim development comparison

The table below is the **second experiment's comparison on the original 30 claims**. Its Qwen values were measured on the same GPU and should be compared with each other. The first experiment used a different GPU and training corpus, so its adapted-model score cannot be treated as a controlled data-only ablation.

| Condition | Claims | Field F1 | 95% bootstrap interval | Schema compliance | Mean latency per claim |
| --- | ---: | ---: | --- | ---: | ---: |
| GPT-4o, zero-shot | 30 | 91.91% | 88.87–94.28% | 100% | 3.95 s |
| Base Qwen2.5-7B-Instruct | 30 | 84.39% | 81.10–87.36% | 90% | 7.74 s |
| QLoRA Qwen, revised corpus | 30 | 86.31% | 82.77–89.54% | 96.67% | 13.20 s |

The revised adapter's field F1 exceeded base Qwen by 1.92 percentage points. A claim-paired bootstrap with 10,000 resamples gave a 95% interval of **−0.26 to +4.20 points** for that difference. Because the interval includes zero, the 30 claims do not establish a reliable improvement. The adapted model was also about 1.71 times slower than base Qwen on the same GPU. GPT-4o had the highest observed field F1. Its API request timing includes network effects, so the GPT-4o and GPU latencies are operational measurements, not a controlled hardware speed test.

I revalidated every saved Qwen response and tabulated wrong, missed, and extra values for each of the 30 claims in the [claim-level error review](reports/qwen_v2/error_review.md). Base Qwen had 98 field mismatches; the adapted model had 81. Object-ID mismatches fell from 16 to 8, and incident-location-type mismatches fell from 15 to 7. Object make/model mismatches increased from 11 to 18. Base Qwen exactly matched three complete references, while the adapted model matched none. Thus, a higher pooled field F1 coexisted with worse full-answer exact match. I manually checked three diagnostic claims against their narratives; this was not a complete reference audit.

One example shows why the aggregate score needs field-level inspection. Claim 2's narrative calls the insured building a townhouse. The reference and base Qwen contain `townhouse` in `insured_objects.0.make_model`; the adapted model leaves it blank. The scorer records one missed value and one false negative for that field. Other claim errors include unsupported IDs and location categories. The saved raw outputs and review make these judgments inspectable.

The [first experiment's cost model](reports/qwen1000/cost_accounting.json) puts API and GPU inference on a modeled USD-per-1,000-sequential-claims basis using recorded token counts, response times, and a stated GPU rate. It estimates $6.84 for GPT-4o, $1.81 for base Qwen, and $3.08 for adapted Qwen on the original workload, excluding loading, idle time, storage, failed requests, and other overhead. The one-time training estimate was about $0.97 at that run's stated hourly rate. These are **modeled costs, not verified bills**. The later RTX 6000 Ada run showed an approximate $2 decrease in the Runpod balance when checked, but that observation is not a reconciled invoice and should not be substituted into the earlier per-claim model.

## 4. What changed from the original plan

| Original intention | Semester outcome |
| --- | --- |
| Compare base Qwen, adapted Qwen, and GPT-4o on a shared benchmark | Completed twice on the original 30 claims and then on a frozen 50-claim set from a separate synthetic source. Both Qwen conditions used matching GPU setups within each comparison. |
| Generate separate task-specific training examples | Completed two deterministic 1,000/200 synthetic corpora with manifests and exact separation checks. LLM-based augmentation was not needed. |
| Fine-tune on Colab | Full runs moved to Runpod after T4 memory and connection problems. Two QLoRA adapters were trained. |
| Measure accuracy, structured output, latency, and cost | Completed saved-response scoring, schema checks, paired uncertainty, and a same-workload modeled cost basis for the final 50 claims. Invoice reconciliation remains incomplete. |
| Publish code and share a checkpoint | The repository and reproducibility materials exist. The large V2 adapter remains in a verified local archive; a public checkpoint release was not completed. |
| Add scaling or downstream features if time allowed | Not completed; the core comparison and error analysis took priority. |

Near the end of the semester, I also identified the [GNOTHEIA synthetic claims source](https://huggingface.co/datasets/gratex/GNOTHEIA-synthetic-insurance-dataset-v2), selected 50 building-policy first-notice narratives, and ran an automated exact/near-overlap screen against the existing corpora. I created source-assisted reference answers with quoted support from each notice, performed a separate assistant review of all 50 rows, and froze the set before new model inference. There was no independent human label reviewer. I completed the three-model comparison on this set, regenerated scores from saved raw responses, and reviewed 15 narratives for errors and scoring ambiguities. The [final evaluation protocol](docs/final_protocol.md) records the provenance and review limit.

## 5. Limitations

The Cleanlab benchmark has only 30 claims. I examined its errors while designing the revised training corpus, so its 30-claim score is a development comparison rather than an untouched test. The later 50 claims came from a different synthetic generator and were frozen before final inference, but they are still synthetic building-policy notices, not real insurer claims. The references were assembled with source-structured suggestions and reviewed by an assistant without an independent human audit. The two explicit policyholder-name omissions and narrow water-leak category show why that matters. The second synthetic validation set holds out layouts but shares some wording with training; its low loss is not proof of real-world performance. Exact overlap checks cannot rule out paraphrases or exposure during base-model pretraining.

The revised experiment changes several properties of the data together, and the first and second training runs used different GPUs. I therefore cannot identify which data feature caused the observed improvement. I reviewed 15 of the 50 final narratives in detail, leaving other cases without manual adjudication. The strict scorer can penalize harmless wording differences and treats one building as a single insured object even when a response lists damaged components separately. I retained the frozen labels and reported a separate, narrow sensitivity analysis instead of changing the primary score after seeing outputs. API JSON mode and Qwen's unconstrained decoding differ, so this is a comparison of complete evaluation conditions. Costs omit real deployment overhead, and GPU timing was not repeated across multiple runs.

## 6. Future work

The first priority is an independent human audit of the 50 source-assisted references, especially policyholder names, mixed indoor/outdoor locations, water-leak categories, and whether one building should be represented as one insured object. A larger, genuinely de-identified real-claim set, annotated under a fixed guide, would test whether the gain carries beyond synthetic notices. Any reference corrections made after the present runs should be reported as secondary sensitivity analyses alongside the original frozen score. Additional model tuning should use separate development data; this 50-claim set has already been inspected and cannot be reused as an untouched test.

A second priority is a focused experiment on the increased object make/model errors. I would change one data feature at a time, review training labels more broadly, and compare checkpoints using held-out validation styles. Repeated inference timing and actual provider invoices would improve the latency and cost account. Public release of the verified adapter, with setup instructions and checksums, would make independent reproduction easier. Data-size scaling and a live dashboard remain optional extensions after the extraction study is complete.

## Conclusion

The semester produced a working and auditable pipeline for structured insurance-claim extraction, two QLoRA experiments, and a fresh three-model evaluation on 50 separately sourced synthetic notices. The revised adapter's gain over base Qwen was small and uncertain on the 30-claim development benchmark but larger on the frozen 50 claims: 68.32% versus 55.40% field F1, with a paired interval of +9.61 to +16.11 points. GPT-4o remained more accurate at 86.10%, and adapted Qwen was slower than base Qwen. The result supports an improvement on this new synthetic source, subject to source-assisted label and schema limits; it does not establish parity with GPT-4o or performance on real insurer claims.

## Reproducibility and evidence

The repository contains the shared schema and scorer, generators, training code, saved raw outputs, evaluation reports, paired analysis, and tests. From the repository root, `python3 scripts/run_eval.py --dataset artifacts/final_eval/frozen/dataset.json --run-dir reports/final_eval --include-finetuned` regenerates the final scores without API or GPU calls; `python3 scripts/analyze_v2_pair.py --dataset artifacts/final_eval/frozen/dataset.json --run-dir reports/final_eval` regenerates the paired interval. The sensitivity script reproduces the two-label alternate score without modifying the frozen references. The complete V2 adapter and logs remain in a checksum-verified local archive. The raw final-set JSON files are local submission evidence until their repository publication is verified.
