# Final Report: Insurance Claims Extraction with Small and Large Language Models

**Student:** Aashish Panthi  
**Instructor:** Ning Zhang  
**Repository:** https://github.com/PanthiAashish/insurance-claims-extraction  

## Abstract

I studied whether task-specific fine-tuning helps a 7-billion-parameter language model extract structured facts from insurance claim narratives. I compared Qwen2.5-7B-Instruct before and after QLoRA adaptation with GPT-4o on a fixed set of 30 synthetic claims. I built the schema, evaluation harness, synthetic-data generators, training workflow, and reproducible result records. The first adapter reduced Qwen field F1 from 83.22% to 80.67%. A revised synthetic corpus produced a second adapter that scored 86.31% against a same-run base-Qwen score of 84.39%. GPT-4o scored 91.91%. The revised adapter's observed 1.92-point gain had a paired 95% bootstrap interval of −0.26 to +4.20 points. The interval and the benchmark's role in data design prevent a claim that fine-tuning reliably generalizes. The project therefore produced a working comparison pipeline and a measured tradeoff, rather than evidence that small-model adaptation matched GPT-4o.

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
| Compare base Qwen, adapted Qwen, and GPT-4o on a shared benchmark | Completed twice on the fixed 30-claim benchmark; the second run used same-GPU Qwen conditions. |
| Generate separate task-specific training examples | Completed two deterministic 1,000/200 synthetic corpora with manifests and exact separation checks. LLM-based augmentation was not needed. |
| Fine-tune on Colab | Full runs moved to Runpod after T4 memory and connection problems. Two QLoRA adapters were trained. |
| Measure accuracy, structured output, latency, and cost | Completed saved-response scoring, schema checks, paired uncertainty for the second run, and a modeled cost basis. Invoice reconciliation remains incomplete. |
| Publish code and share a checkpoint | The repository and reproducibility materials exist. The large V2 adapter remains in a verified local archive; a public checkpoint release was not completed. |
| Add scaling or downstream features if time allowed | Not completed; the core comparison and error analysis took priority. |

Near the end of the semester, I also identified an external [GNOTHEIA synthetic claims source](https://huggingface.co/datasets/gratex/GNOTHEIA-synthetic-insurance-dataset-v2), selected 50 building-policy first-notice narratives, and ran an automated exact/near-overlap screen against the existing corpora. I then created source-assisted reference answers with quoted support from each notice, performed a separate assistant review of all 50 rows, and froze the set before new model inference. There was no independent human label reviewer. The 50 claims have **not yet been scored**, so they do not establish independent generalization. The [final evaluation protocol](docs/final_protocol.md) records the provenance, review limit, and planned test.

## 5. Limitations

The Cleanlab benchmark has only 30 claims. I examined its errors while designing the revised training corpus, so the final reported 30-claim score is a development comparison rather than an untouched test. The second synthetic validation set holds out layouts but shares some wording with training; its low loss is not proof of performance on independently written or real claims. Exact overlap checks cannot rule out paraphrases or prior public-benchmark exposure during base-model pretraining.

The revised experiment changes several properties of the data together, and the first and second training runs used different GPUs. I therefore cannot identify which data feature caused the observed improvement. Only three second-run error cases were manually checked against their source narratives. The strict scorer can penalize harmless formatting differences, and at least one reference detail in the older benchmark review was questionable. I kept the original rules and documented concerns rather than adjusting labels after seeing results. API JSON mode and Qwen's unconstrained decoding also differ. Costs exclude several real deployment expenses, and the GPU timing comparison was not repeated across multiple runs.

## 6. Future work

The first priority is to evaluate the frozen external set. Its 50 narratives have source-assisted, text-supported labels and a separate assistant review, but an independent human audit would strengthen confidence in them. They are from a separate synthetic generator, which tests a different writing style but still does not establish performance on real insurer data. I would run fresh GPT-4o, base Qwen, and the existing adapter on exactly those claims and report a new paired interval. Additional model tuning should use separate development data so the new set remains a valid test.

A second priority is a focused experiment on the increased object make/model errors. I would change one data feature at a time, review training labels more broadly, and compare checkpoints using held-out validation styles. Repeated inference timing and actual provider invoices would improve the latency and cost account. Public release of the verified adapter, with setup instructions and checksums, would make independent reproduction easier. Data-size scaling and a live dashboard remain optional extensions after the extraction study is complete.

## Conclusion

The semester produced a working and auditable pipeline for structured insurance-claim extraction and two completed QLoRA experiments. The revised adapter improved observed field F1 and schema compliance over same-run base Qwen, but the measured gain was small and uncertain, the adapted model was slower, and GPT-4o remained more accurate on the 30-claim benchmark. The result answers the original question cautiously: this synthetic-data fine-tuning narrowed the observed gap on the development set, but the project has not shown that a small adapted model matches GPT-4o or that its gain generalizes to new claims.

## Reproducibility and evidence

The repository contains the shared schema and scorer, generators, training code, saved raw outputs, evaluation reports, paired analysis, and tests. From the repository root, `python3 scripts/demo_saved_results.py` rescored the saved second-run responses without API or GPU calls, and `python3 scripts/analyze_v2_pair.py` regenerated the paired interval. The local test suite passed 43 tests with four optional PyTorch numerical tests skipped. The complete V2 adapter and logs are retained in a checksum-verified local archive; the lightweight JSON evidence is in `reports/qwen_v2/`.
