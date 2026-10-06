# Revised project proposal

**Project:** Can Small, Fine-Tuned Language Models Match Large LLMs at Extracting Insurance Claims Data?

**Student:** Aashish Panthi

**Original approval:** September 1, 2026

**Revision:** Midterm update addressing Ning Zhang's feedback

The original approved text is preserved in [project_original.md](project_original.md). This revision clarifies data availability, independence checks, hardware, and cost accounting while retaining the approved small-versus-large extraction study.

## Purpose and research question

Insurance intake requires converting unstructured narratives into records containing claim identifiers, dates, policy details, insured objects, incident categories, and damage estimates. This project tests whether parameter-efficient adaptation of a 7-billion-parameter open-weight model improves structured extraction enough to narrow the quality gap with GPT-4o, and how that tradeoff changes schema compliance, latency, and expense.

The three conditions remain:

1. Qwen2.5-7B-Instruct without task-specific training.
2. The same model after QLoRA fine-tuning on independent synthetic claims.
3. GPT-4o through its API without task-specific training.

Success means a measured, reproducible comparison, including negative results. Fine-tuning improvement is a hypothesis, not a required outcome. GPT-4o's parameter count is not assumed because the provider does not disclose it here.

## Confirmed benchmark access and size

The [Cleanlab insurance-claims-extraction dataset](https://huggingface.co/datasets/Cleanlab/insurance-claims-extraction) is publicly accessible. Its published `train` split contains **30 rows** with `claim_text` and `ground_truth` columns. Despite the upstream split name, all 30 rows are reserved as the project's evaluation benchmark; none are used for optimizer updates or checkpoint selection.

The dataset has been downloaded, ground-truth structures parsed, and frozen as [artifacts/dataset.json](../artifacts/dataset.json). All 30 reference answers pass the shared schema. Its file SHA-256 is `a4d419f982e66a737bdc066c4702303724ceda66a747c02e414b72f42a52bd9d`. The separate canonical-content hash is recorded in [data_audit.json](../reports/qwen1000/data_audit.json). The original fallback to another domain is unnecessary for the initial experiment because benchmark access is now demonstrated.

Thirty claims support a pilot comparison but are insufficient for broad deployment claims. A larger independent evaluation set is a second-half goal. The dataset is a public benchmark; this proposal does not claim that its narratives are private insurer records or that the evaluated models never encountered it during pretraining.

## Training-data provenance and contamination controls

The completed corpus contains **1,000 training examples and 200 validation examples**. [generate_training_data.py](../scripts/generate_training_data.py) creates structured facts and renders labeled narratives with deterministic templates and seed 42. Unlike the original proposed LLM augmentation, this first corpus uses no external generation API. It does not read or paraphrase benchmark examples. The generator, counts, seed, schema, and content hashes are preserved in [training_data/manifest.json](../training_data/manifest.json).

Before training, the pipeline validates reference answers, rejects duplicate synthetic narratives, and checks normalized narrative hashes—trimmed and lowercased—across training, validation, and benchmark splits. It also rejects exact full-answer matches between either synthetic split and the benchmark. The audit records **zero train–validation narrative overlaps, zero synthetic–benchmark narrative overlaps, and zero synthetic–benchmark full-answer overlaps**. Saved training hashes match the audited splits.

These checks demonstrate absence of exact reuse under the stated normalization, not absence of semantic similarity. They cannot rule out model pretraining exposure to the public benchmark. Training and validation currently share a template family, so synthetic validation loss can overstate generalization. Subsequent corpora will be manually reviewed and should hold out narrative styles or template families. Benchmark examples will not be copied into training or used as rewrite prompts; benchmark feedback will not be used to select checkpoints. Repeated benchmark inspection will be acknowledged, and later tuning should be assessed on a fresh independent set.

## Implementation and hardware

The pipeline uses Python, Pydantic, Hugging Face Transformers, PEFT, Accelerate, and bitsandbytes. Qwen is pinned to revision `a09a35458c702b33eeacc393d103063234e8bc28`. QLoRA uses 4-bit NF4 weights, rank 16, alpha 32, dropout 0.05, learning rate 0.0001, cosine scheduling, two epochs, batch size one, and gradient accumulation eight. Loss applies only to the assistant completion, with prompt and padding masked. Gradient checkpointing and supervised-position logits reduce memory use.

The original Colab T4 approach encountered memory limits and disconnections. The completed experiment therefore used a Runpod NVIDIA RTX 4090 with 24 GB VRAM, PyTorch 2.8.0/CUDA 12.8, and BF16 compute. Training completed 250 optimizer steps and evaluated/saved every 25 steps. Lowest synthetic validation loss selected checkpoint 100. Recorded loop duration was 4,668.166 seconds; preparation through adapter export was 4,700.036 seconds. Peak allocated GPU memory was approximately 10.65 GB. These hardware and timing assumptions are preserved in [training_summary.json](../reports/qwen1000/training_summary.json).

Unsloth remains an optional optimization candidate; it was not used in the completed experiment.

## Evaluation and a common accounting basis

All conditions use the same narrative set, prompt, schema, and maximum output allowance of 1,024 tokens. GPT-4o uses temperature zero and JSON mode; Qwen uses greedy unconstrained generation. Neither uses schema-constrained decoding. These output modes are documented rather than treated as identical algorithms.

Metrics include field precision/recall/F1, per-field breakdowns, whole-output exact match, JSON parsing, schema compliance, and latency. Strings are trimmed and lowercased for field comparisons; array order matters. Report 95% example-level bootstrap intervals with 2,000 resamples and seed zero. Add paired uncertainty estimates for differences in the second half.

Use **USD per 1,000 sequential claims drawn from the same measured claim mix** as the financial basis. The 1,000-claim values are extrapolations from 30 measured requests, not measured batch throughput.

- **API expense:** Sum recorded uncached input, cached input, and completion tokens at the applicable per-token rates. For the midterm estimate, [OpenAI's standard GPT-4o rates](https://developers.openai.com/api/docs/models/gpt-4o), checked October 5, 2026, are $2.50, $1.25, and $10.00 per million tokens, respectively. Preserve the pricing date and distinguish reconstructed list-price estimates from invoices.
- **GPU inference expense:** Multiply measured serial inference seconds by the deployed GPU rate, divided by 3,600. The deployed offer was reported as $0.74/hour. Account separately for loading, setup, idle time, storage, transfers, and failed attempts when billing records become available.
- **Training expense:** Record one-time adaptation cost separately. At the stated rate, the completed preparation/training/export interval costs approximately **$0.97 in modeled compute**. It is not the complete billed project expense. For deployment volume N, add this fixed expense to inference expense, then divide by N and scale to 1,000 claims.
- **Latency scope:** API measurements include request transport and possible SDK retries; Qwen measurements include tokenization, synchronized generation, and decoding but exclude loading. Base and adapted Qwen share GPU type, dtype, quantization, and timing scope. API-versus-local timing remains an operational comparison, not a hardware-controlled model-speed claim.

The auditable estimates are approximately **$6.84/1,000 for GPT-4o, $1.81/1,000 for base Qwen, and $3.08/1,000 for adapted Qwen**, excluding adaptation amortization and the stated overheads. At N = 1,000, adding the one-time modeled adaptation expense raises the adapted estimate to about $4.05/1,000. These modeled costs do not establish total-cost savings. [cost_accounting.json](../reports/qwen1000/cost_accounting.json) preserves tokens, rates, durations, formulas, and exclusions; regenerate it with `python3 scripts/audit_experiment.py` from the repository root.

## Progress and remaining plan

The approved proposal did not contain a week-by-week schedule. By the midterm, benchmark verification, schema and evaluation implementation, both baselines, synthetic-data preparation, QLoRA training, and the three-condition comparison are complete. The observed adapted F1 is 80.67%, below base Qwen's 83.22%; schema compliance improved from 90% to 100%. Detailed interpretation is in [the midterm report](../midterm%20report.md).

The remaining planned milestones are:

| Period | Tasks | Evidence to produce |
| --- | --- | --- |
| Weeks 8–9 | Analyze base/adapted errors; review synthetic labels and narrative diversity | Error taxonomy and reviewed examples |
| Weeks 10–11 | Construct broader independent training data and stronger held-out validation; evaluate controlled changes | Dataset provenance, contamination audit, configuration comparisons |
| Weeks 12–13 | Add paired uncertainty, repeated timing, and invoice-based accounting; test a larger independent evaluation set if available | Statistical and cost/latency tables with limitations |
| Week 14 through final submission | Complete written analysis, reproducibility materials, and presentation | Final report, runnable repository, documented adapter release if permitted |

## Deliverables

Maintain the repository, frozen benchmark, independent synthetic data, raw model responses, code, tests, and experiment records. Produce a written comparison with uncertainty, explicit costs and timing scopes, and a supported explanation of observed tradeoffs. Preserve the adapter locally; public checkpoint release is a future deliverable subject to review. A live dashboard, data-size scaling study, and downstream claim classification remain optional and will not displace the core comparison.

## Response to professor feedback

| Feedback | Revision and evidence |
| --- | --- |
| Confirm benchmark access and size | Published public split and downloaded 30-row snapshot, schema validation, dataset hash, data audit |
| Specify training provenance and independence | Deterministic seed-42 fact/template generator, 1,000/200 manifest, exact overlap checks and limitations |
| Establish common local/API cost and latency basis | USD per 1,000 serial claims, measured tokens/durations, GPU rate, adaptation amortization, hardware/decoding settings, overhead and billing caveats |

The project addresses all three requested documentation gaps. Larger evaluation, semantic contamination review, paired statistics, and reconciliation with actual invoices remain research tasks rather than completed claims.
