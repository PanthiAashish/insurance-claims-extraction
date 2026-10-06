# Midterm Report: Insurance Claims Extraction with Small and Large Language Models

**Student:** Aashish Panthi

**Instructor:** Ning Zhang

**Reporting period:** Weeks 1–7

**Original proposal approval:** September 1, 2026

**Repository:** [PanthiAashish/insurance-claims-extraction](https://github.com/PanthiAashish/insurance-claims-extraction)

This report describes the work currently evidenced by the local repository and completed experiment. It is organized by project milestones rather than assigning unverified dates to individual weeks. The approved proposal did not specify a weekly timeline. The GitHub link identifies the configured repository; this report does not imply that all current local changes or large model files have been published there.

## 1. Project Overview

**Project title:** Can Small, Fine-Tuned Language Models Match Large LLMs at Extracting Insurance Claims Data?

Insurance intake requires extracting identifiers, dates, policy details, insured objects, incident categories, and damage estimates from unstructured claim narratives. The purpose of this study is to compare a small open-weight model, the same model after domain adaptation, and a large hosted API model on the same structured-output task.

The three conditions are Qwen2.5-7B-Instruct without fine-tuning, Qwen2.5-7B-Instruct with a QLoRA adapter, and GPT-4o through its API. The objectives are to measure field accuracy, schema compliance, latency, and cost; determine whether adaptation narrows the observed extraction-quality gap; and make the comparison auditable through saved responses and reproducible evaluation.

The expected final product is an experimental report and repository containing the extraction pipeline, independent training data, evaluation harness, reproducibility records, and trained adapter. A positive fine-tuning result is not assumed. A documented negative result still answers the research question for the tested configuration.

## 2. Work Completed: Weeks 1–7

### Benchmark verification and schema design

I confirmed access to the public [Cleanlab insurance claims extraction benchmark](https://huggingface.co/datasets/Cleanlab/insurance-claims-extraction). Its published `train` split contains **30 rows**, with `claim_text` and `ground_truth` columns. I reserved the entire split for evaluation despite its upstream name, parsed the reference answers, and froze the local snapshot in `artifacts/dataset.json`. All 30 reference answers pass the project's shared Pydantic schema.

I implemented a shared extraction prompt and schema for all three models. Validation checks required fields, JSON types, allowed categories, dates, extra keys, duplicate keys, and nonfinite numeric values. JSON parsing is measured separately from schema compliance so syntactically valid but incorrectly structured outputs are not counted as fully valid.

### Baseline implementation and evaluation

I implemented a GPT-4o API runner and a CUDA Qwen runner in Python. The API runner uses temperature zero and JSON mode. Qwen uses a pinned Hugging Face model revision, 4-bit NF4 quantization, greedy generation, and a 1,024-token output cap. Both runners pass only the narrative to the extraction model and save raw responses after each claim.

The evaluation harness computes field precision, recall, F1, whole-output exact match, parsing rate, schema compliance, per-field breakdowns, and latency summaries. It includes seeded example-level bootstrap confidence intervals with 2,000 resamples. Runs record prompt, schema, and dataset fingerprints and available source/environment information. Resume checks reject incompatible runs rather than silently combining results.

The completed GPT-4o responses were reused for the final experiment. Base Qwen was rerun on the same RTX 4090 as the adapted model, making the local baseline-to-adapter latency comparison more consistent than comparing a previous T4 run with a new GPU run.

### Independent synthetic training data

I implemented a fact-first deterministic generator that produces structured labels and renders narratives from templates. This first dataset uses **1,000 training examples and 200 validation examples**, seed 42, and no external generation API. The generator does not read benchmark narratives or reference answers. Counts, generator checksum, and data hashes are retained in the generation manifest.

Before training, I checked schema validity, duplicate narratives, normalized narrative overlap across splits, and exact full-answer overlap with the benchmark. A reproducible audit confirms zero train–validation narrative overlaps and zero synthetic–benchmark narrative or full-answer overlaps. The audit also verifies that the saved training record used the audited data hashes.

The data are suitable for a first experiment, but training and validation share a template family. This limitation is recorded rather than interpreting low validation loss as evidence of realistic narrative generalization.

### QLoRA training and recovery

I implemented completion-only QLoRA training using Transformers, PEFT, Accelerate, and bitsandbytes. The configuration uses LoRA rank 16, alpha 32, dropout 0.05, learning rate 0.0001, two epochs, batch size one, and eight-step gradient accumulation. Prompt and padding tokens are masked from loss. Gradient checkpointing and supervised-position logits reduce memory use while retaining prompt context.

After Colab memory errors and runtime interruptions, I moved the completed experiment to a Runpod RTX 4090 with 24 GB VRAM, PyTorch 2.8.0, CUDA 12.8, and BF16 compute. A five-step pilot completed successfully before the full run. I used `tmux` to maintain a server-side session independent of browser disconnection.

The full run completed **250 optimizer steps**, with validation and checkpoint saving every 25 steps. The adapter from **checkpoint 100** was selected by the lowest synthetic validation loss. The evaluation benchmark was not used for checkpoint selection. The training loop, including validation and saving, took **77.8 minutes**; preparation through final export took **78.3 minutes**. The completed adapter was downloaded and verified against its recorded checksums.

### Final comparison, testing, and organization

I evaluated the selected adapter on all 30 benchmark claims and produced a complete three-model comparison. I organized canonical code in `scripts/`, Colab notebooks in `notebooks/`, documentation in `docs/`, and portable experiment evidence in `reports/qwen1000/`. Full adapters, checkpoints, and logs are retained locally in `cloud_runs/qwen1000/`; ZIP backups are preserved under `generated/downloads/runpod/`.

The existing suite contains 31 checks. In the default local environment, 27 passed and four numerical tests were skipped because PyTorch was unavailable. The four numerical tests were then run in a separate PyTorch/Transformers environment and all passed, covering completion-loss and gradient equivalence. Package hashes, generated notebook syntax, cloud execution paths, and exact reproduction of the reported F1, confidence intervals, schema rates, and latency metrics were also verified.

## 3. Evidence of Progress

### Completed experimental results

| Model | Claims evaluated | Field F1 | 95% bootstrap interval | JSON parsing | Schema compliance | Mean latency |
| --- | ---: | ---: | --- | ---: | ---: | ---: |
| GPT-4o, zero-shot | 30/30 | 91.91% | 88.87–94.28% | 100% | 100% | 3.95 s |
| Base Qwen2.5-7B-Instruct | 30/30 | 83.22% | 80.08–86.28% | 100% | 90% | 8.82 s |
| QLoRA-adapted Qwen | 30/30 | 80.67% | 76.43–84.58% | 100% | 100% | 14.98 s |

Fine-tuning improved schema compliance by 10 percentage points, but observed field F1 declined by **2.55 percentage points** and inference was approximately **1.70 times slower** than base Qwen. The result does not support an accuracy improvement from this training configuration. Separately estimated confidence intervals are not a paired significance test; uncertainty in the difference remains to be measured.

### Concrete repository evidence

| Evidence | What it demonstrates |
| --- | --- |
| [Frozen benchmark](artifacts/dataset.json) and [data audit](reports/qwen1000/data_audit.json) | Availability, 30-row size, schema checks, data hashes, and exact-overlap counts |
| [Synthetic-data generator](scripts/generate_training_data.py) and [manifest](training_data/manifest.json) | Fact/template provenance, seed 42, independent 1,000/200 splits |
| [Shared schema and prompt](scripts/claims_schema.py) | Common extraction contract |
| [GPT-4o runner](scripts/baseline_gpt4o.py) and [Qwen runner](scripts/baseline_qwen.py) | Inference settings, raw-response preservation, and timing scopes |
| [Training implementation](scripts/train_qwen.py), [completion loss](scripts/completion_loss.py), and [recovery checks](scripts/training_recovery.py) | Adaptation, memory handling, and compatible checkpoint recovery |
| [Final metrics](reports/qwen1000/results.json) | Complete comparison, confidence intervals, and per-field breakdowns |
| [GPT-4o raw responses](reports/qwen1000/gpt4o_results.json), [base Qwen responses](reports/qwen1000/qwen_results.json), and [adapted responses](reports/qwen1000/qwen_finetuned_results.json) | All 90 saved model outputs with metadata |
| [Training summary](reports/qwen1000/training_summary.json) | Hardware, settings, duration, selected checkpoint, and adapter hashes |
| [Tests](tests/) | Validation, scoring, provenance, split isolation, recovery, and numerical loss checks |
| [Cost accounting](reports/qwen1000/cost_accounting.json) | Common financial basis, rates, tokens, timing inputs, and exclusions |

Metrics can be reproduced without a GPU or new API calls:

```bash
python3 -m pip install -r requirements.txt
python3 scripts/run_eval.py --run-dir reports/qwen1000 --include-finetuned
python3 scripts/audit_experiment.py
```

### Cost and latency on a common basis

The common workload is **1,000 sequential claims with the measured claim mix**, using the same schema, narrative set, prompt, and output cap. Estimates are extrapolated from 30 measured claims, not actual 1,000-claim throughput.

| Condition | Estimated inference USD per 1,000 claims | Projected serial elapsed time |
| --- | ---: | ---: |
| GPT-4o | $6.84 | 65.9 minutes |
| Base Qwen, RTX 4090 | $1.81 | 147.0 minutes |
| Adapted Qwen, RTX 4090 | $3.08 | 249.7 minutes |

The API calculation uses 81,831 input tokens, including 55,680 cached input tokens, and 7,008 output tokens. At [standard GPT-4o rates](https://developers.openai.com/api/docs/models/gpt-4o) checked October 5, 2026—$2.50/million uncached input, $1.25/million cached input, and $10.00/million output—the saved 30 responses cost approximately $0.205 in reconstructed token charges.

The GPU estimates multiply recorded inference time by the deployed offer's **$0.74/hour** rate. The one-time preparation/training/export interval corresponds to approximately **$0.97** in modeled compute, excluding the pilot and unsuccessful attempts. For a deployment of N claims, amortized adaptation expense per 1,000 is `0.9661 × 1000 / N` USD. At N = 1,000, adapted inference plus this fixed expense is approximately **$4.05/1,000**.

These figures are estimates, not verified invoices. GPU storage, transfers, model loading for inference, installation, idle time, taxes, pilots, and failed attempts are excluded. Unrecorded failed/retried API request charges are also excluded. The $15 prepaid balance is not itself the experiment's cost. Complete billed expense still needs provider billing records.

API latency includes transport and possible SDK retries; local latency includes tokenization, synchronized GPU generation, and decoding, excluding model loading. Base and adapted Qwen match GPU type, dtype, quantization, and timing scope, but the API model is not a hardware-controlled comparison. GPT-4o uses JSON mode while Qwen generates unconstrained JSON; neither uses schema-constrained decoding. These differences are documented as experimental conditions.

## 4. Progress Compared with the Original Proposal

| Original planned task | Midterm status | Change or remaining work |
| --- | --- | --- |
| Confirm a usable insurance benchmark | Completed | Public access and the 30-row snapshot are demonstrated; no domain pivot needed |
| Build large and small zero-shot baselines | Completed | Both baselines have 30 saved responses; final local baseline rerun on RTX 4090 |
| Prepare separate domain training examples | Completed for initial corpus | Deterministic templates replaced proposed LLM augmentation; broader narrative review remains |
| Fine-tune the small model with LoRA/QLoRA | Completed for one configuration | Runpod replaced Colab for the successful full run; Unsloth was not used |
| Evaluate accuracy, validity, cost, and latency | Initial comparison completed | Auditable modeled expense added; paired statistics and billed overhead accounting remain |
| Produce code and written analysis | In progress | Pipeline, README, revised proposal, and midterm report exist; final interpretation remains |
| Publicly share the fine-tuned checkpoint | Pending | Adapter verified locally; public release not yet completed |
| Scaling study, live demo, downstream classification | Optional, pending | Core error analysis takes priority |

The core experimental pipeline is complete at the midpoint, so the project is positioned to focus on analysis and stronger follow-up experiments in the second half. A precise schedule comparison is not possible because the approved text had no dated weekly task list. Hardware interruptions delayed execution, but they did not change the three-condition study design.

The revised proposal addresses the professor's three concerns with demonstrated benchmark access and size, specified synthetic provenance and contamination checks, and a common cost/latency basis. A public benchmark's pretraining exposure and semantic overlap cannot be certified absent, so these remain explicit limitations.

## 5. Challenges and Solutions

| Challenge | Effect on the project | Response | Current resolution |
| --- | --- | --- | --- |
| Benchmark and training-data access initially unconfirmed | Risk that the proposed study could not be executed | Downloaded and validated the 30-claim benchmark; generated independent labeled examples | Resolved for the initial study; benchmark size remains small |
| T4 CUDA out-of-memory errors | Training failed during loss computation or backward pass | Added completion-only logits, gradient checkpointing, allocator/cache handling, and moved to a 24 GB RTX 4090 | Full run completed; not a guarantee for other configurations |
| Colab disconnections, GPU unavailability, and Drive mount failures | Interrupted training and threatened recovery | Added persistent logs, 25-step checkpoints, compatible resume checks, and cloud execution under `tmux` | Resolved for completed Runpod run |
| Optional `hf_transfer` downloader missing | Model download failed before training | Disabled the environment's optional downloader setting | Resolved; model downloaded successfully |
| Very low synthetic validation loss but worse benchmark F1 | Validation did not predict better held-out extraction | Preserved the negative result and separated schema validity from accuracy; proposed error analysis and stronger validation | Cause remains under investigation |
| Local/API costs measured differently | Raw GPU hourly rates and API token rates were not directly comparable | Added per-1,000 serial workload estimates, adaptation amortization, hardware settings, and timing exclusions | Common modeled basis established; invoice reconciliation pending |

## 6. Current Project Status

The project has a verified 30-claim benchmark, schema-valid independent synthetic data, two completed baselines, one fully trained and verified QLoRA adapter, and a completed three-model evaluation. The saved evidence is sufficient to reproduce the reported extraction metrics without rerunning models.

The current finding is that this synthetic-data adaptation improved output structure but did not close the extraction-quality gap with GPT-4o. It also increased local inference latency. Template mismatch or insufficient narrative diversity is a plausible explanation, but no causal conclusion has been established.

Incomplete work includes claim-level error analysis, semantic data review, stronger validation, multi-seed and controlled configuration comparisons, a larger fresh evaluation set if available, paired uncertainty estimates, repeated timing, full billed expense accounting, and the final report/presentation. Public adapter release remains pending.

## 7. Plan for the Second Half of the Semester

| Period | Main tasks | Intended deliverable |
| --- | --- | --- |
| Weeks 8–9 | Compare baseline/adapted predictions claim by claim; classify errors; manually inspect training narrative/label agreement | Error taxonomy and reviewed data examples |
| Weeks 10–11 | Add broader narrative styles and missing-information cases; hold out template families; run controlled data/configuration experiments | Independent dataset version, split audit, and ablation results |
| Weeks 12–13 | Add paired bootstrap differences; repeat latency measurements; reconcile rates with billing and overhead; obtain a larger independent evaluation set if feasible | Statistical analysis and cost/latency tables with explicit assumptions |
| Week 14 through final submission | Integrate findings, prepare presentation and reproducibility materials, review public checkpoint release | Final report, presentation, and documented runnable artifacts |

Later experiments will retain a frozen evaluation protocol and select checkpoints without test scores. Because the original 30 claims have now been inspected repeatedly, stronger follow-up tuning should use a fresh independent evaluation set for final claims. Additional benchmark availability and any release permissions will be confirmed before promising them as deliverables.

The expected outcome is a supported answer about the conditions under which small-model adaptation helps or fails, rather than an assumed improvement. A live demo and scaling study will be pursued only if they do not displace the core experimental analysis.
