# Insurance claims extraction

A completed experiment comparing GPT-4o, Qwen2.5-7B-Instruct, and a QLoRA-adapted Qwen model on structured extraction from insurance claim narratives. The aim is to test whether a smaller, locally hosted model can approach a hosted model's extraction quality, and whether synthetic-data fine-tuning improves that model.

The [midterm report](midterm%20report.md) documents Weeks 1–7, evidence, progress against the original plan, challenges, and the second-half schedule. The [revised proposal](docs/project.md) addresses benchmark access and size, training-data provenance and independence, and common cost/latency accounting. The [original proposal](docs/project_original.md) is preserved for comparison.

## Current status and results

The latest experiment evaluated base and revised-data QLoRA Qwen on the same frozen 30-claim [Cleanlab benchmark](https://huggingface.co/datasets/Cleanlab/insurance-claims-extraction), using a shared prompt and JSON schema on an RTX 6000 Ada. GPT-4o responses were reused from the completed API baseline. The original RTX 4090 experiment remains documented below.

| Model | Field F1 | 95% bootstrap interval | JSON parsing | Schema compliance | Mean latency per claim |
| --- | ---: | --- | ---: | ---: | ---: |
| GPT-4o, zero-shot | 91.91% | 88.87–94.28% | 100% | 100% | 3.95 s |
| Qwen2.5-7B-Instruct, zero-shot | 84.39% | 81.10–87.36% | 100% | 90% | 7.74 s |
| Qwen2.5-7B-Instruct, revised-data QLoRA | 86.31% | 82.77–89.54% | 100% | 96.67% | 13.20 s |

The revised adapter gained **1.92 field F1 points** over the same-run base model. A paired claim bootstrap gives a 95% interval of **−0.26 to +4.20 points**, so the gain is uncertain. Inference took approximately 1.71 times as long. GPT-4o had the highest observed F1. The 30 benchmark claims informed the revised data design, so a fresh independent test is needed for a stronger generalization claim.

The revised run trained on **1,000 synthetic examples**, validated on **200 separate synthetic examples**, and completed **250 optimizer steps over two epochs**. The training loop took **93.8 minutes** on an RTX 6000 Ada. Checkpoint 75 was selected by synthetic validation loss, not benchmark performance.

See the [revised experiment report](reports/qwen_v2/README.md), [paired analysis](reports/qwen_v2/paired_analysis.md), and [machine-readable metrics](reports/qwen_v2/results.json). The [original experiment](reports/qwen1000/README.md) remains available for comparison. Raw responses for all three conditions are retained in each report directory.

### Data and expense audit

The [data audit](reports/qwen1000/data_audit.json) verifies 30 benchmark claims, 1,000 training examples, 200 validation examples, schema validity, matching generation/training hashes, and zero exact synthetic–benchmark narrative or full-answer overlaps. All 30 rows of the upstream `train` split are reserved for project evaluation. Exact checks do not rule out paraphrases or model pretraining exposure to a public dataset.

The [cost model](reports/qwen1000/cost_accounting.json) uses the same claim mix and a USD-per-1,000 sequential claims basis. Modeled inference expense is approximately $6.84 for GPT-4o, $1.81 for base Qwen, and $3.08 for adapted Qwen. One-time preparation/training/export contributes another $0.97 at the user-reported GPU rate of $0.74/hour. For exactly 1,000 deployment claims, adapted inference plus this training expense is about $4.05. These are estimates, not invoices; storage, loading for inference, setup, idle time, failed attempts, and other overheads are excluded. The API estimate accounts for saved cached-input tokens at [standard GPT-4o rates](https://developers.openai.com/api/docs/models/gpt-4o), checked October 5, 2026. Full formulas, tokens, durations, assumptions, and exclusions are retained in the cost model and revised proposal.

Regenerate the audit and cost model from saved evidence:

```bash
python3 scripts/audit_experiment.py
```

## What we built and how it works

1. **Shared extraction contract.** A Pydantic schema defines required structure and allowed categories. The same prompt specifies missing values, dates, identifiers, amounts, and array ordering. Only the claim narrative is passed to the model; benchmark reference answers are used by the evaluator.
2. **Reproducible baselines.** GPT-4o uses temperature zero and JSON mode. Qwen uses greedy decoding, a fixed [model revision](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct/tree/a09a35458c702b33eeacc393d103063234e8bc28), and 4-bit NF4 quantization. Runs preserve raw responses, settings, timing, and available data, prompt, source, and environment fingerprints.
3. **Separate synthetic data.** A deterministic generator creates structured facts, renders narratives from templates, and saves labeled training and validation splits. It does not call an API or read the benchmark. Schema validity and exact narrative/answer overlap are checked before training.
4. **QLoRA adaptation.** The quantized base model is adapted with LoRA rank 16, alpha 32, dropout 0.05, learning rate 0.0001, cosine scheduling, and an effective batch size of eight. Only the assistant JSON completion contributes to loss; prompt and padding tokens are masked. Gradient checkpointing and logits restricted to supervised positions reduce GPU memory use without removing prompt context.
5. **Checkpoint recovery and cloud execution.** Colab was used initially, but interruptions and T4 memory limits prevented a completed full run there. The final run used Runpod's PyTorch 2.8.0/CUDA 12.8 environment and an RTX 4090, with `tmux` keeping the process independent of the browser connection. Checkpoints and validation occurred every 25 steps; the completed adapter and download were checksum-verified.
6. **Held-out evaluation.** After selecting the checkpoint by synthetic validation loss, all 30 benchmark claims were extracted. The evaluator reports field precision/recall/F1, JSON parsing, schema validity, per-field errors, exact matches, and latency. Base Qwen was rerun on the same GPU for the final comparison.

## What the result means

The project has an auditable three-model development comparison. The revised adapter improved observed field F1 and schema compliance over the same-run base Qwen, but its paired F1 interval includes zero. Producing schema-conforming JSON and extracting correct facts remain separate outcomes: the adapted model made fewer total field mismatches but no complete claim exactly matched the reference, compared with three exact claims for base Qwen.

The first synthetic corpus used narrow templates; the revised corpus broadened layouts and fact expressions. The revised adapter's validation still shares some sentence templates with training, and the 30-claim benchmark informed data design. The existing result cannot establish generalization to real claims or prove that the data revision caused the observed gain.

## Repository layout

```text
scripts/                     Canonical Python implementation and package builders
notebooks/                   Colab baseline and fine-tuning notebooks
artifacts/                   Frozen benchmark and original baseline results
training_data/               Synthetic train/validation splits and generation manifest
reports/qwen1000/            Portable final metrics, raw responses, and training record
cloud_runs/qwen1000/         Full downloaded run: adapter, checkpoints, logs, evaluations
training_runs/               Optional local training outputs
docs/                       Original proposal and cloud execution guide
generated/                  Upload bundles, package copies, and downloaded ZIP backups
tests/                      Automated checks
archive/                    Historical experiments and provenance
requirements*.txt            Pinned project dependencies
```

`generated/`, `cloud_runs/`, and `training_runs/` are excluded from Git. Their large files remain on disk. Lightweight experiment evidence lives in `reports/` so a checkout can reproduce the scores without downloading a trained adapter. Original experiment metadata, including remote absolute paths, is preserved as recorded. Those paths describe the original runtime; the downloaded adapter is now at `cloud_runs/qwen1000/training/adapter/`.

Downloaded ZIP backups are stored under `generated/downloads/runpod/`. Generated package copies are not the canonical source code; edit `scripts/` and rebuild them. Run the following commands from the repository root, with Python 3.10 or newer.

## Reproduce the saved scores without a GPU

```bash
python3 -m pip install -r requirements.txt
python3 scripts/run_eval.py --run-dir reports/qwen1000 --include-finetuned
```

This recomputes the report from saved responses; it does not call an API or load a model. It replaces `reports/qwen1000/results.json` with a report from the current evaluator, retaining the recorded model-run metadata. Preserve the original report before modifying evaluation rules.

Field metrics flatten nested fields and compare strings after trimming whitespace and lowercasing. Array order matters. JSON parsing and schema compliance are measured separately. The confidence intervals use example-level bootstrap resampling with 2,000 replicates and seed zero.

GPT-4o latency includes a remote API request and is not a controlled hardware comparison with local Qwen. Qwen latency excludes model loading. The final base/adapted Qwen measurements match GPU type, compute dtype, quantization, and timing scope; load and software differences may still affect timing. Any projected time per 1,000 claims is sequential extrapolation, not measured batch throughput.

## Run new experiments

On a Linux CUDA machine with CUDA-enabled PyTorch already installed:

```bash
python -m pip install -r requirements-training.txt
python -u scripts/run_cloud_training.py --run-dir cloud_runs/experiment_002 --pilot-only
python -u scripts/run_cloud_training.py --run-dir cloud_runs/experiment_002
```

The optional five-step pilot checks memory use and estimates step duration. The full workflow trains, evaluates base Qwen and the selected adapter, reuses stored GPT-4o responses, and writes a comparison. It makes no new OpenAI API requests. Use `tmux` on a remote machine; disconnecting the client then leaves the process running, while stopping the machine stops computation.

For a smaller experiment, use a fresh directory and an explicit training limit:

```bash
python -u scripts/train_qwen.py --output-dir training_runs/qwen400 --train-limit 400 --epochs 2
```

Evaluate the completed downloaded adapter separately if needed:

```bash
python -u scripts/evaluate_finetuned_qwen.py --adapter cloud_runs/qwen1000/training/adapter --output cloud_runs/qwen1000/evaluation/qwen_finetuned_results.json
```

These model commands require an NVIDIA CUDA GPU. New output directories preserve previous experiments. `--resume` restores only compatible complete checkpoints or reuses a verified completed adapter; GPU type, package versions, data, and critical training settings are checked. Timing after an abruptly terminated attempt is explicitly marked as a lower bound if part of the attempt was not recorded.

To run a new GPT-4o API baseline, configure credentials and run `python3 scripts/baseline_gpt4o.py --api-key-stdin`. That command incurs API usage charges. To regenerate synthetic data without overwriting the completed experiment, use `python3 scripts/generate_training_data.py --output-dir training_data_v2 --seed 43`.

### Colab notebooks and cloud packages

```bash
python3 -B scripts/build_colab_notebook.py
python3 -B scripts/build_finetuning_notebook.py
python3 -B scripts/build_cloud_bundle.py
```

The builders write notebooks to `notebooks/`, Colab upload folders to `generated/colab_bundle/` and `generated/finetuning_bundle/`, and the standalone ZIP to `generated/insurance_claims_cloud.zip`. Cloud packages intentionally contain a flat, self-contained source layout, so their terminal commands omit `scripts/`. The Colab setup verifies uploaded file hashes. Recovery requires the saved run and a successful Google Drive mount; temporary runtime storage is not persistent.

See [cloud execution instructions](docs/cloud_training/README.md) and [the original project proposal](docs/project.md).

### Validation

```bash
PYTHONPATH=scripts python3 -m unittest discover -s tests -v
```

The suite checks schema handling, scoring, provenance, synthetic splits, checkpoint compatibility, and completion-loss equivalence. Numerical completion-loss tests require PyTorch and Transformers; they are skipped when these packages are absent. Full GPU training is validated by the preserved completed run, not by local CPU tests.

## Final evaluation in progress

The [final plan](final_to.md), [protocol](docs/final_protocol.md), and [runbook](docs/final_runbook.md) describe the next evaluation. An external Apache-2.0 synthetic source has supplied **50 unlabeled first-notice narratives** in `artifacts/final_eval/candidates.json`. The first automated audit found no exact or high 5-word-overlap matches with the original benchmark or either training corpus. These are **annotation candidates**, not a completed independent benchmark or new model result. They require narrative-grounded labels and review before the three models can be run on them.

The next order of work is: review and freeze labels, run all three conditions on the frozen set, analyze paired accuracy and errors, update cost and latency accounting, then publish the report and code demonstration. The old 30-claim scores and raw outputs remain the development checkpoint.

See [final evaluation status](reports/final_eval/README.md) for the current gates. The configured OpenAI API account returned insufficient credits on an optional annotation-draft call; no final-set API inference was attempted. Qwen inference requires a CUDA machine, as in the completed experiments.
