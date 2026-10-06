# Insurance claims extraction

A completed experiment comparing GPT-4o, Qwen2.5-7B-Instruct, and a QLoRA-adapted Qwen model on structured extraction from insurance claim narratives. The aim is to test whether a smaller, locally hosted model can approach a hosted model's extraction quality, and whether synthetic-data fine-tuning improves that model.

The [midterm report](midterm%20report.md) documents Weeks 1–7, evidence, progress against the original plan, challenges, and the second-half schedule. The [revised proposal](docs/project.md) addresses benchmark access and size, training-data provenance and independence, and common cost/latency accounting. The [original proposal](docs/project_original.md) is preserved for comparison.

## Current status and results

All three models were evaluated on the same frozen 30-claim [Cleanlab benchmark](https://huggingface.co/datasets/Cleanlab/insurance-claims-extraction), using a shared prompt and JSON schema. The final Qwen baseline and adapted model were both measured on an NVIDIA RTX 4090. GPT-4o responses were reused from the completed API baseline.

| Model | Field F1 | 95% bootstrap interval | JSON parsing | Schema compliance | Mean latency per claim |
| --- | ---: | --- | ---: | ---: | ---: |
| GPT-4o, zero-shot | 91.91% | 88.87–94.28% | 100% | 100% | 3.95 s |
| Qwen2.5-7B-Instruct, zero-shot | 83.22% | 80.08–86.28% | 100% | 90% | 8.82 s |
| Qwen2.5-7B-Instruct, QLoRA | 80.67% | 76.43–84.58% | 100% | 100% | 14.98 s |

**Fine-tuning improved schema compliance, but did not improve extraction accuracy or inference speed in this experiment.** Field F1 decreased by 2.55 percentage points relative to base Qwen; inference took approximately 1.70 times as long. GPT-4o had the highest observed F1. These are results on a small benchmark, not population-level conclusions. The intervals are estimated separately for each model; a paired comparison is needed to assess uncertainty in the difference.

The completed run trained on **1,000 synthetic examples**, validated on **200 separate synthetic examples**, and completed **250 optimizer steps over two epochs**. Training, validation, and checkpoint saving took **77.8 minutes** on an RTX 4090; model preparation through final adapter export took **78.3 minutes**. The selected adapter came from checkpoint 100, with the lowest synthetic validation loss. The benchmark did not select the checkpoint.

See [the experiment report](reports/qwen1000/README.md), [machine-readable metrics](reports/qwen1000/results.json), and [training record](reports/qwen1000/training_summary.json). Raw responses for all three models are retained alongside them. The earlier T4 Qwen baseline in `artifacts/` is a separate run; the table above uses the final RTX 4090 results in `reports/qwen1000/`.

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

The project now has a working, auditable baseline-to-fine-tuning pipeline and a completed three-model comparison. It demonstrates that producing valid schema-conforming JSON and extracting the correct facts are distinct objectives: the adapted model met the schema more consistently while its field accuracy declined.

A plausible explanation is that the synthetic templates did not cover the variety of benchmark narratives. This remains a hypothesis until errors are inspected. The training and validation splits share a template family, so the very low synthetic validation loss is not evidence of generalization to real claims. More epochs on the same data are not an established remedy.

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

## Next experiments

1. **Inspect errors first.** Compare base and adapted responses claim by claim and identify the fields responsible for the F1 decline, including missing values, object identifiers, and categorical choices. Record conclusions before changing the dataset.
2. **Broaden and review training data.** Add distinct narrative styles, ambiguous or missing facts, varied object counts, and examples with no insured objects. Review narrative/answer agreement manually. Keep new data independent of the benchmark.
3. **Improve validation.** Hold out template families or narrative styles so checkpoint selection measures something closer to generalization. Reserve a larger independent evaluation set before repeated tuning; do not optimize on the same 30 claims.
4. **Run controlled ablations.** Compare data sources and sizes, learning rates, and training duration across seeds. Preserve prompts, decoding settings, and evaluation rules so observed differences can be attributed to the changes.
5. **Quantify uncertainty and speed.** Add a paired bootstrap for model differences, inspect generated token counts, and repeat latency measurements under controlled conditions.

We expect these steps to reveal whether broader data and better validation improve extraction. Improvement remains an experimental question, not a promised outcome.
