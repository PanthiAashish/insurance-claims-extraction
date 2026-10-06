# Qwen synthetic-data adaptation experiment

## Observed results

| Model | Field F1 | 95% CI | Schema compliance | Mean latency |
| --- | ---: | --- | ---: | ---: |
| GPT-4o (zero-shot, shared schema) | 91.91% | 88.87%–94.28% | 100% | 3.95 s |
| Qwen2.5-7B-Instruct (zero-shot, 4-bit, shared schema) | 83.22% | 80.08%–86.28% | 90% | 8.82 s |
| Qwen2.5-7B-Instruct (QLoRA fine-tuned, 4-bit, shared schema) | 80.67% | 76.43%–84.58% | 100% | 14.98 s |

Fine-tuning improved schema compliance but lowered observed field F1 by 2.55 percentage points. The adapted model was approximately 1.70 times slower than base Qwen. A paired statistical comparison has not been performed.

## Training record

- 1,000 training and 200 validation examples, generated independently of the benchmark.
- Two epochs, 250 optimizer steps, effective batch size eight.
- 4-bit NF4 QLoRA, rank 16, alpha 32, dropout 0.05, learning rate 0.0001.
- RTX 4090; PyTorch 2.8.0 with CUDA 12.8; BF16 compute.
- 77.8 minutes for the training loop including validation and checkpoint saving.
- Checkpoint 100 selected using the lowest synthetic validation loss, not benchmark performance.

## Evidence and reproduction

[results.json](results.json) records metrics and per-field breakdowns. The three `*_results.json` files retain raw responses and inference metadata. [training_summary.json](training_summary.json) preserves the training configuration, timings, source fingerprints, and adapter checksums. These records are copies of the completed cloud run, not estimates.

From the repository root:

```bash
python3 scripts/run_eval.py --run-dir reports/qwen1000 --include-finetuned
```

The full adapter, checkpoints, and logs are stored locally in `cloud_runs/qwen1000/` and excluded from Git. The original training summary contains remote absolute paths for provenance; local paths differ.

The 30-claim benchmark is small. Synthetic validation uses the same template family as training, and exact-overlap checks do not detect paraphrases. The hypothesis that template mismatch caused the F1 decline requires error analysis. See the root README for next experiments.
