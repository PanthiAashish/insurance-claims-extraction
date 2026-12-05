# Revised-data experiment: completed October 23, 2026

The revised corpus produced a fine-tuned model with **86.31% field F1** on the original 30-claim benchmark. The base model rerun in this experiment scored **84.39%**, a within-run gain of **1.92 percentage points**. The first adapted model scored 80.67%; GPT-4o's saved baseline remains 91.91%.

| Condition | Field F1 | 95% bootstrap interval | Schema compliance | Mean latency |
| --- | ---: | --- | ---: | ---: |
| GPT-4o, stored baseline | 91.91% | 88.87–94.28% | 100% | 3.953 s |
| Base Qwen, this GPU run | 84.39% | 81.10–87.36% | 90% | 7.737 s |
| QLoRA Qwen, revised data | 86.31% | 82.77–89.54% | 96.67% | 13.200 s |

The new model has higher observed field F1, but inference remains approximately 1.71 times slower than base Qwen. No fine-tuned output matched the complete reference exactly under the existing scoring rules. The 1.92-point gain has not been assessed with paired uncertainty; the separate intervals do not establish a reliable improvement.

## Training and validation

- Data: 1,000 training and 200 validation examples from `training_data_v2/`, generated with seed 43.
- Model and training settings: original pinned Qwen model, 4-bit NF4 QLoRA, original prompt/schema, two epochs, 250 optimizer steps, learning rate 0.0001, training seed 42.
- Hardware: NVIDIA RTX 6000 Ada Generation (48 GB). RTX 4090 and L40S availability prevented deployment of those GPUs. The recorded runtime uses PyTorch 2.8.0/CUDA 12.8.
- Training loop: 93.8 minutes. Preparation through adapter export: 94.2 minutes.
- Selected adapter: checkpoint 75, chosen by synthetic validation loss. The benchmark did not select the checkpoint.
- Validation holds out document layouts but shares some sentence templates and vocabulary with training.

Coverage was informed by inspection of the original benchmark errors. This is a development-set result, not a fresh unbiased test. A fresh independent evaluation set is needed before stronger generalization claims. Several data characteristics and the validation design changed together. The first and second experiments used different GPUs; the base model's scores also differed (83.22% versus 84.39%), so the 5.64-point adapted-to-adapted increase cannot all be attributed to one controlled change.

## Completion, backup, and costs

Training and both Qwen evaluations completed. The full result archive was downloaded and SHA-256 verified at 20:00:50 UTC on October 23, 2026. A stop request followed, and the Runpod interface subsequently showed a Start button, confirming GPU compute is stopped.

- Full local archive: `cloud_runs/qwen_v2/qwen_v2_results.tar.gz` (979,614,336 bytes).
- SHA-256: `44043f73c1b0eaff503114414ecfd23aa98d35625a456a53afc581771bdafee7`.
- The archive contains the adapter, checkpoints, training summary, evaluations, and logs.
- Runpod displayed $8.00 remaining from the $10 deposit when checked, approximately $2 used. This is a console observation, not reconciled invoice accounting.
- The stopped Pod retains its 100 GB volume, with the console displaying approximately $0.03/hour in storage charges. GPU stopping does not remove that disk.

The portable JSON evidence below was copied from the verified archive. Base and adapted field F1 were independently recomputed from raw responses using the existing scorer and match the saved report.

## Evidence

- [Comparison metrics](results.json)
- [Base Qwen raw responses](qwen_results.json)
- [Adapted Qwen raw responses](qwen_finetuned_results.json)
- [Stored GPT-4o responses](gpt4o_results.json)
- [Training summary](training_summary.json)
