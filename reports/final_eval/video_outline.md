# Final code demonstration outline

**Status:** storyboard only; record after the frozen independent-set experiment is complete. Do not fill result slides with the old 30-claim numbers as if they came from the new set.

1. **Research question and repository (0:00–0:35).** Show `https://github.com/PanthiAashish/insurance-claims-extraction`, the three model conditions, and the final dataset's count and source.
2. **Input and target (0:35–1:20).** Open one permitted, reviewed `claim_text` from the frozen dataset. Point to two or three supported facts, including a date or amount. Show its reviewed `ground_truth` and supporting excerpts in the review record.
3. **Shared contract (1:20–2:00).** In `scripts/claims_schema.py`, show the Pydantic structure, the null rule, and `build_messages`. Explain that the reference answer is never sent to the model.
4. **Training (2:00–2:55).** In `scripts/train_qwen.py`, point to the synthetic train/validation inputs, exact-separation check, completion-only token labels, QLoRA settings, and validation-loss checkpoint selection. Show the completed V2 `training_summary.json`; state that no final-set claim selected the adapter.
5. **Inference and saved evidence (2:55–3:45).** Show `scripts/baseline_qwen.py`, `scripts/evaluate_finetuned_qwen.py`, and one final-set raw response. Explain the same GPU setup for both Qwen conditions and the separate GPT-4o API run. Distinguish saved output from live inference.
6. **Validation and scoring (3:45–4:45).** Show `validate_output` in `scripts/extraction_utils.py` and `score_example` in `scripts/score_utils.py`. Walk through one actual wrong date or amount from the final run: the predicted value, reference value, and one FP plus one FN. Show JSON/schema status separately.
7. **Results and uncertainty (4:45–5:45).** Show `reports/final_eval/results.json` and `paired_analysis.json`. Explain the field F1 comparison, paired claim resampling, interval, sample size, and a field that improved or regressed. State the independent set's synthetic-source limitation.
8. **Tradeoff and conclusion (5:45–6:30).** Show the dated cost-accounting file and latency scope. Say whether the adapter's quality gain, if any, justifies its inference time under the measured setup. End with a reproducibility command and the repository URL.

Before recording: verify every shown path exists in the published repository, every numeric statement matches saved output, and the selected example has an approved reference and review record. Use short on-screen code excerpts with readable font and narration explaining what each function does.
