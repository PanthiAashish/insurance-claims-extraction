# Codex project handoff: insurance claims extraction

Read this file at the start of work in this repository. It is the current handoff, not a substitute for checking the files and Git state. After a substantial work session, update this file with completed work, new results, blockers, and the next concrete action. The user wants research progress before report or slide polish.

## Project and deadline

The research question is whether QLoRA adaptation of Qwen2.5-7B-Instruct improves structured extraction from insurance claim narratives compared with base Qwen, and how both compare with GPT-4o. The final assignment requires a written report and a 5–10 minute recorded slide presentation. On December 5, 2026, the user said it was due in two days; verify the exact Canvas deadline before scheduling work.

Repository: `https://github.com/PanthiAashish/insurance-claims-extraction`.

## Completed research

- Two QLoRA experiments are complete on the original 30-claim Cleanlab synthetic benchmark. First adapter: base Qwen 83.22% field F1, adapted Qwen 80.67%. Second adapter, using a revised 1,000-train/200-validation synthetic corpus: same-run base Qwen 84.39%, adapted Qwen 86.31%, saved GPT-4o baseline 91.91%. The adapted-minus-base second-run gain is 1.92 F1 points with a claim-paired 95% bootstrap interval of -0.26 to +4.20 points. It does not establish a reliable improvement.
- The original 30 claims informed revised data design. Treat those scores as development results, not independent generalization. The second Qwen pair ran on the same RTX 6000 Ada; GPT-4o timings are API measurements on a different platform.
- A separate 50-claim synthetic first-notice set from the public GNOTHEIA v2 dataset is frozen at `artifacts/final_eval/frozen/dataset.json`, content SHA-256 `5d78ac9068535d41ecfbcf69183483f55405f43832fedf5a78794e5d4b3c1915`. Ten building-policy claims were selected for each of five source events. Two malformed or contradictory source notices were excluded before inference, with reasons in `scripts/prepare_external_candidates.py`.
- The 50 references were **created in this project** using source-structured fields to propose values, literal excerpts from each first-notice narrative, manual category decisions, and a separate Codex assistant QA pass. There was **no independent human label reviewer**. See `artifacts/final_eval/annotations_reviewed.json`, `reports/final_eval/label_review.json`, and `docs/final_protocol.md`. These are source-assisted synthetic references, not expert labels or real insurer claims.
- The overlap audit found zero exact/flagged near-duplicate matches against both 1,000/200 fine-tuning corpora and the original 30 claims. The maximum nearest five-word Jaccard score was 0.0048. The adapter train/validation hashes match the saved V2 files, and the new 50 pass its separation guard. This establishes separation from **our** fine-tuning files; do not claim knowledge of Qwen or GPT-4o pretraining corpora.
- The frozen 50 claims have **no model outputs or scores yet**. Do not present the set as a completed three-model evaluation.

## Current blockers and next action

As last checked December 5, 2026, a minimal GPT-4o API request returned HTTP 429 `credit_balance_exhausted`. The prior Runpod RTX 6000 Ada pod (`hjpdn9uzsjlqtn`) was stopped; no `RUNPOD_API_KEY` or active CUDA SSH endpoint was available in the current environment. The user said they could restore credits and provide CUDA access. Check whether that has happened before asking again. Never print secrets. A verified local archive of the existing V2 adapter is at `cloud_runs/qwen_v2/qwen_v2_results.tar.gz` (ignored by Git); the old pod may retain `/workspace/runs/qwen_v2/training/adapter` on persistent storage.

**Next concrete action:** run fresh GPT-4o, base Qwen, and the existing V2 adapter on the frozen 50 claims, with the unchanged schema/prompt and existing adapter. Use `docs/final_runbook.md` for exact commands. Do not retrain or select a checkpoint using this test set. Run the two Qwen conditions on the same CUDA machine. Save raw outputs and metadata before analysis. The local preflight `verify_evaluation_separation(...)` already passed for the 50-claim set.

After all three runs: regenerate metrics from raw outputs with `scripts/run_eval.py`, compute the paired interval with `scripts/analyze_v2_pair.py`, inspect at least 15 narrative-grounded error cases as specified in `docs/final_protocol.md`, and calculate same-workload cost with `scripts/account_final_eval.py`. Report the assistant-label limitation and any scoring ambiguities. If a frozen label needs correction after outputs are seen, preserve the original primary score and report a separate sensitivity score.

## Submission artifacts and verification

`Final Report.md` and `Final Report.pdf` exist. The 8-slide PDF and a 6:11 computer-narrated MP4 are in `reports/final_presentation/`. They were prepared before the 50 labels were frozen. The report was updated to say the set is frozen but unscored; the **slide narration/video still says the 50 claims need labels**, so revise those after the new results or before submission if inference remains blocked. User must upload the report, slides, and accessible video to Canvas or another permitted platform.

Current project test command: `PYTHONPATH=scripts python3 -m unittest discover -s tests -q`. Last result: 44 tests run, with four optional PyTorch tests skipped. Run `git diff --check` after edits and check current Git status. Older progress-report drafts and their media are untracked user files; leave them alone unless asked.

## Working rules for future sessions

- Read `docs/final_protocol.md`, `docs/final_runbook.md`, and the relevant raw result files before changing the experiment or reporting numbers.
- Prioritize the independent three-condition run and analysis. Update the report, slides, and video only after results are verified or the deadline makes a no-new-results submission necessary.
- Distinguish third-party synthetic narratives, our source-assisted labels, our fine-tuning data, and unknown base-model pretraining data. Avoid absolute claims about inaccessible training corpora.
- Never pass reference answers or source metadata to a model being evaluated. Keep the frozen dataset hash and shared prompt/schema fixed for the primary comparison.
- Keep this handoff current, concise, and honest. Do not mark a planned step complete without saved evidence.
