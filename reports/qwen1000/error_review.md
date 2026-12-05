# Five-claim error review

Reviewed October 22, 2026. No new training or inference was run.

## Main finding

The fine-tuned model often leaves out information that is present in the claim. Dates, names, property descriptions, and even a repair amount become `null` (missing).

Across all 30 claims, using the existing scoring rules:

| Error type | Base Qwen | Fine-tuned Qwen |
| --- | ---: | ---: |
| Missed fields | 24 | 61 |
| Extra values where the reference is empty | 19 | 6 |
| Wrong values | 63 | 59 |

These are field mismatches against the saved references, not independently verified factual error counts. Wrong values count as both a false positive and a false negative in F1; each is shown once here. Fine-tuning reduced extra values but increased omissions. This describes the behavior; it does not establish what caused it.

## How the five claims were chosen

I deliberately selected indices **0, 13, 14, 15, and 29** to examine regressions across email, phone, and portal narratives. These are zero-based indices in `artifacts/dataset.json`. This is a diagnostic sample, not a random sample or an estimate of how often each problem occurs. All 30 claims were used only for the count table above.

I read each selected narrative and compared the reference with both models' raw JSON responses. The review below highlights the important differences rather than listing every mismatch.

## 1. Jennifer Garcia — index 0, CLM-424063

- The text starts with `[Email received: 2024-04-22]` and says the incident happened “this morning.” Base Qwen returned both dates correctly; fine-tuned Qwen left both dates missing.
- The narrator identifies herself as Jennifer Garcia and describes her own policy. Base Qwen filled the policyholder name; fine-tuned Qwen left it missing.
- The text describes a single-family home. Fine-tuned Qwen omitted that description. Base Qwen supplied `Single-family home`, which the scorer marks wrong against `Single Family Home` because it does not normalize hyphens.
- Fine-tuned Qwen's address, `6650 Broadway in Georgetown`, contains the same address information as the reference `6650 Broadway, Georgetown`; this is a formatting mismatch under the current scoring rule.
- Both models chose `property_injury` and `parking_lot`, while the reference says `vandalism` and `residence_exterior`. The narrative mixes shopping-center parking with damage to the owner's fence, so location interpretation deserves separate review.

**Lesson:** Clear omissions and strict formatting penalties are different issues. Do not treat every scored mismatch as a missing fact.

## 2. Jennifer Miller — index 13, CLM-696349

- The text explicitly describes a “single family home” “built in 2013.” Base Qwen extracted both; fine-tuned Qwen left both missing.
- Fine-tuned Qwen also left the policyholder name and coverage type missing. The name is supported by the caller's introduction and discussion of her own policy; the coverage category requires interpretation of the house/fire context.
- Fine-tuning did improve two things: it removed base Qwen's invented property identifier and changed the fire location from outside to inside, matching the reference and the living-room description.

**Lesson:** Fine-tuning fixed some errors while losing clearly stated property details.

## 3. James Smith — index 14, CLM-405338

- The opening says `Logged in user: James Smith` and `Submission timestamp: 16-8-2025`. Base Qwen extracted the reporter and report date; fine-tuned Qwen left both missing.
- “Yesterday” supports incident date `2025-08-15` when combined with that timestamp. Base Qwen returned it; fine-tuned Qwen left it missing.
- The policy activation date and “Valid for 1 year” support the reference expiration date. Fine-tuned Qwen omitted that date too.
- **Reference concern:** The narrative says damages are “over $37,000,” but the reference specifies `37098`. Neither model had textual support for that exact number; both returned `37000`. Keep the original scores, but flag the reference amount as unsupported rather than diagnosing this as failure to extract an available exact amount.

**Lesson:** The model missed information in the form header and facts requiring a small date calculation. The reference also needs a documented quality review.

## 4. Karen Wilson — index 15, CLM-741209

- The text starts with `Call transcript [System log: 2025-09-10]`. Base Qwen matched the full reference answer. Fine-tuned Qwen omitted the phone channel and report date.
- The caller says she renewed “last summer” on July 15 and later realizes the one-year policy has expired. The reference and base Qwen use `2024-07-15` through `2025-07-14`.
- Fine-tuned Qwen shifted those dates forward one year, to `2025-07-15` through `2026-07-14`, conflicting with the statement that the policy expired. The years require interpreting the narrative rather than copying an explicit full date.

**Lesson:** Date interpretation regressed even on a claim the base model matched completely.

## 5. Emily Johnson — index 29, CLM-664028

- The text explicitly says `Contractor quoted $14,500 for repairs/cleanup`. Base Qwen extracted `14500`; fine-tuned Qwen left it missing.
- The text identifies a “retail shop.” Base Qwen extracted that description; fine-tuned Qwen left it missing.
- Both models misread the policy dates despite the explicit `DD/MM/YY` instruction: `10-06-23/09-06-26` means `2023-06-10` through `2026-06-09`. Both interpreted them as October 6 and September 6 instead.

**Lesson:** Fine-tuning introduced omissions, while a date-format problem remained in both models.

## Immediate next step

Review the synthetic training examples for these three patterns:

1. Dates and names in email headers, call logs, and portal metadata.
2. Explicit property descriptions, construction years, and repair amounts.
3. Relative dates and date formats, such as “yesterday,” “last summer,” and `DD/MM/YY`.

Check whether those examples are varied and whether their labels agree with their text before deciding what to add. The hypothesis that training data caused these failures remains untested. Create any new examples independently; do not copy these benchmark claims into training. Use fresh independent evaluation data for later tuning where possible.

Leave the saved predictions, original reference answers, and scoring rules intact. Record suspected reference and formatting issues separately. This review does not justify another training run yet.

## Evidence

- [Frozen claims and reference answers](../../artifacts/dataset.json)
- [Base Qwen raw responses](qwen_results.json)
- [Fine-tuned Qwen raw responses](qwen_finetuned_results.json)
- [Existing scoring rules](../../scripts/score_utils.py)
- [Original aggregate results](results.json)
