# Training-data review

Reviewed October 22, 2026, following the [five-claim error review](error_review.md).

## Finding

The dataset teaches extraction from short, explicitly labeled statements. It does not teach the same information in varied email headers, call transcripts, portal metadata, or relative-date expressions. This is a plausible explanation for the observed omissions, not a demonstrated cause.

The immediate recommendation is to improve narrative variety and validation before another training run.

## What was checked

- All 1,000 training and 200 validation rows: schema validity, content hashes, exact regeneration from the recorded seed, and textual support for every non-null answer value. Categories were checked using the generator's corresponding incident sentence and location phrase; amounts were checked in their rendered dollar format.
- The generator source hash matches the saved manifest. Both datasets exactly match regeneration; all rows pass the schema and all checked non-null values have their expected text representation.
- Manual reading of training indices 0–4 and validation indices 0–1, including missing fields and multiple objects. These are a small convenience sample, not a random quality estimate.

These checks establish mechanical consistency with the templates. They do not prove that all narratives are realistic or that every semantic interpretation is sound. Machine-readable results are in [training_data_review_checks.json](training_data_review_checks.json).

## Gaps relevant to the observed errors

| Pattern | Evidence in saved training data | Why it matters |
| --- | --- | --- |
| Dates in headers and logs | 850 report dates are present, rendered as `The report was received on YYYY-MM-DD.` No email-header, system-log, or submission-timestamp formats from the earlier review appear. | A model may learn the sentence pattern without reliably extracting dates from metadata. |
| Relative dates | 846 incident dates are present, rendered as full ISO dates. No `yesterday` or `last summer` examples appear. The generator contains no relative-date rendering. | The corpus does not practice combining context dates with relative expressions. |
| Date formats and policy durations | Present policy dates are written explicitly in ISO format. The generator does not render `DD/MM/YY`, a one-year duration, or expired-policy reasoning. | Those date interpretation tasks are absent. |
| Names and ownership | 604 training rows contain both reporter and policyholder names; just 11 have the same name. Policyholders are labeled explicitly as `Policyholder: ...`. | The corpus rarely models a person reporting their own policy and never renders ownership language such as “my policy” as the basis for that link. |
| Property descriptions | Non-null building descriptions are only Apartment building (151 objects), Detached house (139), and Townhouse (148). Another 111 building objects have a missing description. | Other descriptions and natural phrasing are missing; present descriptions always follow `Building type:`. |
| Damage amounts | 790 training rows contain an amount, always introduced by `Estimated damage from the incident is $...`. Generated amounts are multiples of $100. | There is no practice extracting amounts from contractor quotations or distinguishing a rough estimate from an exact quotation. |

The 200 validation rows use the same generator and rendering patterns. They also contain none of the relative expressions or metadata formats above. Good loss on this validation set therefore does not test those skills.

The missing text-format counts are literal searches supported by inspecting the rendering code; they are not a general natural-language coverage classifier.

## What the manually read examples show

| Split/index | Claim ID | Observation |
| --- | --- | --- |
| Train/0 | CLM-501070 | Dates, separate reporter/policyholder names, apartment description, construction year, and repair amount all agree with their explicit labels. |
| Train/1 | CLM-501109 | Incident date, building description, and damage amount are absent in both text and answer. This correctly teaches missing values. |
| Train/2 | CLM-500321 | Two objects have separately stated addresses and values; the second identifier is absent in both text and answer. |
| Train/3 | CLM-500016 | Detached-house description and damage amount agree with the text; incident date and construction year are absent in both. |
| Train/4 | CLM-500669 | Policy section is absent in both text and answer. A townhouse is placed on commercial premises, a combination worth reviewing for realism. |
| Validation/0 | CLM-500531 | Policyholder name and incident date are genuinely absent, while other dates and the amount are explicitly labeled. |
| Validation/1 | CLM-500285 | Labeled values agree, but a 2007 Subaru Outback is assigned a pre-incident value of $626,000. This is mechanically consistent and implausible for ordinary coverage. |

No clear text/label contradiction was found in these seven examples. The unrealistic vehicle value reflects the generator drawing values from a broad shared range rather than using object-specific ranges.

## Recommended next change

Create a separate version of the data generator and dataset; preserve the completed experiment.

1. Render independently generated facts as emails, call transcripts, and portal submissions, including metadata outside the main narrative.
2. Include explicit self-ownership and third-party reporting cases; relative dates; alternate date formats; varied property descriptions; and quoted repair amounts. Keep genuine missing-information cases too. Do not infer policyholder identity from the reporter name alone.
3. Use realistic value ranges by object type, and manually review text/answer agreement before training.
4. Hold out entire narrative styles or template families for validation, rather than randomly splitting the same templates. Reserve a fresh independent evaluation set for later tuning where possible.

Do not copy or paraphrase the benchmark claims into training. This review informs broad coverage improvements and does not establish that those changes will improve F1. No training data, benchmark, model settings, or original scores were changed during this review.

## Sources

- [Generator](../../scripts/generate_training_data.py)
- [Training data](../../training_data/train.json)
- [Validation data](../../training_data/validation.json)
- [Manifest](../../training_data/manifest.json)
