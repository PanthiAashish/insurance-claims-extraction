# Annotation guide for the external building-claim set

**Status:** rules for human review of the 50 unscored candidates. The selected narratives are synthetic first-notice documents from [GNOTHEIA v2](https://huggingface.co/datasets/gratex/GNOTHEIA-synthetic-insurance-dataset-v2), restricted to building-policy cases. The annotator sees only `claim_text`. Source row ID, source event, structured source claim, and other documents are not evidence for a field unless the same fact is present in this text.

## General rules

- Fill every schema key. Use JSON `null` when the narrative does not support a value, when two values cannot be resolved, or when the project's category list has no suitable value. Do not invent a standardized ID from a differently formatted ID.
- Copy names, identifiers, addresses, and free-text building types from the narrative with minimal whitespace cleanup. Dates must become `YYYY-MM-DD`; money and years are integer values only when exact numbers are supported. Do not infer a report date from an incident date.
- Record a literal supporting excerpt for **every non-null leaf** in `support`, using its flattened path (`header.reported_by`, `insured_objects.0.object_type`, and so on). The excerpt may express a category indirectly, such as “fire in the kitchen” for `kitchen_fire`; explain the mapping in `annotation_notes` when it is not obvious.
- Do not use the candidate's `source_event` or the underlying policy object as a shortcut. Those fields are retained for provenance and later consistency checks, never as model input or independent label evidence.
- Before approval, read the entire narrative once for the event and object, then check every non-null and null field against the text. Resolve any conflicts between an opening summary and a later correction using the document's own wording; note the decision.

## Field decisions

| Field group | Labeling rule |
| --- | --- |
| `header.claim_id` | Use only an explicit claim reference in the supplied narrative. A source dataset row ID is not a claim ID. Preserve the literal complete identifier even if it differs from the Cleanlab example format; explain this domain shift. |
| `header.report_date` | Use an explicit date of this notice, submission, or report. A dated letter header counts if it clearly dates the notice. Do not copy the loss date into this field. |
| `header.incident_date` | Use the explicitly stated loss date. Resolve relative dates only from an unambiguous anchor in the narrative. Otherwise null. |
| `header.reported_by` | Use the person who submitted or signed the notice. Do not replace the reporter with a policyholder mentioned elsewhere. |
| `header.channel` | Email, Phone, Portal, or In-Person only when the text itself identifies that mode. “I am writing” could be a letter and is not enough for Email. |
| `policy_details` | Set the whole object to null only when the narrative contains no policy information. If any policy information is present, include all five keys and use null for unsupported leaves. |
| `policy_number` and `policyholder_name` | Use an explicit policy number as written. Infer policyholder identity from “my policy” or another explicit ownership statement only when the speaker is clearly identified; “regarding policy …” alone is insufficient. |
| `coverage_type`, `effective_date`, `expiration_date` | Use Property only if the narrative identifies property/building coverage; the source's hidden `PBI` field is insufficient. Dates must explicitly describe policy validity, not the event. |
| `insured_objects` | Use one Building object for a damaged insured building or dwelling, even if several components (roof, walls, floor) are damaged. Do not create one object per building component. Use null if the notice does not establish an involved insured object. If a separate vehicle or person is clearly insured and involved, add it in first-mention order. |
| Building `object_id`, `make_model`, `year`, `location_address`, `estimated_value` | ID only if explicit and complete. `make_model` is the stated building type (e.g., house, flat, townhouse), not a list of damaged components. `year` is construction year. `estimated_value` is the building's value, not repair cost. Address must describe the insured object's location. |
| `incident_type` | Use the most specific supported enum. Fire in a kitchen → `kitchen_fire`; an explicitly electrical fire → `electrical_fire`; other supported residential fire → `house_fire`. Storm damage → `storm_damage`; burglary/theft → `theft_burglary`; vandalism → `vandalism`. Water leakage → `burst_pipe_flood` **only** when the text supports a burst pipe and flooding; other leaks without a matching category are null. Explain borderline cases. |
| `location_type` | Use `residence_interior`, `residence_exterior`, or another listed category only when the incident location is clear. A property address alone does not establish interior versus exterior. |
| `estimated_damage_amount` | Use an explicitly stated estimate of incident damage or repair cost, in whole dollars if the text states USD. Do not use the insured property's value, deductible, or an unrelated invoice amount. If the document uses another currency or a nonintegral amount that cannot be represented faithfully, use null and note why. |
| `police_report_number` | Use only an explicit police report reference, not a phone number, policy number, or statement that police were contacted. |

The original scorer compares strings after trim/lowercase and compares dates and integers exactly. A wrong non-null date or amount contributes one false positive and one false negative. Do not change label choices to improve a particular model's score.

## Review record and freeze

Use `artifacts/final_eval/annotations_draft.json` as a worksheet. Each row must become `review_status: "approved"` and include `review_method`, `reviewer`, `reviewed_at`, `support`, and notes for uncertain choices. An independent reviewer should check at least 10 of 50 rows; if that is unavailable, perform a separated second pass and state that it is not independent. Check every date, amount, ID, object count, and category on all 50 rows. `scripts/freeze_final_eval.py` validates structural completeness, literal evidence excerpts, review status, and overlap audit before creating a scored dataset. Automated validation does not replace semantic review.
