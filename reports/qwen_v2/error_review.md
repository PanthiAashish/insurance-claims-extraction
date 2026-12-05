# Revised Qwen: claim-level error review

This review recomputes errors from the saved raw responses for the same 30 benchmark claims using the unchanged scorer. An indexed object path is grouped as `insured_objects.*`. Counts are field mismatches, not distinct claims. A wrong value is one mismatch but contributes both one false positive and one false negative to F1.

## Per-field mismatch counts

| Field | Base wrong | Base missed | Base extra | Adapted wrong | Adapted missed | Adapted extra |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `header.channel` | 1 | 0 | 0 | 1 | 0 | 0 |
| `header.claim_id` | 0 | 0 | 1 | 0 | 0 | 0 |
| `header.incident_date` | 1 | 0 | 0 | 3 | 0 | 0 |
| `header.report_date` | 0 | 0 | 0 | 0 | 1 | 0 |
| `header.reported_by` | 2 | 0 | 0 | 2 | 1 | 0 |
| `incident_description.estimated_damage_amount` | 2 | 1 | 0 | 2 | 0 | 0 |
| `incident_description.incident_type` | 9 | 0 | 0 | 5 | 0 | 0 |
| `incident_description.location_type` | 15 | 0 | 0 | 7 | 0 | 0 |
| `insured_objects.*.estimated_value` | 2 | 1 | 0 | 3 | 0 | 0 |
| `insured_objects.*.location_address` | 4 | 0 | 1 | 5 | 0 | 2 |
| `insured_objects.*.make_model` | 8 | 1 | 2 | 5 | 11 | 2 |
| `insured_objects.*.object_id` | 3 | 1 | 12 | 6 | 1 | 1 |
| `insured_objects.*.object_type` | 0 | 1 | 2 | 0 | 0 | 5 |
| `insured_objects.*.year` | 1 | 1 | 1 | 2 | 0 | 0 |
| `policy_details.coverage_type` | 0 | 1 | 0 | 0 | 0 | 0 |
| `policy_details.effective_date` | 5 | 0 | 0 | 7 | 0 | 0 |
| `policy_details.expiration_date` | 6 | 0 | 0 | 7 | 0 | 0 |
| `policy_details.policy_number` | 1 | 0 | 0 | 1 | 0 | 0 |
| `policy_details.policyholder_name` | 0 | 12 | 0 | 1 | 0 | 0 |

## Every claim

Counts below show wrong/missed/extra field values for each model. Claim IDs identify benchmark rows; the source narratives and full reference answers remain in the benchmark file.

| # | Claim ID | Base W/M/E | Adapted W/M/E | Adapted errors minus base |
| ---: | --- | ---: | ---: | ---: |
| 1 | CLM-424063 | 3/0/0 | 3/1/0 | +1 |
| 2 | CLM-748422 | 5/0/0 | 5/1/0 | +1 |
| 3 | CLM-255335 | 1/0/3 | 0/1/1 | -2 |
| 4 | CLM-988147 | 4/6/0 | 8/0/0 | -2 |
| 5 | CLM-597471 | 1/1/1 | 0/1/0 | -2 |
| 6 | CLM-509317 | 1/0/1 | 1/1/0 | +0 |
| 7 | CLM-860535 | 3/0/0 | 2/1/0 | +0 |
| 8 | CLM-699674 | 3/0/1 | 3/1/0 | +0 |
| 9 | CLM-531517 | 2/0/0 | 2/0/1 | +1 |
| 10 | CLM-692408 | 3/0/1 | 3/0/0 | -1 |
| 11 | CLM-884860 | 0/0/0 | 0/0/1 | +1 |
| 12 | CLM-462584 | 0/0/4 | 1/0/1 | -2 |
| 13 | CLM-834090 | 2/2/1 | 2/1/0 | -2 |
| 14 | CLM-696349 | 2/0/1 | 1/1/0 | -1 |
| 15 | CLM-405338 | 3/1/0 | 1/0/0 | -3 |
| 16 | CLM-741209 | 0/0/0 | 2/0/0 | +2 |
| 17 | CLM-512907 | 2/0/0 | 1/1/0 | +0 |
| 18 | CLM-624817 | 1/1/0 | 2/0/0 | +0 |
| 19 | CLM-205311 | 2/0/1 | 2/1/0 | +0 |
| 20 | CLM-930672 | 3/1/0 | 1/1/0 | -2 |
| 21 | CLM-144512 | 0/0/0 | 0/1/0 | +1 |
| 22 | CLM-772093 | 2/0/0 | 2/0/0 | +0 |
| 23 | CLM-390871 | 1/0/1 | 1/0/0 | -1 |
| 24 | CLM-551092 | 3/1/1 | 1/0/0 | -4 |
| 25 | CLM-229871 | 1/2/0 | 1/0/0 | -2 |
| 26 | (absent in reference) | 1/0/1 | 1/0/3 | +2 |
| 27 | CLM-320198 | 1/1/0 | 1/0/0 | -1 |
| 28 | CLM-440882 | 2/1/2 | 2/0/3 | +0 |
| 29 | CLM-773011 | 5/1/0 | 6/0/0 | +0 |
| 30 | CLM-664028 | 3/1/0 | 2/1/0 | -1 |

## Diagnostic comparisons

The largest change by field is in object details. These examples use the scorer's strict value comparison; they should be read alongside each source narrative before judging whether a model or reference is substantively wrong.

- `insured_objects.*.make_model`, claim 2 (CLM-748422): base []; adapted [["insured_objects.0.make_model", "missed", null, "townhouse"]].
- `insured_objects.*.object_id`, claim 3 (CLM-255335): base [["insured_objects.0.object_id", "hallucinated", "prop-123456", null]]; adapted [].
- `incident_description.location_type`, claim 6 (CLM-509317): base [["incident_description.location_type", "wrong_value", "residential_street", "residence_exterior"]]; adapted [].

## Interpretation

Across all claims, base Qwen made 60 wrong-value, 19 missed-value, and 19 extra-value mismatches. Adapted Qwen made 57, 14, and 10, respectively. Object IDs and incident location type improved, while object make/model mismatches increased. The adapted model had zero exact full-claim answers versus three for base Qwen, despite higher pooled field F1. Some strict-format mismatches and questionable reference details were already noted in the earlier review; this review preserves the original benchmark and scoring rules.

Manual spot checks against the source narratives support these three diagnostics: claim 2 explicitly calls the insured building a townhouse, which the adapted model missed; claim 3 does not state the object ID invented by base Qwen; and claim 6 describes a fall at the entrance to a residential property, consistent with the reference location category chosen by the adapted model. These are illustrative checks, not a manual audit of all 30 references.

Reproduce with `python3 scripts/build_v2_error_review.py`. This reads saved predictions only and makes no model or API calls.
