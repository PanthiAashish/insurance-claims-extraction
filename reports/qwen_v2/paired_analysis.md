# Paired analysis for the revised Qwen experiment

Recomputed from the 30 saved base and adapted Qwen responses using the unchanged field scorer. Both models were scored against the same claims. A paired claim bootstrap resampled the same 30 claim indices for both models 10,000 times (seed 43).

| Measure | Base Qwen | Adapted Qwen |
| --- | ---: | ---: |
| Field F1 | 84.39% | 86.31% |
| Claims with exact full answer | 3/30 | 0/30 |
| Wrong-value mismatches | 60 | 57 |
| Missed values | 19 | 14 |
| Extra values | 19 | 10 |

The adapted model's observed gain is **1.92 percentage points**. The paired bootstrap 95% percentile interval for the gain is **−0.26 to +4.20 points**. In 4.2% of bootstrap samples the gain was zero or negative. Because the interval includes zero and the 30-claim set informed data design, this is suggestive rather than strong evidence of generalization.

The most frequent adapted-model mismatch is `insured_objects.*.make_model` (18 occurrences, versus 11 for base Qwen). Object IDs improved (8 versus 16 mismatches); incident location type also improved (7 versus 15). The exact-answer count fell despite better aggregate field F1, showing that the adapter spreads fewer field errors across more claims.

Reproduce with `python3 scripts/analyze_v2_pair.py`. This analysis uses saved predictions only; it does not rerun models.
