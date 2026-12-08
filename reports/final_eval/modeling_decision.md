# Modeling decision after the final evaluation

**Decision:** retain the completed V2 QLoRA adapter as the project's adapted-Qwen result and publish its comparison with base Qwen and GPT-4o. Do not use the inspected 50-claim final set to select another checkpoint or revise this reported primary score.

The original 30-claim development comparison showed a small adapted-minus-base field-F1 gain of 1.92 points, with a paired interval crossing zero. The newly frozen 50-claim synthetic first-notice set showed a larger gain: base Qwen 55.40% field F1, adapted Qwen 68.32%, and GPT-4o 86.10%. The adapted-minus-base paired interval was +9.61 to +16.11 points. The adaptation reduced extra non-null field mismatches from 326 to 241 and wrong-value mismatches from 57 to 21. This is a useful improvement on a different synthetic source, while GPT-4o remains the accuracy reference.

The [15-narrative review](error_review.md) identifies the next controlled experiment: strengthen building-type and object-detail extraction while preserving the adapter's reduction in unsupported identifiers and amounts. I would vary one training-data factor at a time, choose checkpoints using synthetic validation data, and evaluate the resulting model on a newly frozen set. A separate data-size study can use the existing two 1,000/200 corpora as a starting point. The verified V2 adapter and saved raw outputs provide a reproducible baseline for those extensions.

The current result also defines the operating tradeoff. On the matched RTX A6000 setup, adapted Qwen averaged 13.51 seconds per claim versus 7.88 for base Qwen. The [cost model](cost_accounting.json) estimates sequential inference at $2.59 versus $1.51 per 1,000 claims, excluding model loading and pod idle time. These measurements support a deliberate choice between higher field accuracy and greater local inference time; they are not actual provider invoices.

The original frozen references, model outputs, [paired analysis](paired_analysis.json), and [post hoc label sensitivity](label_sensitivity.json) remain unchanged. This memo records the decision made from the completed final evaluation, not a new model run.
