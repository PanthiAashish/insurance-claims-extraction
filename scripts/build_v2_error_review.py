"""Build a reproducible claim and field error review from saved v2 outputs."""

import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from extraction_utils import validate_output
from score_utils import score_example

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/qwen_v2"
examples = json.loads((ROOT / "artifacts/dataset.json").read_text())


def load(model):
    rows = json.loads((OUT / f"{model}_results.json").read_text())["results"]
    assert len(rows) == len(examples) == 30
    return [validate_output(row["raw_output"])["prediction"] or {} for row in rows]


predictions = {"base": load("qwen"), "adapted": load("qwen_finetuned")}
scores = {model: [score_example(pred, row["ground_truth"])
                  for pred, row in zip(preds, examples)]
          for model, preds in predictions.items()}


def field(path):
    return re.sub(r"\.\d+(?=\.|$)", ".*", path)


counts = defaultdict(lambda: defaultdict(Counter))
for model, rows in scores.items():
    for score in rows:
        for path, kind, _, _ in score["mismatches"]:
            counts[field(path)][model][kind] += 1

lines = ["# Revised Qwen: claim-level error review", "",
         "This review recomputes errors from the saved raw responses for the same 30 benchmark claims using the unchanged scorer. An indexed object path is grouped as `insured_objects.*`. Counts are field mismatches, not distinct claims. A wrong value is one mismatch but contributes both one false positive and one false negative to F1.", "",
         "## Per-field mismatch counts", "",
         "| Field | Base wrong | Base missed | Base extra | Adapted wrong | Adapted missed | Adapted extra |",
         "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
for path in sorted(counts):
    b, a = counts[path]["base"], counts[path]["adapted"]
    lines.append(f"| `{path}` | {b['wrong_value']} | {b['missed']} | {b['hallucinated']} | "
                 f"{a['wrong_value']} | {a['missed']} | {a['hallucinated']} |")

lines += ["", "## Every claim", "",
          "Counts below show wrong/missed/extra field values for each model. Claim IDs identify benchmark rows; the source narratives and full reference answers remain in the benchmark file.", "",
          "| # | Claim ID | Base W/M/E | Adapted W/M/E | Adapted errors minus base |",
          "| ---: | --- | ---: | ---: | ---: |"]
for i, row in enumerate(examples):
    vals = []
    for model in ("base", "adapted"):
        c = Counter(kind for _, kind, _, _ in scores[model][i]["mismatches"])
        vals.append((c["wrong_value"], c["missed"], c["hallucinated"]))
    claim_id = row['ground_truth']['header']['claim_id'] or '(absent in reference)'
    lines.append(f"| {i + 1} | {claim_id} | "
                 f"{'/'.join(map(str, vals[0]))} | {'/'.join(map(str, vals[1]))} | "
                 f"{sum(vals[1]) - sum(vals[0]):+d} |")

lines += ["", "## Diagnostic comparisons", "",
          "The largest change by field is in object details. These examples use the scorer's strict value comparison; they should be read alongside each source narrative before judging whether a model or reference is substantively wrong.", ""]
for target in ("insured_objects.*.make_model", "insured_objects.*.object_id",
               "incident_description.location_type"):
    candidates = []
    for i, row in enumerate(examples):
        base_m = [m for m in scores["base"][i]["mismatches"] if field(m[0]) == target]
        adapt_m = [m for m in scores["adapted"][i]["mismatches"] if field(m[0]) == target]
        if len(base_m) != len(adapt_m):
            candidates.append((i, base_m, adapt_m))
    if not candidates:
        continue
    prefer_adapted = target.endswith("make_model")
    candidates.sort(key=lambda x: (len(x[2]) - len(x[1])) * (1 if prefer_adapted else -1), reverse=True)
    i, base_m, adapt_m = candidates[0]
    claim = examples[i]["ground_truth"]["header"]["claim_id"]
    lines.append(f"- `{target}`, claim {i + 1} ({claim}): base "
                 f"{json.dumps(base_m, ensure_ascii=False)}; adapted "
                 f"{json.dumps(adapt_m, ensure_ascii=False)}.")

totals = {model: Counter(kind for score in rows for _, kind, _, _ in score["mismatches"])
          for model, rows in scores.items()}
lines += ["", "## Interpretation", "",
          f"Across all claims, base Qwen made {totals['base']['wrong_value']} wrong-value, "
          f"{totals['base']['missed']} missed-value, and {totals['base']['hallucinated']} extra-value mismatches. "
          f"Adapted Qwen made {totals['adapted']['wrong_value']}, {totals['adapted']['missed']}, "
          f"and {totals['adapted']['hallucinated']}, respectively. "
          "Object IDs and incident location type improved, while object make/model mismatches increased. "
          "The adapted model had zero exact full-claim answers versus three for base Qwen, despite higher pooled field F1. "
          "Some strict-format mismatches and questionable reference details were already noted in the earlier review; this review preserves the original benchmark and scoring rules.", "",
          "Manual spot checks against the source narratives support these three diagnostics: claim 2 explicitly calls the insured building a townhouse, which the adapted model missed; claim 3 does not state the object ID invented by base Qwen; and claim 6 describes a fall at the entrance to a residential property, consistent with the reference location category chosen by the adapted model. These are illustrative checks, not a manual audit of all 30 references.", "",
          "Reproduce with `python3 scripts/build_v2_error_review.py`. This reads saved predictions only and makes no model or API calls.", ""]
(OUT / "error_review.md").write_text("\n".join(lines))
print(f"Wrote {OUT / 'error_review.md'}")
