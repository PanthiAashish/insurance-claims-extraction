"""Post hoc sensitivity check for two explicit policyholder-name references.

The frozen dataset and primary results remain unchanged. See the narrative
review for the text supporting these two alternate labels.
"""

import copy
import json
from pathlib import Path

from analyze_v2_pair import paired_summary
from extraction_utils import check_run, load_examples, validate_output, write_json
from score_utils import aggregate, score_example


ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "artifacts/final_eval/frozen/dataset.json"
RUN_DIR = ROOT / "reports/final_eval"
CORRECTIONS = {
    18: "SYN-Given-16 SYN-Family-94",
    33: "SYN-Given-16 SYN-Family-94",
}


def main():
    frozen = load_examples(DATASET)
    alternate = copy.deepcopy(frozen)
    for index, name in CORRECTIONS.items():
        assert alternate[index]["ground_truth"]["policy_details"]["policyholder_name"] is None
        alternate[index]["ground_truth"]["policy_details"]["policyholder_name"] = name

    primary_scores = {}
    alternate_scores = {}
    for model in ("gpt4o", "qwen", "qwen_finetuned"):
        payload = json.loads((RUN_DIR / f"{model}_results.json").read_text())
        check_run(payload, frozen)
        assert payload["metadata"]["status"] == "complete" and len(payload["results"]) == 50
        predictions = [validate_output(row["raw_output"])["prediction"] or {}
                       for row in payload["results"]]
        primary_scores[model] = [score_example(prediction, row["ground_truth"])
                                 for prediction, row in zip(predictions, frozen)]
        alternate_scores[model] = [score_example(prediction, row["ground_truth"])
                                   for prediction, row in zip(predictions, alternate)]

    result = {
        "status": "post hoc sensitivity; frozen primary labels and scores unchanged",
        "corrections": [{"example_index": i, "field": "policy_details.policyholder_name",
                         "alternate_value": name} for i, name in CORRECTIONS.items()],
        "primary_field_f1": {model: aggregate(rows)["field_f1"]
                             for model, rows in primary_scores.items()},
        "alternate_field_f1": {model: aggregate(rows)["field_f1"]
                               for model, rows in alternate_scores.items()},
        "primary_paired_gain_points": paired_summary(
            primary_scores["qwen"], primary_scores["qwen_finetuned"]
        )["gain_percentage_points"],
        "alternate_paired": paired_summary(
            alternate_scores["qwen"], alternate_scores["qwen_finetuned"]
        ),
    }
    output = RUN_DIR / "label_sensitivity.json"
    write_json(output, result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
