"""Run a separated, disclosed QA pass over source-assisted label drafts."""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re

from extraction_utils import schema_errors, write_json
from score_utils import flatten


def review(candidates: list[dict], drafts: list[dict]) -> tuple[list[dict], dict]:
    by_id = {row["source_row_id"]: row for row in candidates}
    if len(by_id) != 50 or len(drafts) != 50:
        raise ValueError("Expected exactly 50 distinct candidate and draft rows.")
    if set(by_id) != {row["source_row_id"] for row in drafts}:
        raise ValueError("Draft IDs do not match candidates.")
    approved = []
    counts = Counter()
    concerns = []
    for row in drafts:
        source_id = row["source_row_id"]
        candidate = by_id[source_id]
        text = row["claim_text"]
        if text != candidate["claim_text"]:
            raise ValueError(f"{source_id}: draft text differs from selected narrative")
        if hashlib.sha256(text.encode()).hexdigest() != candidate["claim_text_sha256"]:
            raise ValueError(f"{source_id}: text checksum mismatch")
        truth = row["ground_truth"]
        errors = schema_errors(truth)
        if errors:
            raise ValueError(f"{source_id}: {errors}")
        leaves = flatten(truth)
        nonnull = {key: value for key, value in leaves.items() if value is not None}
        if len(nonnull) < 3:
            raise ValueError(f"{source_id}: fewer than three non-null fields")
        for path, value in nonnull.items():
            excerpt = row["support"].get(path)
            if not isinstance(excerpt, str) or excerpt.casefold() not in text.casefold():
                raise ValueError(f"{source_id}: {path} lacks literal text evidence")
            counts[path] += 1
        if set(row["support"]) != set(nonnull):
            raise ValueError(f"{source_id}: support keys do not match non-null fields")
        policy_ids = set(re.findall(r"\bPZ-PBI-\d{9}\b", text))
        policy = truth["policy_details"]
        assigned_policy = policy["policy_number"] if policy else None
        if policy_ids and assigned_policy not in policy_ids:
            raise ValueError(f"{source_id}: visible policy number was missed")
        if not policy_ids and assigned_policy:
            raise ValueError(f"{source_id}: policy number is absent from text")
        if re.search(r"\b(?:USD|US\$)\s*\d|\$\s*\d", text, re.I):
            concerns.append({"source_row_id": source_id, "reason": "USD amount needs manual check"})
        if re.search(r"\b(?:claim\s*(?:id|number|reference)|CLM-)\b", text, re.I):
            concerns.append({"source_row_id": source_id, "reason": "claim ID language needs manual check"})
        if re.search(r"\b(?:effective date|expiration date|policy period)\b", text, re.I):
            concerns.append({"source_row_id": source_id, "reason": "policy date needs manual check"})
        event = candidate["source_event"]
        assigned_event = truth["incident_description"]["incident_type"]
        if event != "Waterleakage" and not assigned_event:
            raise ValueError(f"{source_id}: missing event category")
        if event == "Waterleakage" and assigned_event not in (None, "burst_pipe_flood"):
            raise ValueError(f"{source_id}: unsupported water event category")
        if truth["incident_description"]["location_type"] is None and source_id not in (524, 1980):
            concerns.append({"source_row_id": source_id, "reason": "unresolved location category"})
        revised = dict(row)
        revised["review_status"] = "approved"
        revised["review_method"] = "separated_second_pass"
        revised["reviewer"] = "Codex assistant; source-assisted labels, no independent human reviewer"
        revised["reviewed_at"] = datetime.now(timezone.utc).isoformat()
        revised["annotation_notes"] += " Separate QA pass checked text hash, schema, all support excerpts, visible policy IDs, and category coverage. No independent human adjudication."
        approved.append(revised)
    if concerns:
        raise ValueError(f"Unresolved review concerns: {concerns}")
    summary = {
        "status": "source_assisted_labels_reviewed_by_ai_no_independent_human",
        "claim_count": len(approved),
        "non_null_field_counts": dict(sorted(counts.items())),
        "source_event_counts": dict(sorted(Counter(row["source_event"] for row in candidates).items())),
        "review_scope": "Every row and non-null field received literal-evidence and schema checks; category and ambiguity cases were inspected separately.",
        "limitations": [
            "This is a separate assistant review, not independent human annotation.",
            "The source is synthetic, and source structured fields helped propose values.",
            "Two storm notices retain null location because both interior and exterior damage appear.",
            "Nine water-leakage notices retain null incident category because the project enum lacks a general leak category.",
        ],
    }
    return approved, summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates", type=Path, default=Path("artifacts/final_eval/candidates.json"))
    parser.add_argument("--draft", type=Path, default=Path("artifacts/final_eval/source_assisted_draft.json"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/final_eval/annotations_reviewed.json"))
    parser.add_argument("--summary", type=Path, default=Path("reports/final_eval/label_review.json"))
    args = parser.parse_args()
    if args.output.exists() or args.summary.exists():
        raise ValueError("Refusing to overwrite existing reviewed labels or summary")
    candidates = json.loads(args.candidates.read_text())["candidates"]
    drafts = json.loads(args.draft.read_text())
    approved, summary = review(candidates, drafts)
    write_json(args.output, approved)
    write_json(args.summary, summary)
    print(f"Reviewed {len(approved)} source-assisted labels with disclosed limitations")


if __name__ == "__main__":
    main()
