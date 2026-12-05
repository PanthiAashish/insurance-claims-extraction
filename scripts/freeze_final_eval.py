"""Freeze reviewed candidate annotations into a scored evaluation dataset."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from audit_external_candidates import audit
from extraction_utils import content_hash, load_examples, schema_errors, write_json
from score_utils import flatten


def build_frozen_dataset(candidates: list[dict], annotations: list[dict], comparisons: dict) -> tuple[list, dict]:
    by_id = {str(row['source_row_id']): row for row in candidates}
    if len(by_id) != len(candidates) or len(annotations) != len(candidates):
        raise ValueError('Every candidate must have exactly one annotation.')
    by_annotation = {str(row['source_row_id']): row for row in annotations}
    if len(by_annotation) != len(annotations) or set(by_annotation) != set(by_id):
        raise ValueError('Annotations must match candidate IDs exactly once.')
    dataset = []
    review = []
    for cid, candidate in by_id.items():
        item = by_annotation[cid]
        truth = item.get('ground_truth')
        errors = schema_errors(truth)
        if errors:
            raise ValueError(f'{cid}: invalid reference: {errors}')
        if item.get('review_status') != 'approved':
            raise ValueError(f'{cid}: reference has not been approved')
        if item.get('review_method') not in ('independent', 'separated_second_pass'):
            raise ValueError(f'{cid}: review method is missing')
        if not item.get('reviewer') or not item.get('reviewed_at'):
            raise ValueError(f'{cid}: reviewer and review time are required')
        support = item.get('support', {})
        if not isinstance(support, dict):
            raise ValueError(f'{cid}: support must be a path-to-quoted-text object')
        leaves = flatten(truth)
        if sum(value is not None for value in leaves.values()) < 3:
            raise ValueError(f'{cid}: fewer than three supported non-null fields; check annotation completeness')
        for path, value in leaves.items():
            if value is None:
                continue
            quote = support.get(path)
            if not isinstance(quote, str) or not quote.strip():
                raise ValueError(f'{cid}: non-null {path} has no supporting quote')
            if quote.strip().casefold() not in candidate['claim_text'].casefold():
                raise ValueError(f'{cid}: support quote for {path} is absent from narrative')
        dataset.append({'claim_text': candidate['claim_text'], 'ground_truth': truth})
        review.append({'source_row_id': candidate['source_row_id'],
                       'review_method': item['review_method'], 'reviewer': item['reviewer'],
                       'reviewed_at': item['reviewed_at'], 'support': support,
                       'annotation_notes': item.get('annotation_notes', '')})
    overlap = audit(candidates, comparisons)
    if overlap['cross_split_flags'] or overlap['within_candidate_flags']:
        raise ValueError('Similarity flags require documented resolution before freeze.')
    candidate_answers = {content_hash(row['ground_truth']) for row in dataset}
    for name, rows in comparisons.items():
        existing_answers = {content_hash(row['ground_truth']) for row in rows}
        if candidate_answers & existing_answers:
            raise ValueError(f'Exact reference-answer overlap with {name} requires review.')
    return dataset, {'review': review, 'overlap_audit': overlap}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--candidates', type=Path, default=Path('artifacts/final_eval/candidates.json'))
    parser.add_argument('--annotations', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, default=Path('artifacts/final_eval/frozen'))
    args = parser.parse_args()
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise ValueError('Freeze destination is nonempty. Preserve it and choose a new path.')
    candidates_file = json.loads(args.candidates.read_text())
    if candidates_file.get('status') != 'annotation_candidates_only':
        raise ValueError('Expected annotation candidates, not an evaluation dataset.')
    annotations = json.loads(args.annotations.read_text())
    comparisons = {
        'cleanlab_30': load_examples('artifacts/dataset.json'),
        'train_v1': load_examples('training_data/train.json'),
        'validation_v1': load_examples('training_data/validation.json'),
        'train_v2': load_examples('training_data_v2/train.json'),
        'validation_v2': load_examples('training_data_v2/validation.json'),
    }
    dataset, review = build_frozen_dataset(candidates_file['candidates'], annotations, comparisons)
    manifest = {
        'status': 'frozen_before_model_inference',
        'frozen_at_utc': datetime.now(timezone.utc).isoformat(),
        'source_url': candidates_file['source_url'],
        'source_revision': candidates_file['source_revision'],
        'source_file_sha256': candidates_file['source_file_sha256'],
        'candidate_file_sha256': hashlib.sha256(args.candidates.read_bytes()).hexdigest(),
        'annotation_file_sha256': hashlib.sha256(args.annotations.read_bytes()).hexdigest(),
        'dataset_content_sha256': content_hash(dataset),
        'claim_count': len(dataset),
        'synthetic_source': True,
        'review_methods': sorted(set(row['review_method'] for row in review['review'])),
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_json(args.output_dir / 'dataset.json', dataset)
    write_json(args.output_dir / 'manifest.json', manifest)
    write_json(args.output_dir / 'review_and_overlap.json', review)
    print(f"Frozen {len(dataset)} labeled claims with hash {manifest['dataset_content_sha256']}")


if __name__ == '__main__':
    main()
