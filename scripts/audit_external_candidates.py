"""Audit candidate narratives against all existing project data."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

from extraction_utils import load_examples, write_json


def normalize(text: str) -> str:
    return ' '.join(re.findall(r'[a-z0-9]+', text.lower()))


def shingles(text: str, width=5) -> set[tuple[str, ...]]:
    words = normalize(text).split()
    return set(zip(*(words[i:] for i in range(width)))) if len(words) >= width else {tuple(words)}


def jaccard(left: set, right: set) -> float:
    return len(left & right) / len(left | right) if left or right else 1.0


def audit(candidates: list[dict], comparisons: dict[str, list[dict]], threshold=0.8) -> dict:
    if not 0 < threshold <= 1:
        raise ValueError('Threshold must be in (0, 1].')
    candidate_features = [(str(row['source_row_id']), normalize(row['claim_text']), shingles(row['claim_text']))
                          for row in candidates]
    comparison_features = [(name, index, normalize(row['claim_text']), shingles(row['claim_text']))
                           for name, rows in comparisons.items() for index, row in enumerate(rows)]
    flags = []
    best = []
    for cid, normalized, words in candidate_features:
        ranked = []
        for name, index, other, other_words in comparison_features:
            score = jaccard(words, other_words)
            if normalized == other or score >= threshold:
                flags.append({'candidate_id': cid, 'split': name, 'row': index,
                              'exact_normalized': normalized == other,
                              'jaccard_5gram': round(score, 4)})
            ranked.append((score, name, index))
        if ranked:
            score, name, index = max(ranked)
            best.append({'candidate_id': cid, 'closest_split': name, 'closest_row': index,
                         'jaccard_5gram': round(score, 4)})
    within = []
    for i, (left_id, left_norm, left_words) in enumerate(candidate_features):
        for right_id, right_norm, right_words in candidate_features[i+1:]:
            score = jaccard(left_words, right_words)
            if left_norm == right_norm or score >= threshold:
                within.append({'left_id': left_id, 'right_id': right_id,
                               'exact_normalized': left_norm == right_norm,
                               'jaccard_5gram': round(score, 4)})
    return {'method': 'lowercase alphanumeric normalization and 5-word Jaccard',
            'threshold': threshold, 'candidate_count': len(candidates),
            'comparison_counts': {name: len(rows) for name, rows in comparisons.items()},
            'cross_split_flags': flags, 'within_candidate_flags': within,
            'closest_cross_split_match_per_candidate': best,
            'note': 'Flags need manual review; absence of flags does not establish semantic or pretraining independence.'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--candidates', type=Path, default=Path('artifacts/final_eval/candidates.json'))
    parser.add_argument('--output', type=Path, default=Path('reports/final_eval/candidate_overlap_audit.json'))
    parser.add_argument('--threshold', type=float, default=0.8)
    args = parser.parse_args()
    payload = json.loads(args.candidates.read_text())
    if payload.get('status') != 'annotation_candidates_only':
        raise ValueError('Expected unlabeled annotation candidates.')
    comparisons = {
        'cleanlab_30': load_examples('artifacts/dataset.json'),
        'train_v1': load_examples('training_data/train.json'),
        'validation_v1': load_examples('training_data/validation.json'),
        'train_v2': load_examples('training_data_v2/train.json'),
        'validation_v2': load_examples('training_data_v2/validation.json'),
    }
    result = audit(payload['candidates'], comparisons, args.threshold)
    result['candidate_file_sha256'] = hashlib.sha256(args.candidates.read_bytes()).hexdigest()
    write_json(args.output, result)
    print(f"Audited {result['candidate_count']} candidates: "
          f"{len(result['cross_split_flags'])} cross-split and "
          f"{len(result['within_candidate_flags'])} within-set flags")


if __name__ == '__main__':
    main()
