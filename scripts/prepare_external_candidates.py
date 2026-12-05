"""Select independent GNOTHEIA FNOL narratives for human annotation.

This produces annotation candidates, not evaluation labels. Do not pass its
output to model evaluation until references have been independently reviewed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

SOURCE_URL = 'https://huggingface.co/datasets/gratex/GNOTHEIA-synthetic-insurance-dataset-v2'
SOURCE_REVISION = 'deaf8028cf6de823d8edbe229202a625d58bd793'
SOURCE_SHA256 = 'd9f14419b47923656c8a5d10e37e49977bd28d4b903f638c8ea7f2e732db7cfb'
EVENTS = ('Fire', 'Waterleakage', 'Storm', 'Burglary', 'Vandalism')
EXCLUDED_SOURCE_ROWS = {
    2275: 'First-notice text contains a generation transcript and editing instructions before the claim narrative.',
    1466: 'First notice simultaneously calls the loss site a restaurant and a private dwelling, making the location reference ambiguous.',
}


def select_candidates(rows: list[dict], per_event: int = 10) -> list[dict]:
    buckets = {event: [] for event in EVENTS}
    for row in rows:
        if row['id'] in EXCLUDED_SOURCE_ROWS:
            continue
        data = row['data']
        event = data['claim']['lossEvent']
        if event not in buckets or data['policy']['product'] != 'PBI':
            continue
        documents = [doc for doc in data['contextDocuments']
                     if doc['documentType'] == 'first_notice_of_loss']
        if len(documents) != 1:
            continue
        narrative = documents[0]['extractedDocumentContent'].strip()
        if not narrative:
            continue
        buckets[event].append({
            'source_row_id': row['id'],
            'source_claim_id': data['claim']['claimId'],
            'source_event': event,
            'source_product': 'PBI',
            'claim_text': narrative,
            'claim_text_sha256': hashlib.sha256(narrative.encode()).hexdigest(),
        })
    result = []
    for event in EVENTS:
        ranked = sorted(buckets[event], key=lambda item: hashlib.sha256(
            f"final-eval-v1:{item['source_row_id']}".encode()).hexdigest())
        if len(ranked) < per_event:
            raise ValueError(f'{event}: only {len(ranked)} eligible narratives')
        result.extend(ranked[:per_event])
    if len({row['claim_text_sha256'] for row in result}) != len(result):
        raise ValueError('Selected narratives include an exact duplicate.')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True, help='Downloaded pinned data.parquet')
    parser.add_argument('--output', type=Path, default=Path('artifacts/final_eval/candidates.json'))
    parser.add_argument('--per-event', type=int, default=10)
    args = parser.parse_args()
    if args.per_event < 1:
        parser.error('--per-event must be positive')
    import pyarrow.parquet as parquet
    source_sha256 = hashlib.sha256(args.source.read_bytes()).hexdigest()
    if source_sha256 != SOURCE_SHA256:
        raise ValueError(f'Source file differs from pinned revision: {source_sha256}')
    rows = parquet.read_table(args.source).to_pylist()
    candidates = select_candidates(rows, args.per_event)
    payload = {
        'status': 'annotation_candidates_only',
        'source_url': SOURCE_URL,
        'source_revision': SOURCE_REVISION,
        'source_file_sha256': source_sha256,
        'source_license': 'Apache-2.0',
        'source_is_synthetic': True,
        'selection': {'method': 'SHA-256 rank within five source loss events among PBI building-policy claims after documented text-quality exclusions',
                      'per_event': args.per_event, 'event_counts': dict(Counter(
                          row['source_event'] for row in candidates)),
                      'excluded_source_rows': EXCLUDED_SOURCE_ROWS},
        'annotation_warning': 'Candidate rows have no project-schema references. Source structured fields can suggest values but every label requires evidence in claim_text; no source metadata enters model input.',
        'candidates': candidates,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + '\n')
    print(f'Saved {len(candidates)} unlabeled candidates to {args.output}')


if __name__ == '__main__':
    main()
