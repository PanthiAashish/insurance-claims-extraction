"""Extract only obvious literal annotation suggestions from candidate text."""

import argparse
import json
import re
from collections import Counter
from pathlib import Path

from extraction_utils import write_json

POLICY = re.compile(r'\bPZ-PBI-\d{9}\b')
REPORTER_PATTERNS = (
    re.compile(r'\b[Mm]y name is (SYN-Given-\d+ SYN-Family-\d+)\b'),
    re.compile(r'\b[Tt]his is (SYN-Given-\d+ SYN-Family-\d+)\b'),
    re.compile(r'\bI, (SYN-Given-\d+ SYN-Family-\d+)\b'),
)


def suggest(text: str) -> dict:
    values = {}
    policy = POLICY.search(text)
    if policy:
        values['policy_details.policy_number'] = {
            'value': policy.group(), 'support': policy.group(),
            'note': 'Literal policy identifier; check whether this is the policy for the reported loss.'}
    for pattern in REPORTER_PATTERNS:
        reporter = pattern.search(text)
        if reporter:
            values['header.reported_by'] = {
                'value': reporter.group(1), 'support': reporter.group(),
                'note': 'Literal self-identification; check whether this person actually submitted the notice.'}
            break
    return values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--candidates', type=Path, default=Path('artifacts/final_eval/candidates.json'))
    parser.add_argument('--output', type=Path, default=Path('artifacts/final_eval/literal_suggestions.json'))
    args = parser.parse_args()
    candidates = json.loads(args.candidates.read_text())
    if candidates.get('status') != 'annotation_candidates_only':
        raise ValueError('Expected unreviewed candidates.')
    rows = [{'source_row_id': row['source_row_id'], 'suggestions': suggest(row['claim_text'])}
            for row in candidates['candidates']]
    counts = Counter(field for row in rows for field in row['suggestions'])
    write_json(args.output, {'status': 'unreviewed_literal_suggestions',
                             'method': 'strict regular expressions over claim_text only',
                             'field_counts': dict(counts), 'rows': rows})
    print(f'Saved unreviewed suggestions for {len(rows)} rows: {dict(counts)}')


if __name__ == '__main__':
    main()
