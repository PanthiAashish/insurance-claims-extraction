"""Create an unreviewed annotation worksheet from external candidates."""

import argparse
import json
from pathlib import Path

from extraction_utils import write_json


def blank_reference():
    return {
        'header': {'claim_id': None, 'report_date': None, 'incident_date': None,
                   'reported_by': None, 'channel': None},
        'policy_details': None,
        'insured_objects': None,
        'incident_description': {'incident_type': None, 'location_type': None,
                                 'estimated_damage_amount': None, 'police_report_number': None},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--candidates', type=Path, default=Path('artifacts/final_eval/candidates.json'))
    parser.add_argument('--output', type=Path, default=Path('artifacts/final_eval/annotations_draft.json'))
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError('Refusing to overwrite annotation work.')
    source = json.loads(args.candidates.read_text())
    if source.get('status') != 'annotation_candidates_only':
        raise ValueError('Expected unannotated candidate file.')
    worksheet = [
        {'source_row_id': row['source_row_id'], 'claim_text': row['claim_text'],
         'ground_truth': blank_reference(), 'support': {},
         'annotation_notes': 'Fill only from claim_text; explain null and ambiguous fields.',
         'review_status': 'draft', 'review_method': None, 'reviewer': None,
         'reviewed_at': None}
        for row in source['candidates']
    ]
    write_json(args.output, worksheet)
    print(f'Saved {len(worksheet)} unreviewed annotation worksheets to {args.output}')


if __name__ == '__main__':
    main()
