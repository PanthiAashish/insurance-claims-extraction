"""Produce provisional annotation suggestions with a separate drafting model.

Drafts are never approved references. A reviewer must verify every field and
support excerpt before they can be copied to annotations_draft.json and frozen.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

from claims_schema import CLAIM_SCHEMA
from extraction_utils import schema_errors, write_json

MODEL = 'gpt-4.1-mini'  # distinct from the evaluated GPT-4o condition


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--candidates', type=Path, default=Path('artifacts/final_eval/candidates.json'))
    parser.add_argument('--output', type=Path, default=Path('artifacts/final_eval/model_drafts.json'))
    parser.add_argument('--limit', type=int, help='Stop after this many candidates; rerun to resume.')
    args = parser.parse_args()
    if not os.environ.get('OPENAI_API_KEY'):
        raise SystemExit('OPENAI_API_KEY is required for billable draft calls.')
    candidates = json.loads(args.candidates.read_text())
    candidate_sha256 = hashlib.sha256(args.candidates.read_bytes()).hexdigest()
    if candidates.get('status') != 'annotation_candidates_only':
        raise ValueError('Expected unlabeled candidate file.')
    rows = candidates['candidates']
    if args.limit is not None and args.limit < 1:
        parser.error('--limit must be positive')
    payload = json.loads(args.output.read_text()) if args.output.exists() else {
        'status': 'unreviewed_model_drafts', 'model': MODEL,
        'candidate_file_sha256': candidate_sha256, 'results': []}
    if payload.get('model') != MODEL or payload.get('candidate_file_sha256') != candidate_sha256:
        raise ValueError('Draft file belongs to a different model or source.')
    results = payload['results']
    if [row['source_row_id'] for row in results] != [row['source_row_id'] for row in rows[:len(results)]]:
        raise ValueError('Existing drafts do not match candidate order.')
    from openai import OpenAI, RateLimitError
    client = OpenAI(timeout=90, max_retries=2)
    guide = Path('docs/final_annotation_guide.md').read_text()
    instruction = (
        'You are producing PROVISIONAL insurance-claim reference annotations. '
        'Use only the supplied first-notice text, not outside facts. Follow the annotation guide. '
        'Return a JSON object with ground_truth (matching the schema), support (a dictionary of '
        'flattened non-null field paths to exact excerpts appearing in the text), and annotation_notes. '
        'Every non-null field must have an exact supporting excerpt. If uncertain, use null. '
        'Do not mark the result reviewed or approved.\n\n'
        + guide + '\n\nSchema:\n' + json.dumps(CLAIM_SCHEMA, ensure_ascii=False)
    )
    end = min(args.limit or len(rows), len(rows))
    for row in rows[len(results):end]:
        try:
            response = client.chat.completions.create(
                model=MODEL, temperature=0, max_completion_tokens=2048,
                response_format={'type': 'json_object'},
                messages=[{'role': 'system', 'content': instruction},
                          {'role': 'user', 'content': row['claim_text']}],
            )
        except RateLimitError as error:
            code = getattr(error, 'code', None)
            raise SystemExit(f'Drafting stopped after {len(results)} rows: API rate/quota error ({code}).') from None
        raw = response.choices[0].message.content or ''
        try:
            draft = json.loads(raw)
            errors = schema_errors(draft.get('ground_truth'))
        except (TypeError, ValueError) as error:
            draft, errors = None, [{'message': str(error)}]
        results.append({'source_row_id': row['source_row_id'], 'draft': draft,
                        'schema_errors': errors, 'raw_output': raw,
                        'finish_reason': response.choices[0].finish_reason,
                        'prompt_tokens': response.usage.prompt_tokens,
                        'completion_tokens': response.usage.completion_tokens,
                        'resolved_model': response.model})
        write_json(args.output, payload)
        print(f"Drafted {len(results)}/{len(rows)}; schema errors: {len(errors)}", flush=True)
    print('All suggestions remain unreviewed; do not evaluate models with them.')


if __name__ == '__main__':
    main()
