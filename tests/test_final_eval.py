"""Guard new-set evaluation and paired analysis against stale data."""

import copy
import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from analyze_v2_pair import load_scores, paired_summary
from audit_external_candidates import audit
from account_final_eval import account
from evaluate_finetuned_qwen import verify_evaluation_separation
from freeze_final_eval import build_frozen_dataset
from extraction_utils import content_hash, load_examples
from review_source_assisted_labels import review

ROOT = Path(__file__).resolve().parents[1]


class FinalEvaluationTests(unittest.TestCase):
    def test_frozen_external_set_matches_reviewed_source_and_manifest(self):
        folder = ROOT / 'artifacts/final_eval'
        candidate_file = json.loads((folder / 'candidates.json').read_text())
        candidates = candidate_file['candidates']
        drafts = json.loads((folder / 'source_assisted_draft.json').read_text())
        approved, summary = review(candidates, drafts)
        frozen = load_examples(folder / 'frozen/dataset.json')
        manifest = json.loads((folder / 'frozen/manifest.json').read_text())
        self.assertEqual(len(approved), len(frozen))
        self.assertEqual(len(frozen), 50)
        self.assertEqual(content_hash(frozen), manifest['dataset_content_sha256'])
        self.assertEqual(set(summary['source_event_counts'].values()), {10})
        self.assertFalse(set(candidate_file['selection']['excluded_source_rows']) &
                         {row['source_row_id'] for row in candidates})

    def test_adapter_accepts_separate_new_set_and_rejects_train_overlap(self):
        train = load_examples(ROOT / 'training_data_v2/train.json')
        validation = load_examples(ROOT / 'training_data_v2/validation.json')
        examples = load_examples(ROOT / 'artifacts/dataset.json')
        summary = {'train_sha256': content_hash(train), 'validation_sha256': content_hash(validation)}
        verify_evaluation_separation(summary, examples, train, validation)
        with self.assertRaisesRegex(ValueError, 'overlap'):
            verify_evaluation_separation(summary, [train[0]], train, validation)
        with self.assertRaisesRegex(ValueError, 'does not match'):
            verify_evaluation_separation({**summary, 'train_sha256': 'wrong'}, examples, train, validation)

    def test_paired_loader_rejects_old_run_with_different_dataset(self):
        examples = load_examples(ROOT / 'artifacts/dataset.json')
        changed = copy.deepcopy(examples)
        changed[0]['claim_text'] += ' A new independent sentence.'
        run = ROOT / 'reports/qwen_v2/qwen_results.json'
        with self.assertRaisesRegex(ValueError, 'dataset_sha256'):
            load_scores(run, changed)

    def test_paired_summary_preserves_recorded_v2_result(self):
        examples = load_examples(ROOT / 'artifacts/dataset.json')
        run = ROOT / 'reports/qwen_v2'
        base = load_scores(run / 'qwen_results.json', examples)
        adapted = load_scores(run / 'qwen_finetuned_results.json', examples)
        result = paired_summary(base, adapted)
        self.assertEqual(result['gain_percentage_points'], 1.92)
        self.assertEqual(result['paired_bootstrap']['interval_95_percentage_points'], [-0.26, 4.2])

    def test_near_duplicate_audit_flags_candidate_and_training_match(self):
        candidate = [{'source_row_id': 1, 'claim_text': 'A burst pipe flooded the kitchen and damaged the wooden floor.'}]
        comparison = {'train': [{'claim_text': 'A burst pipe flooded the kitchen and damaged the wooden floor.'}]}
        result = audit(candidate, comparison)
        self.assertEqual(len(result['cross_split_flags']), 1)
        self.assertTrue(result['cross_split_flags'][0]['exact_normalized'])

    def test_freeze_requires_narrative_support_and_review(self):
        candidates = [{'source_row_id': 7,
                       'claim_text': 'Alex Example reports vandalism under policy POL-123456789.'}]
        truth = {
            'header': {'claim_id': None, 'report_date': None, 'incident_date': None,
                       'reported_by': 'Alex Example', 'channel': None},
            'policy_details': {'policy_number': 'POL-123456789', 'policyholder_name': None,
                               'coverage_type': None, 'effective_date': None, 'expiration_date': None},
            'insured_objects': None,
            'incident_description': {'incident_type': 'vandalism', 'location_type': None,
                                     'estimated_damage_amount': None, 'police_report_number': None},
        }
        item = {'source_row_id': 7, 'ground_truth': truth, 'review_status': 'approved',
                'review_method': 'separated_second_pass', 'reviewer': 'test reviewer',
                'reviewed_at': '2026-12-04',
                'support': {'header.reported_by': 'Alex Example',
                            'policy_details.policy_number': 'POL-123456789',
                            'incident_description.incident_type': 'vandalism'}}
        dataset, _ = build_frozen_dataset(candidates, [item], {})
        self.assertEqual(dataset[0]['ground_truth'], truth)
        missing = copy.deepcopy(item)
        del missing['support']['incident_description.incident_type']
        with self.assertRaisesRegex(ValueError, 'no supporting quote'):
            build_frozen_dataset(candidates, [missing], {})
        unreviewed = {**item, 'review_status': 'draft'}
        with self.assertRaisesRegex(ValueError, 'not been approved'):
            build_frozen_dataset(candidates, [unreviewed], {})

    def test_cost_accounting_requires_same_complete_claim_set(self):
        examples = load_examples(ROOT / 'artifacts/dataset.json')
        run = ROOT / 'reports/qwen_v2'
        runs = {name: json.loads((run / f'{name}_results.json').read_text())
                for name in ('gpt4o', 'qwen', 'qwen_finetuned')}
        result = account(examples, runs, input_rate=2.5, cached_rate=1.25,
                         output_rate=10, gpu_hourly_rate=0.74,
                         rate_date='2026-10-05', gpu_rate_source='test historical rate')
        self.assertEqual(result['api_token_totals']['prompt'], 81831)
        changed = copy.deepcopy(examples)
        changed[0]['claim_text'] += ' Different claim.'
        with self.assertRaisesRegex(ValueError, 'dataset_sha256'):
            account(changed, runs, input_rate=2.5, cached_rate=1.25,
                    output_rate=10, gpu_hourly_rate=0.74,
                    rate_date='2026-10-05', gpu_rate_source='test historical rate')


if __name__ == '__main__':
    unittest.main()
