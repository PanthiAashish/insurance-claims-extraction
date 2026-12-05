"""Check v2 label support, date arithmetic, and held-out layout isolation."""

import json
import re
import unittest
from datetime import date, datetime, timedelta
from pathlib import Path

from extraction_utils import content_hash, file_hash, load_examples, schema_errors
from generate_training_data_v2 import TRAIN_STYLES, VALIDATION_STYLES, generate
from train_qwen import check_splits


class VariedCorpusTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.splits, cls.provenance = generate(1000, 200, seed=43)

    def test_reproducibility_schema_and_layout_isolation(self):
        self.assertEqual((self.splits, self.provenance), generate(1000, 200, seed=43))
        self.assertTrue(set(TRAIN_STYLES).isdisjoint(VALIDATION_STYLES))
        for name, expected in [('train', TRAIN_STYLES), ('validation', VALIDATION_STYLES)]:
            self.assertEqual({m['style'] for m in self.provenance[name]}, set(expected))
            for row, meta in zip(self.splits[name], self.provenance[name]):
                self.assertEqual(schema_errors(row['ground_truth']), [])
                self.assertEqual(row['ground_truth']['header']['claim_id'], meta['claim_id'])
        check_splits(self.splits['train'], self.splits['validation'], [])
        with self.assertRaisesRegex(ValueError, 'narratives overlap'):
            check_splits(self.splits['train'], self.splits['validation'], [self.splits['train'][0]])

    def test_dates_can_be_recovered_from_text(self):
        for split, rows in self.splits.items():
            for row, meta in zip(rows, self.provenance[split]):
                text, truth = row['claim_text'], row['ground_truth']
                h, p = truth['header'], truth['policy_details']
                mode = meta['date_mode']
                if mode == 'unanchored':
                    self.assertIsNone(h['report_date'])
                    self.assertIsNone(h['incident_date'])
                    self.assertIn('not recorded', text)
                    self.assertIn('incident happened yesterday', text)
                else:
                    report = date.fromisoformat(h['report_date'])
                    incident = date.fromisoformat(h['incident_date'])
                    if mode == 'relative':
                        self.assertIn(report.isoformat(), text)
                        days = next(days for phrase, days in [('today', 0), ('yesterday', 1), ('two days ago', 2), ('one week ago', 7)] if f'incident happened {phrase}.' in text)
                        self.assertEqual(incident, report - timedelta(days=days))
                    elif mode == 'day_first':
                        found = {datetime.strptime(s, '%d/%m/%Y').date() for s in re.findall(r'\b\d{2}/\d{2}/\d{4}\b', text)}
                        self.assertTrue({report, incident} <= found)
                        self.assertIn('DD/MM/YYYY', text)
                    elif mode == 'written':
                        found = {datetime.strptime(s, '%B %d, %Y').date() for s in re.findall(r'\b[A-Z][a-z]+ \d{2}, \d{4}\b', text)}
                        self.assertTrue({report, incident} <= found)
                    else:
                        self.assertIn(report.isoformat(), text)
                        self.assertIn(incident.isoformat(), text)
                if p and meta['policy_mode'] in ('duration', 'expired'):
                    # Derive the end from the actual rendered start, not its label.
                    start = date.fromisoformat(re.search(r'It began on (\d{4}-\d{2}-\d{2})', text)[1])
                    end = start.replace(year=start.year + 1) - timedelta(days=1)
                    self.assertEqual(p['effective_date'], start.isoformat())
                    self.assertEqual(p['expiration_date'], end.isoformat())
                    if meta['policy_mode'] == 'expired' and h['incident_date']:
                        self.assertLess(end, date.fromisoformat(h['incident_date']))
                elif p:
                    pattern, fmt = (r'\b\d{2}/\d{2}/\d{4}\b', '%d/%m/%Y') if mode == 'day_first' else ((r'\b[A-Z][a-z]+ \d{2}, \d{4}\b', '%B %d, %Y') if mode == 'written' else (r'\b\d{4}-\d{2}-\d{2}\b', '%Y-%m-%d'))
                    found = {datetime.strptime(s, fmt).date() for s in re.findall(pattern, text)}
                    self.assertTrue({date.fromisoformat(p['effective_date']), date.fromisoformat(p['expiration_date'])} <= found)

    def test_names_objects_and_money_have_textual_support(self):
        seen_missing = seen_multiple = seen_self = seen_unknown_holder = 0
        for split, rows in self.splits.items():
            for row, meta in zip(rows, self.provenance[split]):
                text, truth = row['claim_text'], row['ground_truth']
                h, p, objects, d = (truth[k] for k in ('header', 'policy_details', 'insured_objects', 'incident_description'))
                if p:
                    self.assertIn(p['policy_number'], text)
                    self.assertIn(p['coverage_type'], text)
                if d['police_report_number']:
                    self.assertIn(d['police_report_number'], text)
                if h['reported_by']:
                    self.assertIn(h['reported_by'], text)
                if p and p['policyholder_name']:
                    if meta['ownership'] == 'self':
                        seen_self += 1
                        self.assertEqual(p['policyholder_name'], h['reported_by'])
                        self.assertIn('reporter is describing their own policy', text)
                    else:
                        self.assertIn('named policyholder is ' + p['policyholder_name'], text)
                        self.assertNotEqual(p['policyholder_name'], h['reported_by'])
                elif p:
                    seen_unknown_holder += 1
                    self.assertIn('do not assume the reporter owns the policy', text)
                if objects is None:
                    seen_missing += 1
                    self.assertIn('No insured object is identified or described', text)
                else:
                    if len(objects) > 1:
                        seen_multiple += 1
                        self.assertLess(text.index('Insured item 1'), text.index('Insured item 2'))
                    for o in objects:
                        for key in ('object_id', 'make_model', 'year', 'location_address'):
                            if o[key] is not None:
                                self.assertIn(str(o[key]), text)
                        if o['estimated_value'] is not None:
                            self.assertIn(f"pre-incident appraisal was ${o['estimated_value']:,}", text)
                            ceiling = {'Vehicle': 55000, 'Building': 900000, 'Other': 15000}[o['object_type']]
                            self.assertLessEqual(o['estimated_value'], ceiling)
                if d['estimated_damage_amount'] is None:
                    self.assertIn('damage amount has not been estimated', text)
                else:
                    amounts = [int(s.replace(',', '')) for s in re.findall(r'(?:contractor quoted \$|written incident-damage estimate is exactly \$|final estimate of damage from this incident is \$)([\d,]+)', text)]
                    self.assertEqual(amounts, [d['estimated_damage_amount']])
        self.assertTrue(all([seen_missing, seen_multiple, seen_self, seen_unknown_holder]))

    def test_saved_corpus_matches_source_and_has_no_exact_benchmark_reuse(self):
        root = Path(__file__).resolve().parents[1]
        directory = root / 'training_data_v2'
        manifest = json.loads((directory / 'manifest.json').read_text())
        for split in ('train', 'validation'):
            saved = json.loads((directory / f'{split}.json').read_text())
            self.assertEqual(saved, self.splits[split])
            self.assertEqual(content_hash(saved), manifest[split + '_sha256'])
        self.assertEqual(json.loads((directory / 'provenance.json').read_text()), self.provenance)
        self.assertEqual(content_hash(self.provenance), manifest['provenance_sha256'])
        self.assertEqual(file_hash(root / 'scripts/generate_training_data_v2.py'), manifest['generator_sha256'])
        self.assertEqual(file_hash(root / 'scripts/generate_training_data.py'), manifest['supporting_generator_sha256'])
        check_splits(self.splits['train'], self.splits['validation'], load_examples(root / 'artifacts/dataset.json'))

    def test_invalid_sizes_are_rejected(self):
        for sizes in [(0, 1), (1, 0), (300000, 1)]:
            with self.assertRaises(ValueError):
                generate(*sizes)


if __name__ == '__main__':
    unittest.main()
