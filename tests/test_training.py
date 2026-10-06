"""CPU checks for data isolation, loss masking, adapter integrity, and timing."""

import copy
import json
import tempfile
import unittest
from pathlib import Path

from adapter_utils import validate_adapter
from baseline_qwen import MODEL_REVISION
from claims_schema import PROMPT_SHA256, SCHEMA_SHA256
from extraction_utils import file_hash, schema_errors, write_json
from generate_training_data import generate
from run_eval import MODEL_LABELS, training_comparison
from train_qwen import check_splits, encode_example


class CharacterTokenizer:
    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
        value = ''.join(f"<{message['role']}>{message['content']}<end>" for message in messages)
        return value + ('<assistant>' if add_generation_prompt else '')

    def __call__(self, text, add_special_tokens=False):
        return {'input_ids': [ord(character) for character in text]}


class TrainingDataTests(unittest.TestCase):
    def test_generation_is_reproducible_valid_and_disjoint(self):
        train, validation = generate(40, 10, seed=81)
        self.assertEqual((train, validation), generate(40, 10, seed=81))
        self.assertFalse({row['claim_text'] for row in train} & {row['claim_text'] for row in validation})
        for row in train + validation:
            self.assertEqual(schema_errors(row['ground_truth']), [])
        check_splits(train, validation, [])

    def test_prompt_is_masked_but_json_and_terminator_are_trained(self):
        train, _ = generate(1, 1)
        encoded = encode_example(CharacterTokenizer(), train[0], max_length=50000)
        first_label = next(i for i, value in enumerate(encoded['labels']) if value != -100)
        completion = ''.join(map(chr, encoded['labels'][first_label:]))
        self.assertEqual(completion, json.dumps(train[0]['ground_truth'], ensure_ascii=False) + '<end>')
        self.assertTrue(all(value == -100 for value in encoded['labels'][:first_label]))
        self.assertEqual(encoded['labels'][first_label:], encoded['input_ids'][first_label:])
        with self.assertRaisesRegex(ValueError, 'increase --max-length'):
            encode_example(CharacterTokenizer(), train[0], max_length=10)

    def test_rejects_overlap_between_splits_and_benchmark(self):
        train, validation = generate(2, 2)
        with self.assertRaisesRegex(ValueError, 'Training and validation'):
            check_splits(train, [copy.deepcopy(train[0])], [])
        with self.assertRaisesRegex(ValueError, 'narratives overlap the evaluation'):
            check_splits(train, validation, [copy.deepcopy(train[0])])
        benchmark = [{'claim_text': 'Unrelated benchmark narrative', 'ground_truth': train[0]['ground_truth']}]
        with self.assertRaisesRegex(ValueError, 'answers overlap'):
            check_splits(train, validation, benchmark)


class AdapterAndTimingTests(unittest.TestCase):
    def test_adapter_requires_full_training_and_unchanged_weights(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            adapter = root / 'adapter'
            adapter.mkdir()
            weights = adapter / 'adapter_model.safetensors'
            weights.write_bytes(b'independent mock adapter')
            summary = {
                'status': 'complete', 'model_revision': MODEL_REVISION,
                'prompt_sha256': PROMPT_SHA256, 'schema_sha256': SCHEMA_SHA256,
                'benchmark_used_for_training': False, 'pilot': False,
                'adapter_files_sha256': {weights.name: file_hash(weights)},
            }
            write_json(root / 'training_summary.json', summary)
            self.assertEqual(validate_adapter(adapter, MODEL_REVISION)[0], summary)
            summary['pilot'] = True
            write_json(root / 'training_summary.json', summary)
            with self.assertRaisesRegex(ValueError, 'pilot'):
                validate_adapter(adapter, MODEL_REVISION)
            summary['pilot'] = False
            write_json(root / 'training_summary.json', summary)
            weights.write_bytes(b'changed weights')
            with self.assertRaisesRegex(ValueError, 'do not match'):
                validate_adapter(adapter, MODEL_REVISION)

    def test_latency_comparison_requires_matching_hardware_and_scope(self):
        settings = {'gpu': 'T4', 'compute_dtype': 'torch.float16', 'quantization': '4-bit NF4', 'latency_scope': 'synchronized inference'}
        rows = [
            {'label': MODEL_LABELS['gpt4o'], 'field_f1': 0.9, 'complete': True},
            {'label': MODEL_LABELS['qwen'], 'field_f1': 0.8, 'complete': True,
             'avg_latency_s': 40, 'settings': copy.deepcopy(settings)},
            {'label': 'Qwen2.5-7B-Instruct (QLoRA fine-tuned, 4-bit, shared schema)',
             'field_f1': 0.85, 'complete': True, 'avg_latency_s': 44, 'settings': copy.deepcopy(settings)},
        ]
        report = training_comparison(rows)
        self.assertEqual(report['fraction_of_gpt4o_f1_gap_closed'], 0.5)
        self.assertEqual(report['tuned_to_base_latency_ratio'], 1.1)
        rows[2]['settings']['gpu'] = 'A100'
        report = training_comparison(rows)
        self.assertFalse(report['base_and_tuned_timing_hardware_and_scope_match'])
        self.assertIsNone(report['tuned_to_base_latency_ratio'])
        rows[2]['complete'] = False
        self.assertIsNone(training_comparison(rows))


if __name__ == '__main__':
    unittest.main()
