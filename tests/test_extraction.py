"""Regression tests for format failures and a reproducible baseline comparison."""

import copy
import hashlib
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import baseline_gpt4o
import baseline_qwen
from claims_schema import SYSTEM_PROMPT, build_messages
from extraction_utils import (
    check_run, load_examples, run_benchmark, schema_errors, validate_output,
)
from run_eval import evaluate, per_field_metrics
from score_utils import aggregate, score_example


def example_claim():
    # Independent, synthetic fixture; not an evaluation-set prompt example.
    return {
        "header": {
            "claim_id": "CLM-100001", "report_date": "2025-02-14",
            "incident_date": "2025-02-13", "reported_by": "Alex Example", "channel": "Email",
        },
        "policy_details": None,
        "insured_objects": [{
            "object_id": None, "object_type": "Building", "make_model": "Townhouse",
            "year": 2001, "location_address": None, "estimated_value": None,
        }],
        "incident_description": {
            "incident_type": "vandalism", "location_type": "residence_exterior",
            "estimated_damage_amount": 2400, "police_report_number": None,
        },
    }


def fake_response(text):
    return {"raw_output": json.dumps(example_claim()), "latency_s": 0.1}


class OutputValidationTests(unittest.TestCase):
    def test_complete_claim_and_missing_sections(self):
        value = example_claim()
        self.assertEqual(schema_errors(value), [])
        value["insured_objects"] = None
        value["header"]["claim_id"] = None
        self.assertTrue(validate_output(json.dumps(value))["schema_valid"])

    def test_valid_json_is_distinct_from_schema_validity(self):
        for raw in ("{}", "[]", "null", '"hello"', "42"):
            with self.subTest(raw=raw):
                result = validate_output(raw)
                self.assertTrue(result["raw_valid_json"])
                self.assertFalse(result["schema_valid"])

    def test_shorthand_fences_and_duplicate_keys_are_not_repaired(self):
        for raw in (
            '{"insured_objects": [] or null}', '{"claim_id": ...}',
            '```json\n{"header": {}}\n```', '{"a": 1, "a": 2}',
            '{"amount": NaN}', '{"amount": Infinity}', '{"header":',
        ):
            with self.subTest(raw=raw):
                result = validate_output(raw)
                self.assertEqual(result["raw_output"], raw)
                self.assertFalse(result["raw_valid_json"])
                self.assertFalse(result["schema_valid"])

    def test_missing_police_number_key_is_invalid_but_null_is_valid(self):
        claim = example_claim()
        del claim["incident_description"]["police_report_number"]
        self.assertTrue(schema_errors(claim))
        claim["incident_description"]["police_report_number"] = None
        self.assertEqual(schema_errors(claim), [])

    def test_amounts_are_not_coerced_from_strings_or_booleans(self):
        for amount in ("$2,400", "2400", True, 2400.5):
            with self.subTest(amount=amount):
                claim = example_claim()
                claim["incident_description"]["estimated_damage_amount"] = amount
                self.assertTrue(schema_errors(claim))

    def test_categories_extra_keys_and_calendar_dates(self):
        cases = [
            ("incident_description", "incident_type", "property damage"),
            ("header", "channel", "email"),
            ("header", "report_date", "2025-02-30"),
            ("header", "incident_date", "2025-02"),
            ("header", "extra_field", "unexpected"),
        ]
        for section, field, value in cases:
            with self.subTest(field=field, value=value):
                claim = example_claim()
                claim[section][field] = value
                self.assertTrue(schema_errors(claim))

    def test_insured_object_keys_are_required_and_extra_keys_rejected(self):
        claim = example_claim()
        claim["insured_objects"][0] = {"description": "a townhouse"}
        self.assertTrue(schema_errors(claim))
        claim["insured_objects"] = []
        self.assertTrue(schema_errors(claim))

    def test_all_reference_answers_are_compatible(self):
        self.assertEqual(len(load_examples()), 30)

    def test_prompt_contains_complete_schema_without_placeholder_syntax(self):
        schema = json.loads(SYSTEM_PROMPT.split("JSON Schema:\n", 1)[1])
        self.assertEqual(set(schema["properties"]), {
            "header", "policy_details", "insured_objects", "incident_description",
        })
        self.assertNotIn("...", SYSTEM_PROMPT)
        self.assertNotIn("} or null", SYSTEM_PROMPT)


class RunnerTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.output = Path(self.temporary.name) / "run.json"
        self.examples = [
            {"claim_text": "First independent test narrative", "ground_truth": example_claim()},
            {"claim_text": "Second independent test narrative", "ground_truth": example_claim()},
        ]
        self.settings = {"model": "test-only"}

    def tearDown(self):
        self.temporary.cleanup()

    def run_fake(self, **kwargs):
        with redirect_stdout(io.StringIO()):
            return run_benchmark(fake_response, self.examples, self.output, self.settings, **kwargs)

    def test_resume_does_not_repeat_completed_requests(self):
        self.run_fake(limit=1)
        calls = []

        def extract(text):
            calls.append(text)
            return fake_response(text)

        with redirect_stdout(io.StringIO()):
            payload = run_benchmark(extract, self.examples, self.output, self.settings)
        self.assertEqual(calls, [self.examples[1]["claim_text"]])
        self.assertEqual(payload["metadata"]["status"], "complete")
        self.assertEqual(len(payload["results"]), 2)

    def test_interruption_keeps_completed_rows(self):
        calls = []

        def extract(text):
            calls.append(text)
            if len(calls) == 2:
                raise RuntimeError("Simulated provider outage")
            return fake_response(text)

        with redirect_stdout(io.StringIO()), self.assertRaises(RuntimeError):
            run_benchmark(extract, self.examples, self.output, self.settings)
        payload = json.loads(self.output.read_text())
        self.assertEqual(len(payload["results"]), 1)
        self.assertEqual(payload["metadata"]["status"], "interrupted")
        self.assertEqual(self.run_fake()["metadata"]["status"], "complete")

    def test_preliminary_files_cannot_be_overwritten(self):
        self.output.write_text('[{"prediction": {}}]')
        with self.assertRaisesRegex(ValueError, "preliminary"):
            self.run_fake()
        self.assertEqual(self.output.read_text(), '[{"prediction": {}}]')

    def test_reject_mixed_prompts_settings_and_reordered_rows(self):
        original = self.run_fake()
        bad = copy.deepcopy(original)
        bad["metadata"]["prompt_sha256"] = "old-prompt"
        with self.assertRaisesRegex(ValueError, "prompt_sha256"):
            check_run(bad, self.examples)
        bad = copy.deepcopy(original)
        bad["results"].reverse()
        with self.assertRaisesRegex(ValueError, "row 0"):
            check_run(bad, self.examples)
        self.settings["model"] = "different-model"
        with self.assertRaisesRegex(ValueError, "settings differ"):
            self.run_fake()

    def test_partial_runs_require_explicit_reporting(self):
        self.run_fake(limit=1)
        with self.assertRaisesRegex(ValueError, "incomplete"):
            evaluate(self.output, "Test", self.examples)
        row = evaluate(self.output, "Test", self.examples, allow_partial=True)
        self.assertFalse(row["complete"])
        self.assertEqual(row["n"], 1)

    def test_evaluation_uses_raw_responses_not_saved_validity_flags(self):
        payload = self.run_fake()
        payload["results"][0]["raw_output"] = "{}"
        self.output.write_text(json.dumps(payload))
        row = evaluate(self.output, "Test", self.examples)
        self.assertEqual(row["json_validity"], 1.0)
        self.assertEqual(row["schema_validity"], 0.5)
        self.assertEqual(row["schema_and_field_exact_match_rate"], 0.5)

    def test_gpt_uses_the_shared_messages_and_no_answer_key(self):
        recorded = {}

        def create(**kwargs):
            recorded.update(kwargs)
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content="{}", refusal=None), finish_reason="stop")],
                usage=SimpleNamespace(prompt_tokens=10, completion_tokens=2, prompt_tokens_details=None),
                model="gpt-4o", system_fingerprint="test",
            )

        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
        baseline_gpt4o.extract("Input text only", client)
        self.assertEqual(recorded["messages"], build_messages("Input text only"))

    def test_qwen_cannot_download_or_run_on_the_mac(self):
        with patch("baseline_qwen.platform.system", return_value="Darwin"):
            with self.assertRaisesRegex(RuntimeError, "Local Mac inference is disabled"):
                baseline_qwen.load_extractor()


class ScoringAndArchiveTests(unittest.TestCase):
    def test_field_report_groups_array_indices(self):
        truth = example_claim()
        prediction = copy.deepcopy(truth)
        prediction["insured_objects"][0]["year"] = None
        fields = per_field_metrics([prediction], [truth])
        self.assertEqual(fields["insured_objects.*.year"]["fn"], 1)
        self.assertEqual(fields["header.claim_id"]["tp"], 1)

    def test_archived_first_run_files_are_preserved_byte_for_byte(self):
        root = Path("archive/first_attempt")
        manifest = json.loads((root / "manifest.json").read_text())
        for name, checksum in manifest["files"].items():
            with self.subTest(name=name):
                self.assertEqual(hashlib.sha256((root / name).read_bytes()).hexdigest(), checksum)
        dataset = Path("artifacts/dataset.json")
        self.assertEqual(hashlib.sha256(dataset.read_bytes()).hexdigest(), manifest["files"]["artifacts/dataset_full.json"])

    def test_field_scoring_still_reproduces_preliminary_f1(self):
        for model, expected in (("gpt4o", 0.5881), ("qwen", 0.5248)):
            rows = json.loads(Path(f"archive/{model}_initial_results.json").read_text())
            scores = [score_example(row["prediction"], row["ground_truth"]) for row in rows]
            self.assertEqual(aggregate(scores)["field_f1"], expected)


if __name__ == "__main__":
    unittest.main()
