"""Strict output checks and resumable benchmark runs."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from pydantic import ValidationError

from claims_schema import (
    CLAIM_SCHEMA, InsuranceClaim, PROMPT_SHA256, PROTOCOL_ID,
    SCHEMA_SHA256, SYSTEM_PROMPT,
)

DEFAULT_DATASET = Path("artifacts/dataset.json")
DEFAULT_RUN_DIR = Path("artifacts")


def _reject_constant(value):
    raise ValueError(f"Non-JSON numeric constant: {value}")


def _unique_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def schema_errors(prediction) -> list:
    """Validate JSON types without coercing strings, dates, or booleans."""
    try:
        InsuranceClaim.model_validate_json(
            json.dumps(prediction, allow_nan=False), strict=True
        )
    except ValidationError as error:
        return [
            {"path": ".".join(map(str, item["loc"])) or "$", "message": item["msg"]}
            for item in error.errors(include_url=False, include_input=False)
        ]
    except (TypeError, ValueError) as error:
        return [{"path": "$", "message": str(error)}]
    return []


def validate_output(raw: str) -> dict:
    """Keep the raw response intact: no fence removal, repair, or retries.

    JSON parsing and schema compliance are separate metrics. Empty objects,
    arrays and null can parse successfully while failing the claim schema.
    Duplicate object keys and nonfinite numbers are rejected explicitly.
    """
    try:
        prediction = json.loads(
            raw, parse_constant=_reject_constant, object_pairs_hook=_unique_keys
        )
    except (TypeError, ValueError) as error:
        return {
            "raw_output": raw, "prediction": {}, "raw_valid_json": False,
            "schema_valid": False, "parse_error": str(error), "schema_errors": [],
        }
    errors = schema_errors(prediction)
    return {
        "raw_output": raw, "prediction": prediction, "raw_valid_json": True,
        "schema_valid": not errors, "parse_error": None, "schema_errors": errors,
    }


def content_hash(value) -> str:
    return hashlib.sha256(json.dumps(
        value, sort_keys=True, ensure_ascii=False, allow_nan=False
    ).encode()).hexdigest()


def file_hash(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_examples(path=DEFAULT_DATASET) -> list:
    examples = json.loads(Path(path).read_text())
    if not isinstance(examples, list) or not examples:
        raise ValueError("Dataset must be a nonempty list of labeled claims.")
    for index, example in enumerate(examples):
        if not isinstance(example.get("claim_text"), str):
            raise ValueError(f"Example {index} has no claim text.")
        errors = schema_errors(example.get("ground_truth"))
        if errors:
            raise ValueError(f"Reference answer {index} fails the schema: {errors}")
    return examples


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def environment_versions() -> dict:
    versions = {"python": sys.version.split()[0], "platform": platform.platform()}
    for name in ("pydantic", "openai", "torch", "transformers", "bitsandbytes", "accelerate", "peft"):
        try:
            versions[name] = version(name)
        except PackageNotFoundError:
            pass
    return versions


def source_fingerprint() -> dict:
    """Hash the code and declared dependencies that define this experiment."""
    files = ("claims_schema.py", "extraction_utils.py", "score_utils.py",
             "baseline_gpt4o.py", "baseline_qwen.py", "run_eval.py",
             "requirements.txt", "requirements-gpu.txt", "requirements-training.txt",
             "generate_training_data.py", "train_qwen.py", "adapter_utils.py",
             "evaluate_finetuned_qwen.py", "completion_loss.py", "training_recovery.py")
    source = Path(__file__).resolve().parent
    root = source.parent if source.name == 'scripts' else source
    paths = {name: (source / name if name.endswith('.py') else root / name) for name in files}
    return {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in paths.items()
            if path.exists()}


def write_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    temporary.replace(path)


def check_run(payload: dict, examples: list):
    """Reject stale prompts and mismatched or reordered evaluation rows."""
    metadata = payload["metadata"]
    expected = {
        "prompt_sha256": PROMPT_SHA256,
        "schema_sha256": SCHEMA_SHA256, "dataset_sha256": content_hash(examples),
        "n_examples": len(examples),
    }
    for key, value in expected.items():
        if metadata.get(key) != value:
            raise ValueError(f"Run has incompatible {key}; use a new output path.")
    results = payload["results"]
    if len(results) > len(examples):
        raise ValueError("Run contains more results than the dataset.")
    for index, result in enumerate(results):
        if (result.get("example_index") != index
                or result.get("claim_sha256") != content_hash(examples[index]["claim_text"])
                or result.get("ground_truth") != examples[index]["ground_truth"]):
            raise ValueError(f"Run row {index} does not match the evaluation dataset.")


def run_benchmark(extract, examples: list, output: Path, settings: dict, limit=None):
    """Checkpoint every request; resume only the exact same experiment."""
    if limit is not None and limit < 1:
        raise ValueError("--limit must be positive.")
    if output.exists():
        payload = json.loads(output.read_text())
        if not isinstance(payload, dict) or "metadata" not in payload:
            raise ValueError("Refusing to overwrite preliminary results; choose a new output path.")
        check_run(payload, examples)
        if payload["metadata"].get("settings") != settings:
            raise ValueError("Run settings differ; choose a new output path.")
        if payload["metadata"].get("status") != "complete":
            if payload["metadata"].get("source_files_sha256") != source_fingerprint():
                raise ValueError("Source files changed; use a new output path instead of resuming.")
            if payload["metadata"].get("environment") != environment_versions():
                raise ValueError("Software environment changed; use a new output path instead of resuming.")
    else:
        source_hashes = source_fingerprint()
        environment = environment_versions()
        run_identity = {
            "protocol": PROTOCOL_ID, "prompt_sha256": PROMPT_SHA256,
            "schema_sha256": SCHEMA_SHA256, "dataset_sha256": content_hash(examples),
            "settings": settings, "environment": environment,
            "source_files_sha256": source_hashes,
        }
        payload = {
            "metadata": {
                "protocol": PROTOCOL_ID, "prompt_sha256": PROMPT_SHA256,
                "schema_sha256": SCHEMA_SHA256, "dataset_sha256": content_hash(examples),
                "system_prompt": SYSTEM_PROMPT, "schema": CLAIM_SCHEMA,
                "n_examples": len(examples), "started_at": utc_now(),
                "settings": settings, "environment": environment,
                "source_files_sha256": source_hashes,
                "run_id": content_hash(run_identity),
                "status": "pending",
            },
            "results": [],
        }
    end = min(limit or len(examples), len(examples))
    metadata, results = payload["metadata"], payload["results"]
    for index in range(len(results), end):
        print(f"[{index + 1}/{len(examples)}] extracting...", flush=True)
        metadata["status"] = "running"
        write_json(output, payload)
        try:
            result = extract(examples[index]["claim_text"])
            # Recompute flags from the original response for both providers.
            result.update(validate_output(result["raw_output"]))
        except Exception as error:
            metadata.update(status="interrupted", last_error_type=type(error).__name__)
            write_json(output, payload)
            raise
        result.update(
            example_index=index,
            claim_sha256=content_hash(examples[index]["claim_text"]),
            ground_truth=examples[index]["ground_truth"],
        )
        results.append(result)
        metadata["updated_at"] = utc_now()
        metadata.pop("last_error_type", None)
        write_json(output, payload)
    metadata["status"] = "complete" if len(results) == len(examples) else "partial"
    if metadata["status"] == "complete":
        metadata.setdefault("completed_at", utc_now())
    write_json(output, payload)
    print(f"Saved {len(results)}/{len(examples)} results to {output}", flush=True)
    return payload


def baseline_arguments(model_name: str):
    parser = argparse.ArgumentParser(description=f"Run the {model_name} baseline with the shared claims schema.")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output", type=Path, default=DEFAULT_RUN_DIR / f"{model_name}_results.json")
    parser.add_argument("--limit", type=int, help="Stop after this many dataset rows; rerun without it to resume.")
    if model_name == "gpt4o":
        parser.add_argument("--api-key-stdin", action="store_true", help="Read an API key from the terminal without echoing it.")
    return parser.parse_args()
