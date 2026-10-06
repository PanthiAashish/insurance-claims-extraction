"""Run GPT-4o remotely with the shared extraction prompt; save every response."""

from __future__ import annotations

import os
import time

from claims_schema import build_messages
from extraction_utils import baseline_arguments, file_hash, load_examples, run_benchmark

MODEL_ID = "gpt-4o"
MAX_OUTPUT_TOKENS = 1024


def extract(claim_text: str, client) -> dict:
    start = time.perf_counter()
    response = client.chat.completions.create(
        model=MODEL_ID,
        messages=build_messages(claim_text),
        temperature=0,
        max_completion_tokens=MAX_OUTPUT_TOKENS,
        # Retain the preliminary run's JSON mode. Schema checks happen locally;
        # this does not add schema-constrained decoding only to the API model.
        response_format={"type": "json_object"},
    )
    latency = time.perf_counter() - start
    choice = response.choices[0]
    usage = response.usage
    details = getattr(usage, "prompt_tokens_details", None)
    return {
        "raw_output": choice.message.content or "",
        "latency_s": round(latency, 3),
        "prompt_tokens": usage.prompt_tokens,
        "completion_tokens": usage.completion_tokens,
        "cached_prompt_tokens": getattr(details, "cached_tokens", 0) or 0,
        "resolved_model": response.model,
        "system_fingerprint": response.system_fingerprint,
        "finish_reason": choice.finish_reason,
        "truncated": choice.finish_reason == "length",
        "refusal": getattr(choice.message, "refusal", None),
    }


def main():
    args = baseline_arguments("gpt4o")
    examples = load_examples(args.dataset)
    if args.api_key_stdin:
        import getpass
        api_key = getpass.getpass("OpenAI API key: ")
    else:
        api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise SystemExit("Set OPENAI_API_KEY in your environment before running the API baseline.")
    from openai import OpenAI

    client = OpenAI(api_key=api_key, timeout=60.0, max_retries=2)
    settings = {
        "model": MODEL_ID, "temperature": 0,
        "max_output_tokens": MAX_OUTPUT_TOKENS,
        "output_mode": "json_object", "schema_constrained_decoding": False,
        "latency_scope": "API request wall time; includes transport and any SDK retries",
        "dataset_file_sha256": file_hash(args.dataset),
        "sdk_retries": 2,
    }
    run_benchmark(
        lambda text: extract(text, client), examples, args.output, settings, args.limit
    )


if __name__ == "__main__":
    main()
