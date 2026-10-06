"""Run the 4-bit Qwen baseline on a CUDA GPU in Colab, never on the Mac."""

from __future__ import annotations

import platform
import time

from claims_schema import build_messages
from extraction_utils import baseline_arguments, file_hash, load_examples, run_benchmark

MODEL_ID = "Qwen/Qwen2.5-7B-Instruct"
MODEL_REVISION = "a09a35458c702b33eeacc393d103063234e8bc28"
MAX_OUTPUT_TOKENS = 1024


def load_extractor(adapter_path=None):
    # Check before importing GPU packages or downloading model weights.
    if platform.system() == "Darwin":
        raise RuntimeError("Run Qwen in a Colab CUDA GPU runtime. Local Mac inference is disabled.")
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA GPU is required. In Colab select Runtime > Change runtime type > T4 GPU.")
    adapter_summary, adapter_hashes = None, None
    if adapter_path is not None:
        from adapter_utils import validate_adapter
        adapter_summary, adapter_hashes = validate_adapter(adapter_path, MODEL_REVISION)
    compute_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        revision=MODEL_REVISION,
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=compute_dtype,
        ),
        torch_dtype=compute_dtype,
        device_map={"": 0},
    )
    if adapter_path is not None:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, str(adapter_path), is_trainable=False)
    model.eval()
    settings = {
        "model": MODEL_ID, "model_revision": getattr(model.config, "_commit_hash", None),
        "tokenizer_revision": tokenizer.init_kwargs.get("_commit_hash"),
        "quantization": "4-bit NF4", "compute_dtype": str(compute_dtype),
        "gpu": torch.cuda.get_device_name(0), "cuda": torch.version.cuda,
        "do_sample": False, "max_output_tokens": MAX_OUTPUT_TOKENS,
        "output_mode": "unconstrained", "schema_constrained_decoding": False,
        "latency_scope": "tokenization, synchronized GPU generation and decoding; excludes model loading",
    }
    if adapter_summary is not None:
        settings.update(
            adapter_files_sha256=adapter_hashes,
            training_summary=adapter_summary,
        )

    def extract(claim_text: str) -> dict:
        torch.cuda.synchronize()
        start = time.perf_counter()
        prompt = tokenizer.apply_chat_template(
            build_messages(claim_text), tokenize=False, add_generation_prompt=True
        )
        inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
        with torch.inference_mode():
            output = model.generate(
                **inputs, max_new_tokens=MAX_OUTPUT_TOKENS,
                do_sample=False, temperature=None, top_p=None, top_k=None,
                pad_token_id=tokenizer.eos_token_id,
            )
        torch.cuda.synchronize()
        tokens = output[0][inputs["input_ids"].shape[1]:]
        raw = tokenizer.decode(tokens, skip_special_tokens=True)
        latency = time.perf_counter() - start
        eos_ids = model.generation_config.eos_token_id
        eos_ids = eos_ids if isinstance(eos_ids, list) else [eos_ids]
        truncated = len(tokens) >= MAX_OUTPUT_TOKENS and tokens[-1].item() not in eos_ids
        return {
            "raw_output": raw, "latency_s": round(latency, 3),
            "prompt_tokens": inputs["input_ids"].shape[1],
            "completion_tokens": len(tokens), "truncated": truncated,
            "finish_reason": "length" if truncated else "stop",
        }

    return extract, settings


def main():
    args = baseline_arguments("qwen")
    examples = load_examples(args.dataset)
    extract, settings = load_extractor()
    settings["dataset_file_sha256"] = file_hash(args.dataset)
    run_benchmark(extract, examples, args.output, settings, args.limit)


if __name__ == "__main__":
    main()
