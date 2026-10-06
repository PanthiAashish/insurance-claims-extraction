"""Train a completion-only QLoRA adapter on synthetic claims, on CUDA only."""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import time
from pathlib import Path

# Expand allocation segments as sequence lengths vary to limit fragmentation.
# This setting must precede CUDA initialization in the training process.
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')

from baseline_qwen import MODEL_ID, MODEL_REVISION
from claims_schema import PROMPT_SHA256, SCHEMA_SHA256, build_messages
from completion_loss import completion_only_loss
from training_recovery import check_resume, latest_checkpoint
from extraction_utils import (
    content_hash, environment_versions, file_hash, load_examples,
    source_fingerprint, utc_now, write_json,
)


def check_splits(train, validation, benchmark):
    """Benchmark contents are read only to reject exact narrative/answer overlap."""
    def identities(rows):
        return {content_hash(row['claim_text'].strip().lower()) for row in rows}

    train_ids, validation_ids, benchmark_ids = map(identities, (train, validation, benchmark))
    if len(train_ids) != len(train) or len(validation_ids) != len(validation):
        raise ValueError("Training or validation contains duplicate narratives.")
    if train_ids & validation_ids:
        raise ValueError("Training and validation narratives overlap.")
    if (train_ids | validation_ids) & benchmark_ids:
        raise ValueError("Synthetic narratives overlap the evaluation benchmark.")
    benchmark_answers = {content_hash(row['ground_truth']) for row in benchmark}
    if any(content_hash(row['ground_truth']) in benchmark_answers for row in train + validation):
        raise ValueError("Synthetic answers overlap the evaluation benchmark.")


def encode_example(tokenizer, row, max_length):
    """Mask prompt tokens; reject long rows instead of chopping off answers."""
    messages = build_messages(row['claim_text'])
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    full = tokenizer.apply_chat_template(
        messages + [{"role": "assistant", "content": json.dumps(row['ground_truth'], ensure_ascii=False)}],
        tokenize=False, add_generation_prompt=False,
    )
    prompt_ids = tokenizer(prompt, add_special_tokens=False)['input_ids']
    input_ids = tokenizer(full, add_special_tokens=False)['input_ids']
    if input_ids[:len(prompt_ids)] != prompt_ids:
        raise ValueError("Chat template does not preserve the prompt token prefix.")
    if len(input_ids) > max_length:
        raise ValueError(f"Example needs {len(input_ids)} tokens; increase --max-length (currently {max_length}).")
    if len(input_ids) <= len(prompt_ids):
        raise ValueError("Example has no completion tokens.")
    return {
        "input_ids": input_ids, "attention_mask": [1] * len(input_ids),
        "labels": [-100] * len(prompt_ids) + input_ids[len(prompt_ids):],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train', type=Path, default=Path('training_data/train.json'))
    parser.add_argument('--validation', type=Path, default=Path('training_data/validation.json'))
    parser.add_argument('--benchmark', type=Path, default=Path('artifacts/dataset.json'))
    parser.add_argument('--output-dir', type=Path, default=Path('training_runs/qwen_adapter'))
    parser.add_argument('--epochs', type=float, default=2.0)
    parser.add_argument('--max-steps', type=int, default=-1, help='Positive value for a timing pilot.')
    parser.add_argument('--train-limit', type=int)
    parser.add_argument('--validation-limit', type=int)
    parser.add_argument('--max-length', type=int, default=4096)
    parser.add_argument('--learning-rate', type=float, default=1e-4)
    parser.add_argument('--gradient-accumulation', type=int, default=8)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--checkpoint-steps', type=int, default=25)
    parser.add_argument('--resume', action='store_true', help='Resume a compatible checkpoint or reuse a completed run.')
    args = parser.parse_args()
    if platform.system() == 'Darwin':
        raise RuntimeError('Run training in a Colab CUDA GPU runtime, not on the Mac.')
    if (args.epochs <= 0 or args.gradient_accumulation < 1 or args.max_length < 1 or args.checkpoint_steps < 1
            or args.learning_rate <= 0 or args.max_steps == 0 or args.max_steps < -1
            or any(limit is not None and limit < 1 for limit in (args.train_limit, args.validation_limit))):
        raise ValueError('Training settings and optional row limits must be positive.')
    summary_path = args.output_dir / 'training_summary.json'
    previous, checkpoint = None, None
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        if not args.resume or not summary_path.exists():
            raise ValueError('Output directory is not empty. Use --resume with a recorded run or choose a new directory.')
        previous = json.loads(summary_path.read_text())
        if previous.get('status') != 'complete':
            checkpoint = latest_checkpoint(args.output_dir)
            if checkpoint is None:
                raise ValueError('No complete resumable checkpoint exists. Preserve this directory and start a new run.')
    train = load_examples(args.train)
    validation = load_examples(args.validation)
    benchmark = load_examples(args.benchmark)
    check_splits(train, validation, benchmark)
    train = train[:args.train_limit] if args.train_limit else train
    validation = validation[:args.validation_limit] if args.validation_limit else validation

    if previous is not None and previous.get('status') == 'complete':
        expected = {'train_sha256': content_hash(train), 'validation_sha256': content_hash(validation),
                    'benchmark_sha256': content_hash(benchmark), 'prompt_sha256': PROMPT_SHA256,
                    'schema_sha256': SCHEMA_SHA256, 'model_revision': MODEL_REVISION}
        if any(previous.get(key) != value for key, value in expected.items()):
            raise ValueError('Completed run does not match these data or extraction settings.')
        requested = {'num_train_epochs': args.epochs, 'max_steps': args.max_steps,
                     'learning_rate': args.learning_rate, 'gradient_accumulation_steps': args.gradient_accumulation,
                     'seed': args.seed}
        if any(previous['training_arguments'].get(key) != value for key, value in requested.items()):
            raise ValueError('Completed run does not match the requested training settings.')
        adapter = args.output_dir / 'adapter'
        actual = {path.name: file_hash(path) for path in adapter.iterdir() if path.is_file()}
        if not actual or actual != previous.get('adapter_files_sha256'):
            raise ValueError('Completed adapter does not match its recorded checksums.')
        print(f'Using completed training run: {args.output_dir}', flush=True)
        return

    import torch
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import (
        AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig,
        DataCollatorForSeq2Seq, Trainer, TrainerCallback, TrainingArguments, set_seed,
    )
    if not torch.cuda.is_available():
        raise RuntimeError('Select a Colab T4/A100 CUDA GPU runtime before training.')
    set_seed(args.seed)
    # Select BF16 only on GPUs with native support; T4 requires FP16.
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    started = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = 'right'
    encoded_train = [encode_example(tokenizer, row, args.max_length) for row in train]
    encoded_validation = [encode_example(tokenizer, row, args.max_length) for row in validation]
    print(f"Training rows: {len(train)}; validation rows: {len(validation)}; longest sequence: "
          f"{max(len(row['input_ids']) for row in encoded_train + encoded_validation)} tokens", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, revision=MODEL_REVISION,
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_compute_dtype=dtype,
        ),
        torch_dtype=dtype, device_map={'': 0}, attn_implementation='sdpa',
    )
    model = prepare_model_for_kbit_training(model, gradient_checkpointing_kwargs={'use_reentrant': False})
    model = get_peft_model(model, LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05,
        target_modules='all-linear', bias='none', task_type='CAUSAL_LM',
    ))
    model.peft_config['default'].revision = MODEL_REVISION
    model.config.use_cache = False
    model.print_trainable_parameters()
    steps = args.max_steps if args.max_steps > 0 else math.ceil(len(train) / args.gradient_accumulation) * args.epochs
    print(f"Planned optimizer steps: approximately {steps:g}. Progress shows elapsed time and ETA.", flush=True)
    schedule = {'eval_strategy': 'epoch', 'save_strategy': 'epoch'} if args.max_steps > 0 else {
        'eval_strategy': 'steps', 'save_strategy': 'steps',
        'eval_steps': args.checkpoint_steps, 'save_steps': args.checkpoint_steps,
    }
    if previous is not None:
        recorded = previous['training_arguments']
        schedule = {key: recorded[key] for key in ('eval_strategy', 'save_strategy', 'eval_steps', 'save_steps')
                    if key in recorded}
    arguments = TrainingArguments(
        output_dir=str(args.output_dir / 'checkpoints'),
        num_train_epochs=args.epochs, max_steps=args.max_steps,
        per_device_train_batch_size=1, per_device_eval_batch_size=1,
        gradient_accumulation_steps=args.gradient_accumulation,
        learning_rate=args.learning_rate, warmup_ratio=0.05,
        lr_scheduler_type='cosine', optim='paged_adamw_8bit',
        bf16=dtype == torch.bfloat16, fp16=dtype == torch.float16,
        gradient_checkpointing=True, gradient_checkpointing_kwargs={'use_reentrant': False},
        **schedule, save_total_limit=2,
        load_best_model_at_end=True, metric_for_best_model='eval_loss', greater_is_better=False,
        prediction_loss_only=True, label_names=['labels'],
        torch_empty_cache_steps=1,
        logging_steps=1 if args.max_steps > 0 else 10,
        report_to='none', seed=args.seed, data_seed=args.seed,
    )
    class CompletionOnlyTrainer(Trainer):
        def __init__(self, *trainer_args, **trainer_kwargs):
            super().__init__(*trainer_args, **trainer_kwargs)
            # The custom loss uses Trainer's accumulated token count.
            self.model_accepts_loss_kwargs = True

        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            loss, outputs = completion_only_loss(model, inputs, num_items_in_batch)
            return (loss, outputs) if return_outputs else loss

    trainer = CompletionOnlyTrainer(
        model=model, args=arguments,
        train_dataset=Dataset.from_list(encoded_train),
        eval_dataset=Dataset.from_list(encoded_validation), processing_class=tokenizer,
        data_collator=DataCollatorForSeq2Seq(tokenizer, padding=True, label_pad_token_id=-100, pad_to_multiple_of=8),
    )
    metadata = {
        'status': 'running', 'started_at': utc_now(), 'model': MODEL_ID,
        'model_revision': MODEL_REVISION, 'prompt_sha256': PROMPT_SHA256,
        'schema_sha256': SCHEMA_SHA256, 'train_sha256': content_hash(train),
        'validation_sha256': content_hash(validation),
        'benchmark_sha256': content_hash(benchmark), 'benchmark_used_for_training': False,
        'train_count': len(train), 'validation_count': len(validation),
        'gpu': torch.cuda.get_device_name(0), 'cuda': torch.version.cuda,
        'compute_dtype': str(dtype), 'environment': environment_versions(),
        'source_files_sha256': source_fingerprint(),
        'training_arguments': arguments.to_dict(),
        'lora': model.peft_config['default'].to_dict(),
        'loss_scope': 'JSON completion and assistant terminator only; prompt and padding masked',
        'logit_scope': 'supervised completion positions only; full prompt retained as context',
        'attention_implementation': 'sdpa',
        'cuda_allocator_config': os.environ.get('PYTORCH_CUDA_ALLOC_CONF'),
        'checkpoint_selection': 'lowest synthetic validation loss; benchmark not used',
    }
    # Convert PEFT enum values to JSON primitives.
    metadata = json.loads(json.dumps(metadata, default=str))
    if previous is not None:
        check_resume(previous, metadata)
        metadata['started_at'] = previous['started_at']
    attempts = list(previous.get('attempts', [])) if previous else []
    if previous and not attempts:
        attempts.append({'started_at': previous['started_at'], 'status': 'unrecorded',
                         'training_wall_time_s': previous.get('training_wall_time_s', 0),
                         'total_wall_time_s': previous.get('total_wall_time_s', 0)})
    attempt = {'started_at': utc_now(), 'status': 'running',
               'resume_checkpoint': str(checkpoint) if checkpoint else None,
               'source_files_sha256': metadata['source_files_sha256']}
    attempts.append(attempt)
    metadata['attempts'] = attempts
    metadata['timing_complete'] = not any(item.get('status') in ('running', 'unrecorded') for item in attempts[:-1])
    training_start = None

    def record_progress(status, optimizer_steps, training_elapsed=None):
        attempt.update(status=status, optimizer_steps=optimizer_steps,
                       training_wall_time_s=round(time.perf_counter() - training_start if training_elapsed is None else training_elapsed, 3),
                       total_wall_time_s=round(time.perf_counter() - started, 3))
        metadata.update(status=status, optimizer_steps=optimizer_steps,
                        training_wall_time_s=round(sum(item.get('training_wall_time_s', 0) for item in attempts), 3),
                        total_wall_time_s=round(sum(item.get('total_wall_time_s', 0) for item in attempts), 3))
        write_json(summary_path, metadata)

    class RecordCheckpoint(TrainerCallback):
        def on_train_begin(self, training_args, state, control, **kwargs):
            # Release cached checkpoint-loading allocations before training.
            torch.cuda.empty_cache()

        def on_save(self, training_args, state, control, **kwargs):
            record_progress('running', state.global_step)

    trainer.add_callback(RecordCheckpoint())
    write_json(summary_path, metadata)
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    training_start = time.perf_counter()
    try:
        result = trainer.train(resume_from_checkpoint=str(checkpoint) if checkpoint else None)
        torch.cuda.synchronize()
    except Exception as error:
        metadata['last_error_type'] = type(error).__name__
        record_progress('interrupted', trainer.state.global_step)
        raise
    training_seconds = time.perf_counter() - training_start
    adapter_dir = args.output_dir / 'adapter'
    trainer.save_model(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))
    record_progress('complete', trainer.state.global_step, training_seconds)
    metadata.update(
        status='complete', completed_at=utc_now(),
        training_time_scope='Trainer.train(), including validation and checkpoints; excludes initial download/loading and final adapter export',
        total_time_scope='tokenizer/model preparation through final adapter export; excludes pip installation and uploads',
        optimizer_steps=trainer.state.global_step,
        seconds_per_optimizer_step=round(metadata['training_wall_time_s'] / max(trainer.state.global_step, 1), 3),
        best_validation_loss=trainer.state.best_metric,
        best_checkpoint=trainer.state.best_model_checkpoint,
        peak_gpu_allocated_gb=round(torch.cuda.max_memory_allocated() / 1024**3, 3),
        trainer_metrics=result.metrics, training_log=trainer.state.log_history,
        adapter_files_sha256={p.name: file_hash(p) for p in sorted(adapter_dir.iterdir()) if p.is_file()},
        pilot=args.max_steps > 0,
    )
    write_json(summary_path, metadata)
    print(f"Recorded training time: {metadata['training_wall_time_s'] / 60:.1f} minutes; total preparation/training/export: "
          f"{metadata['total_wall_time_s'] / 60:.1f} minutes", flush=True)
    if not metadata['timing_complete']:
        print('Timing is a lower bound: runtime termination left part of an earlier attempt unrecorded.', flush=True)
    print(f"Saved adapter: {adapter_dir}\nSaved training record: {summary_path}", flush=True)


if __name__ == '__main__':
    main()
