"""Stage 3a LoRA / QLoRA SFT trainer for Google Colab (A100/L4) or Linux NVIDIA GPUs using TRL + PEFT.

Usage on Google Colab A100/L4:
    pip install -r training/requirements-gpu.txt
    PYTHONPATH=src:. python3 -m training.train_sft_trl \
      --model Qwen/Qwen3-4B \
      --train data/generated/sft_poc_v1/train.jsonl \
      --val data/generated/sft_poc_v1/val.jsonl \
      --output-dir checkpoints/qwen3_4b_sft_lora \
      --merge-output checkpoints/qwen3_4b_sft_merged
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

from evals.grader import load_benchmark

DEFAULT_LORA_TARGETS = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)


def build_sft_config_dict(args: argparse.Namespace) -> dict[str, Any]:
    """Return a JSON-serializable snapshot of SFT hyperparameters for reproducibility."""
    return {
        "base_model": args.model,
        "train_path": args.train,
        "val_path": args.val,
        "output_dir": args.output_dir,
        "merge_output": args.merge_output,
        "epochs": args.epochs,
        "learning_rate": args.learning_rate,
        "batch_size": args.batch_size,
        "grad_accumulation": args.grad_accumulation,
        "max_seq_length": args.max_seq_length,
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "lora_dropout": args.lora_dropout,
        "qlora_4bit": args.qlora_4bit,
        "seed": args.seed,
    }


def _format_chat_non_thinking(
    tokenizer: Any,
    messages: list[dict[str, str]],
    add_generation_prompt: bool = False,
) -> str:
    """Apply Qwen3 chat template with thinking explicitly disabled."""
    try:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
            enable_thinking=False,
        )
    except TypeError:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
        )


def split_chat_prompt_completion(
    tokenizer: Any,
    messages: list[dict[str, str]],
) -> dict[str, str] | None:
    """Split a chat turn into exact byte-identical (prompt, completion) strings for assistant-only loss."""
    if len(messages) < 2 or messages[-1].get("role") != "assistant":
        return None
    full_text = _format_chat_non_thinking(tokenizer, messages, add_generation_prompt=False)
    prompt_text = _format_chat_non_thinking(tokenizer, messages[:-1], add_generation_prompt=True)
    if full_text.startswith(prompt_text) and len(full_text) > len(prompt_text):
        return {
            "prompt": prompt_text,
            "completion": full_text[len(prompt_text) :],
        }
    return None


def supports_native_bf16(torch_mod: Any) -> bool:
    """Return True on Ampere+ CUDA GPUs (A100/L4/H100); False on T4/Turing where fp16 is native."""
    if not torch_mod.cuda.is_available():
        return False
    major, _minor = torch_mod.cuda.get_device_capability(0)
    return int(major) >= 8


def model_dtype_kwargs(transformers_mod: Any, dtype: Any) -> dict[str, Any]:
    """Use `dtype=` on Transformers >= 5.0 and `torch_dtype=` on 4.x."""
    version_str = getattr(transformers_mod, "__version__", "4.0.0")
    try:
        major = int(str(version_str).split(".", 1)[0])
    except ValueError:
        major = 4
    return {"dtype": dtype} if major >= 5 else {"torch_dtype": dtype}


def filter_dataclass_kwargs(config_cls: Any, kwargs: dict[str, Any]) -> dict[str, Any]:
    """Filter config kwargs to fields accepted by the installed TRL/Transformers version."""
    import dataclasses

    if not dataclasses.is_dataclass(config_cls):
        return dict(kwargs)
    valid_names = {f.name for f in dataclasses.fields(config_cls)}
    filtered: dict[str, Any] = {}
    for key, value in kwargs.items():
        if key in valid_names:
            filtered[key] = value
        elif key == "max_length" and "max_seq_length" in valid_names:
            filtered["max_seq_length"] = value
    return filtered


def run_sft(args: argparse.Namespace) -> dict[str, Any]:
    """Execute LoRA SFT training (or validate inputs when --dry-run is set)."""
    train_rows = load_benchmark(args.train)
    val_rows = load_benchmark(args.val)
    config = build_sft_config_dict(args)
    config["completion_only_loss"] = bool(getattr(args, "completion_only_loss", True))
    config["train_examples"] = len(train_rows)
    config["val_examples"] = len(val_rows)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "train_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    if args.dry_run:
        return {"status": "dry_run_ok", "config": config}

    import gc

    import torch
    import transformers
    from datasets import Dataset
    from peft import LoraConfig, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from trl import SFTConfig, SFTTrainer

    use_bf16 = supports_native_bf16(torch)
    use_fp16 = torch.cuda.is_available() and not use_bf16
    compute_dtype = torch.bfloat16 if use_bf16 else (torch.float16 if use_fp16 else torch.float32)

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=False)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    use_completion_only = bool(getattr(args, "completion_only_loss", True))
    sample_split = (
        split_chat_prompt_completion(tokenizer, train_rows[0]["messages"])
        if (use_completion_only and train_rows)
        else None
    )
    if sample_split is not None:
        train_items = [
            split_chat_prompt_completion(tokenizer, r["messages"]) for r in train_rows
        ]
        val_items = [
            split_chat_prompt_completion(tokenizer, r["messages"]) for r in val_rows
        ]
        if all(x is not None for x in train_items) and all(x is not None for x in val_items):
            train_ds = Dataset.from_list(train_items)  # type: ignore[arg-type]
            val_ds = Dataset.from_list(val_items)  # type: ignore[arg-type]
            dataset_mode = "prompt_completion"
        else:
            train_ds = Dataset.from_list(
                [{"text": _format_chat_non_thinking(tokenizer, r["messages"])} for r in train_rows]
            )
            val_ds = Dataset.from_list(
                [{"text": _format_chat_non_thinking(tokenizer, r["messages"])} for r in val_rows]
            )
            dataset_mode = "full_text"
    else:
        train_ds = Dataset.from_list(
            [{"text": _format_chat_non_thinking(tokenizer, r["messages"])} for r in train_rows]
        )
        val_ds = Dataset.from_list(
            [{"text": _format_chat_non_thinking(tokenizer, r["messages"])} for r in val_rows]
        )
        dataset_mode = "full_text"

    config["dataset_mode"] = dataset_mode

    quant_config = None
    if args.qlora_4bit:
        quant_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype,
        )

    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        quantization_config=quant_config,
        device_map="auto",
        trust_remote_code=False,
        **model_dtype_kwargs(transformers, compute_dtype),
    )
    model.config.use_cache = False
    if args.qlora_4bit:
        model = prepare_model_for_kbit_training(model)

    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=list(DEFAULT_LORA_TARGETS),
    )

    sft_raw_kwargs: dict[str, Any] = {
        "output_dir": str(out_dir),
        "num_train_epochs": args.epochs,
        "per_device_train_batch_size": args.batch_size,
        "per_device_eval_batch_size": args.batch_size,
        "gradient_accumulation_steps": args.grad_accumulation,
        "learning_rate": args.learning_rate,
        "lr_scheduler_type": "cosine",
        "warmup_steps": 25,
        "weight_decay": 0.01,
        "bf16": use_bf16,
        "fp16": use_fp16,
        "gradient_checkpointing": True,
        "group_by_length": True,
        "dataloader_num_workers": 2,
        "logging_steps": 20,
        "eval_strategy": "steps",
        "eval_steps": args.eval_steps,
        "save_strategy": "steps",
        "save_steps": args.save_steps,
        "save_total_limit": 2,
        "load_best_model_at_end": True,
        "metric_for_best_model": "eval_loss",
        "max_length": args.max_seq_length,
        "seed": args.seed,
        "report_to": "none",
    }
    if dataset_mode == "prompt_completion":
        sft_raw_kwargs["completion_only_loss"] = True
    else:
        sft_raw_kwargs["dataset_text_field"] = "text"

    sft_cfg = SFTConfig(**filter_dataclass_kwargs(SFTConfig, sft_raw_kwargs))

    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        peft_config=lora_cfg,
        args=sft_cfg,
    )
    trainer.train()

    adapter_dir = out_dir / "final_adapter"
    trainer.model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))

    result: dict[str, Any] = {
        "status": "trained",
        "adapter_dir": str(adapter_dir),
        "dataset_mode": dataset_mode,
        "config": config,
    }

    if args.merge_output and not args.qlora_4bit:
        merged_dir = Path(args.merge_output)
        merged_dir.mkdir(parents=True, exist_ok=True)
        merged = trainer.model.merge_and_unload()
        merged.save_pretrained(str(merged_dir))
        tokenizer.save_pretrained(str(merged_dir))
        result["merged_dir"] = str(merged_dir)
    elif args.merge_output and args.qlora_4bit:
        # Clean unquantized merge avoids dequantization artifacts when merging QLoRA adapters
        from peft import PeftModel

        del trainer, model
        gc.collect()
        torch.cuda.empty_cache()
        base_unquant = AutoModelForCausalLM.from_pretrained(
            args.model,
            device_map="auto",
            trust_remote_code=False,
            **model_dtype_kwargs(transformers, compute_dtype),
        )
        merged = PeftModel.from_pretrained(base_unquant, str(adapter_dir)).merge_and_unload()
        merged_dir = Path(args.merge_output)
        merged_dir.mkdir(parents=True, exist_ok=True)
        merged.save_pretrained(str(merged_dir))
        tokenizer.save_pretrained(str(merged_dir))
        result["merged_dir"] = str(merged_dir)

    return result


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Stage 3a LoRA/QLoRA SFT on Qwen3-4B for Colab A100/L4 or CUDA GPUs."
    )
    parser.add_argument("--model", default="Qwen/Qwen3-4B")
    parser.add_argument("--train", default="data/generated/sft_poc_v1/train.jsonl")
    parser.add_argument("--val", default="data/generated/sft_poc_v1/val.jsonl")
    parser.add_argument("--output-dir", default="checkpoints/qwen3_4b_sft_lora")
    parser.add_argument("--merge-output", default="checkpoints/qwen3_4b_sft_merged")
    parser.add_argument("--epochs", type=float, default=2.0)
    parser.add_argument("--learning-rate", type=float, default=1.5e-4)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accumulation", type=int, default=4)
    parser.add_argument("--max-seq-length", type=int, default=1536)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--eval-steps", type=int, default=200)
    parser.add_argument("--save-steps", type=int, default=200)
    parser.add_argument(
        "--completion-only-loss",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Mask system/user prompt tokens so SFT loss trains only on assistant JSON completions (default: True).",
    )
    parser.add_argument(
        "--qlora-4bit",
        action="store_true",
        help="Enable 4-bit NF4 QLoRA (recommended on 16-24 GB GPUs like Colab L4/T4; omit for full bf16 LoRA on A100).",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dry-run", action="store_true", help="Validate dataset paths and config without GPU.")
    args = parser.parse_args(argv)

    summary = run_sft(args)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
