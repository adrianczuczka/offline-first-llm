"""Stage 3b GRPO calibration RL trainer (Colab A100 40GB/80GB or CUDA GPU) using TRL GRPOTrainer.

Usage on Google Colab A100 after Stage 3a SFT:
    PYTHONPATH=src:. python3 -m training.prep_training_data \
      --train data/generated/sft_poc_v1/train.jsonl \
      --val data/generated/sft_poc_v1/val.jsonl

    PYTHONPATH=src:. python3 -m training.train_grpo_trl \
      --model checkpoints/qwen3_4b_sft_merged \
      --prompts data/generated/grpo_prompts_poc_v1.jsonl \
      --output-dir checkpoints/qwen3_4b_grpo_lora \
      --merge-output checkpoints/qwen3_4b_grpo_merged
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

from evals.grader import DEFAULT_CORPUS_PATH, load_benchmark
from training.rewards import make_trl_grpo_reward_func
from training.train_sft_trl import (
    DEFAULT_LORA_TARGETS,
    filter_dataclass_kwargs,
    model_dtype_kwargs,
    supports_native_bf16,
)


class CollapseGuardState:
    """Pure-Python state machine detecting GRPO zero-variance / entropy collapse."""

    def __init__(
        self,
        patience: int = 3,
        min_step: int = 30,
        zero_std_threshold: float = 0.95,
        entropy_threshold: float = 0.002,
    ) -> None:
        self.patience = patience
        self.min_step = min_step
        self.zero_std_threshold = zero_std_threshold
        self.entropy_threshold = entropy_threshold
        self.consecutive_collapsed = 0
        self.triggered_step: int | None = None

    def observe(self, global_step: int, logs: dict[str, Any] | None) -> bool:
        """Return True when training should stop early due to sustained collapse."""
        if self.patience <= 0 or global_step < self.min_step or not logs:
            return False
        try:
            frac_zero = float(logs.get("frac_reward_zero_std", 0.0))
            entropy = float(logs.get("entropy", 1.0))
        except (TypeError, ValueError):
            return False
        if frac_zero >= self.zero_std_threshold and entropy <= self.entropy_threshold:
            self.consecutive_collapsed += 1
        else:
            self.consecutive_collapsed = 0
        if self.consecutive_collapsed >= self.patience:
            self.triggered_step = global_step
            return True
        return False


def build_grpo_config_dict(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "sft_model": args.model,
        "prompts_path": args.prompts,
        "corpus_path": args.corpus,
        "output_dir": args.output_dir,
        "merge_output": args.merge_output,
        "max_steps": args.max_steps,
        "num_generations": args.num_generations,
        "learning_rate": args.learning_rate,
        "beta": args.beta,
        "temperature": args.temperature,
        "collapse_patience": args.collapse_patience,
        "batch_size": args.batch_size,
        "grad_accumulation": args.grad_accumulation,
        "max_completion_length": args.max_completion_length,
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "qlora_4bit": args.qlora_4bit,
        "seed": args.seed,
    }


def run_grpo(args: argparse.Namespace) -> dict[str, Any]:
    """Execute GRPO calibration RL (or validate inputs when --dry-run is set)."""
    prompt_rows = load_benchmark(args.prompts)
    config = build_grpo_config_dict(args)
    config["prompt_examples"] = len(prompt_rows)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "grpo_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    # Sanity-check reward function wiring even during dry-run
    reward_fn = make_trl_grpo_reward_func(corpus_path=args.corpus)
    if args.dry_run:
        sample_score = reward_fn(["not json"], meta=[prompt_rows[0]["meta"]])
        return {
            "status": "dry_run_ok",
            "config": config,
            "sample_invalid_reward": sample_score[0],
        }

    import gc

    import torch
    import transformers
    from datasets import Dataset
    from peft import LoraConfig, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, TrainerCallback
    from trl import GRPOConfig, GRPOTrainer

    use_bf16 = supports_native_bf16(torch)
    use_fp16 = torch.cuda.is_available() and not use_bf16
    compute_dtype = torch.bfloat16 if use_bf16 else (torch.float16 if use_fp16 else torch.float32)

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=False)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    def _render_prompt(msgs: list[dict[str, str]]) -> str:
        try:
            return tokenizer.apply_chat_template(
                msgs,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError:
            return tokenizer.apply_chat_template(
                msgs,
                tokenize=False,
                add_generation_prompt=True,
            )

    train_ds = Dataset.from_list(
        [
            {
                "prompt": _render_prompt(r["prompt"]),
                "meta": json.dumps(r["meta"], ensure_ascii=False),
            }
            for r in prompt_rows
        ]
    )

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
    if args.qlora_4bit:
        model = prepare_model_for_kbit_training(model)

    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=list(DEFAULT_LORA_TARGETS),
    )

    grpo_kwargs = filter_dataclass_kwargs(
        GRPOConfig,
        {
            "output_dir": str(out_dir),
            "max_steps": args.max_steps,
            "num_generations": args.num_generations,
            "per_device_train_batch_size": args.batch_size,
            "gradient_accumulation_steps": args.grad_accumulation,
            "learning_rate": args.learning_rate,
            "beta": args.beta,
            "lr_scheduler_type": "cosine",
            "warmup_steps": 15,
            "bf16": use_bf16,
            "fp16": use_fp16,
            "gradient_checkpointing": True,
            "max_completion_length": args.max_completion_length,
            "temperature": args.temperature,
            "logging_steps": 10,
            "save_steps": 50,
            "save_total_limit": 2,
            "seed": args.seed,
            "report_to": "none",
        },
    )
    grpo_cfg = GRPOConfig(**grpo_kwargs)

    guard_state = CollapseGuardState(patience=args.collapse_patience)

    class _CollapseGuardCallback(TrainerCallback):
        def on_log(self, cb_args: Any, state: Any, control: Any, logs: dict[str, Any] | None = None, **kwargs: Any) -> Any:
            del cb_args, kwargs
            if guard_state.observe(int(state.global_step), logs):
                print(
                    f"[GRPO CollapseGuard] Stopping early at step {state.global_step}: "
                    f"sustained zero-variance / entropy collapse detected.",
                    flush=True,
                )
                control.should_training_stop = True
            return control

    trainer = GRPOTrainer(
        model=model,
        processing_class=tokenizer,
        reward_funcs=[reward_fn],
        train_dataset=train_ds,
        peft_config=lora_cfg,
        args=grpo_cfg,
        callbacks=[_CollapseGuardCallback()],
    )
    trainer.train()

    adapter_dir = out_dir / "final_adapter"
    trainer.model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))

    result: dict[str, Any] = {
        "status": "trained",
        "adapter_dir": str(adapter_dir),
        "early_stopped_collapse_step": guard_state.triggered_step,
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
        description="Stage 3b GRPO calibration RL on top of a Stage 3a SFT checkpoint."
    )
    parser.add_argument("--model", default="checkpoints/qwen3_4b_sft_merged")
    parser.add_argument("--prompts", default="data/generated/grpo_prompts_poc_v1.jsonl")
    parser.add_argument("--corpus", default=str(DEFAULT_CORPUS_PATH))
    parser.add_argument("--output-dir", default="checkpoints/qwen3_4b_grpo_lora")
    parser.add_argument("--merge-output", default="checkpoints/qwen3_4b_grpo_merged")
    parser.add_argument("--max-steps", type=int, default=200)
    parser.add_argument("--num-generations", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=1.5e-5)
    parser.add_argument("--beta", type=float, default=0.06, help="KL penalty coefficient keeping model close to SFT.")
    parser.add_argument("--temperature", type=float, default=0.9, help="Sampling temperature for rollout diversity.")
    parser.add_argument(
        "--collapse-patience",
        type=int,
        default=3,
        help="Stop early if frac_reward_zero_std>=0.95 and entropy<=0.002 for N consecutive log steps (0 disables).",
    )
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accumulation", type=int, default=4)
    parser.add_argument("--max-completion-length", type=int, default=512)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument(
        "--qlora-4bit",
        action="store_true",
        help="Enable 4-bit NF4 QLoRA for 16-24 GB GPUs (L4/T4).",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dry-run", action="store_true", help="Validate prompt dataset and reward function without GPU.")
    args = parser.parse_args(argv)

    summary = run_grpo(args)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
