"""In-process Hugging Face Transformers evaluation backend for fast Colab A100/L4 evaluation.

Evaluates a merged HF checkpoint (or base model + LoRA adapter) directly on v0_dev.jsonl
or v1_test.jsonl without starting an external HTTP server, including real per-token
logprobs and Shannon entropy from generation transition scores.

Usage on Google Colab A100/L4:
    PYTHONPATH=src:. python3 -m training.eval_hf_local \
      --model checkpoints/qwen3_4b_sft_merged \
      --dataset evals/datasets/v0_dev.jsonl \
      --output results/qwen3_4b_sft_bf16_dev.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

from evals.grader import DEFAULT_CORPUS_PATH, format_markdown_report
from evals.runner import ModelCallResult, run_evaluation
from offline_first_llm.calibration import CalibratedUncertaintyScorer
from offline_first_llm.uncertainty import UncertaintyStats, sequence_uncertainty_stats


def _render_generation_prompt(
    tokenizer: Any,
    messages: Sequence[Mapping[str, str]],
    disable_thinking: bool = True,
) -> str:
    msg_list = [dict(m) for m in messages]
    if disable_thinking:
        try:
            return tokenizer.apply_chat_template(
                msg_list,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError:
            pass
    return tokenizer.apply_chat_template(
        msg_list,
        tokenize=False,
        add_generation_prompt=True,
    )


class LocalTransformersBackend:
    """In-process PyTorch/Transformers backend compatible with evals.runner.run_evaluation."""

    def __init__(
        self,
        model_path: str,
        adapter_path: str | None = None,
        max_new_tokens: int = 768,
        disable_thinking: bool = True,
        top_logprobs: int = 5,
    ) -> None:
        import torch
        import transformers
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from training.train_sft_trl import model_dtype_kwargs, supports_native_bf16

        self.model_name = f"hf:{Path(model_path).name}" + (f"+{Path(adapter_path).name}" if adapter_path else "")
        self.max_new_tokens = max_new_tokens
        self.disable_thinking = disable_thinking
        self.top_logprobs = top_logprobs

        self._torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=False)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        load_dtype = (
            torch.bfloat16
            if supports_native_bf16(torch)
            else (torch.float16 if torch.cuda.is_available() else torch.float32)
        )
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            device_map="auto" if torch.cuda.is_available() else None,
            trust_remote_code=False,
            **model_dtype_kwargs(transformers, load_dtype),
        )
        if adapter_path:
            from peft import PeftModel

            model = PeftModel.from_pretrained(model, adapter_path)
        model.eval()
        self.model = model

    def generate(
        self,
        messages: Sequence[Mapping[str, str]],
        item: Mapping[str, Any] | None = None,
    ) -> ModelCallResult:
        del item
        torch = self._torch
        prompt_text = _render_generation_prompt(
            self.tokenizer, messages, disable_thinking=self.disable_thinking
        )
        inputs = self.tokenizer(prompt_text, return_tensors="pt")
        device = next(self.model.parameters()).device
        inputs = {k: v.to(device) for k, v in inputs.items()}
        input_len = inputs["input_ids"].shape[1]

        start = time.perf_counter()
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                return_dict_in_generate=True,
                output_scores=True,
                pad_token_id=self.tokenizer.pad_token_id,
            )
        latency_ms = (time.perf_counter() - start) * 1000.0

        gen_ids = outputs.sequences[0][input_len:]
        content = self.tokenizer.decode(gen_ids, skip_special_tokens=True)

        token_records: list[dict[str, Any]] = []
        scores = outputs.scores or ()
        for step_idx, step_logits in enumerate(scores):
            if step_idx >= len(gen_ids):
                break
            tok_id = int(gen_ids[step_idx].item())
            log_probs = torch.log_softmax(step_logits[0].float(), dim=-1)
            chosen_lp = float(log_probs[tok_id].item())
            k = min(self.top_logprobs, int(log_probs.shape[-1]))
            top_vals, top_idxs = torch.topk(log_probs, k=k)
            top_map = {
                str(int(tid.item())): float(val.item())
                for val, tid in zip(top_vals, top_idxs)
                if math.isfinite(float(val.item()))
            }
            token_records.append({"logprob": chosen_lp, "top_logprobs": top_map})

        uncertainty: UncertaintyStats | None = sequence_uncertainty_stats(token_records)
        return ModelCallResult(
            content=content,
            latency_ms=latency_ms,
            uncertainty=uncertainty,
            logprobs_supported=uncertainty is not None,
        )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate a local Hugging Face checkpoint directly on v0_dev or v1_test (ideal for Colab A100)."
    )
    parser.add_argument("--model", required=True, help="Path or HF repo ID of merged model or base model.")
    parser.add_argument("--adapter", default=None, help="Optional path to LoRA adapter directory.")
    parser.add_argument("--dataset", default="evals/datasets/v0_dev.jsonl")
    parser.add_argument("--corpus", default=str(DEFAULT_CORPUS_PATH))
    parser.add_argument("--per-bucket", type=int, default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--max-new-tokens", type=int, default=768)
    parser.add_argument(
        "--calibrator",
        default=None,
        help="Optional path to fitted Phase 4 calibrator JSON weights.",
    )
    parser.add_argument("--output", default=None)
    parser.add_argument("--dry-run", action="store_true", help="Validate paths without loading weights.")
    args = parser.parse_args(argv)

    if args.dry_run:
        print(
            json.dumps(
                {
                    "status": "dry_run_ok",
                    "model": args.model,
                    "adapter": args.adapter,
                    "dataset": args.dataset,
                },
                indent=2,
            )
        )
        return 0

    print(f"Loading {args.model}...", file=sys.stderr, flush=True)
    backend = LocalTransformersBackend(
        model_path=args.model,
        adapter_path=args.adapter,
        max_new_tokens=args.max_new_tokens,
        disable_thinking=True,
    )
    calibrator = (
        CalibratedUncertaintyScorer.from_json(args.calibrator) if args.calibrator else None
    )
    report = run_evaluation(
        backend=backend,
        dataset_path=args.dataset,
        corpus_path=args.corpus,
        limit=args.limit,
        per_bucket=args.per_bucket,
        show_progress=True,
        calibrator=calibrator,
    )
    print(format_markdown_report(report, model_name=backend.model_name))

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\nSaved JSON report to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
