"""Prepare audited Phase 2 SFT datasets for MLX LoRA, TRL SFT, and TRL GRPO RL."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

from evals.grader import load_benchmark


def export_mlx_chat_splits(
    train_path: str | Path,
    val_path: str | Path,
    output_dir: str | Path,
) -> dict[str, Any]:
    """Export minimal {'messages': [...]} train.jsonl + valid.jsonl expected by mlx_lm.lora."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    counts: dict[str, int] = {}
    for src, dst_name in ((train_path, "train.jsonl"), (val_path, "valid.jsonl")):
        rows = load_benchmark(src)
        dst = out / dst_name
        with dst.open("w", encoding="utf-8") as fh:
            for row in rows:
                fh.write(json.dumps({"messages": row["messages"]}, ensure_ascii=False) + "\n")
        counts[dst_name] = len(rows)

    return {"output_dir": str(out), "counts": counts}


def export_grpo_prompt_dataset(
    sft_train_path: str | Path,
    output_path: str | Path,
    max_examples: int | None = 1500,
) -> dict[str, Any]:
    """Convert audited SFT training rows into prompt + deterministic reward metadata for GRPO RL.

    Zero leakage: derived strictly from Phase 2 train.jsonl (never v0_dev.jsonl or v1_test.jsonl).
    """
    rows = load_benchmark(sft_train_path)
    if max_examples is not None:
        rows = rows[:max_examples]

    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    written = 0
    with out_file.open("w", encoding="utf-8") as fh:
        for row in rows:
            msgs = row["messages"]
            prompt_msgs = [msgs[0], msgs[1]]
            target_obj = json.loads(msgs[2]["content"])
            mode = row["mode"]
            bucket = row["bucket"]

            meta: dict[str, Any] = {
                "id": row["id"],
                "bucket": bucket,
                "sub_type": row.get("sub_type", ""),
                "mode": mode,
            }

            if mode == "draft":
                meta["prompt"] = msgs[1]["content"]
                if bucket == "pure_local":
                    meta["expect_checks"] = False
                elif bucket in {"live_freshness", "private_public_mixed"}:
                    meta["expect_checks"] = True
                    if row.get("forbidden_private_strings"):
                        meta["forbidden_private_strings"] = row["forbidden_private_strings"]
                else:
                    meta["expect_checks"] = "optional"
                    # Derive deterministic check for confident offline vs blind-spot defer
                    if target_obj.get("pending_checks"):
                        meta["ground_truth_patterns"] = []
                    else:
                        draft_text = str(target_obj.get("draft_markdown", "")).strip().rstrip(".")
                        if draft_text:
                            import re

                            meta["ground_truth_patterns"] = [re.escape(draft_text)]
            else:
                user_payload = json.loads(msgs[1]["content"])
                meta["prompt"] = user_payload.get("original_user_prompt", "")
                meta["offline_draft"] = user_payload.get("offline_draft", {})
                meta["expected_status"] = target_obj.get("status")
                meta["expected_unresolved_ids"] = target_obj.get("unresolved_check_ids", [])

            fh.write(
                json.dumps({"prompt": prompt_msgs, "meta": meta}, ensure_ascii=False) + "\n"
            )
            written += 1

    return {"output_path": str(out_file), "count": written}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Convert audited Phase 2 SFT splits for MLX LoRA and TRL GRPO."
    )
    parser.add_argument("--train", default="data/generated/sft_poc_v1/train.jsonl")
    parser.add_argument("--val", default="data/generated/sft_poc_v1/val.jsonl")
    parser.add_argument("--mlx-out", default="data/generated/mlx_sft_poc_v1")
    parser.add_argument("--grpo-out", default="data/generated/grpo_prompts_poc_v1.jsonl")
    parser.add_argument("--grpo-max", type=int, default=1500)
    args = parser.parse_args(argv)

    mlx_info = export_mlx_chat_splits(args.train, args.val, args.mlx_out)
    grpo_info = export_grpo_prompt_dataset(args.train, args.grpo_out, max_examples=args.grpo_max)
    print(json.dumps({"mlx": mlx_info, "grpo": grpo_info}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
