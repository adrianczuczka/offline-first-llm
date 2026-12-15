"""Local Apple Silicon LoRA SFT launcher using mlx-lm (zero cloud GPU cost).

Usage on MacBook Pro:
    pip install -r training/requirements-mlx.txt
    PYTHONPATH=src:. python3 -m training.train_sft_mlx \
      --train data/generated/sft_poc_v1/train.jsonl \
      --val data/generated/sft_poc_v1/val.jsonl \
      --output-dir checkpoints/qwen3_4b_sft_mlx
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Sequence

from training.prep_training_data import export_mlx_chat_splits


def build_mlx_lora_command(
    model_id: str,
    mlx_data_dir: str | Path,
    adapter_dir: str | Path,
    iters: int = 800,
    batch_size: int = 2,
    grad_accumulation: int = 8,
    learning_rate: float = 1e-4,
    num_layers: int = 16,
    max_seq_length: int = 1536,
    val_batches: int = 25,
    steps_per_eval: int = 100,
) -> list[str]:
    """Construct the mlx_lm.lora CLI command."""
    return [
        sys.executable,
        "-m",
        "mlx_lm",
        "lora",
        "--model",
        model_id,
        "--train",
        "--data",
        str(mlx_data_dir),
        "--adapter-path",
        str(adapter_dir),
        "--iters",
        str(iters),
        "--batch-size",
        str(batch_size),
        "--grad-accumulation-steps",
        str(grad_accumulation),
        "--learning-rate",
        str(learning_rate),
        "--num-layers",
        str(num_layers),
        "--max-seq-length",
        str(max_seq_length),
        "--val-batches",
        str(val_batches),
        "--steps-per-eval",
        str(steps_per_eval),
        "--grad-checkpoint",
    ]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run local Apple Silicon LoRA SFT on Qwen3-4B using mlx-lm."
    )
    parser.add_argument(
        "--model",
        default="mlx-community/Qwen3-4B-4bit",
        help="Hugging Face MLX 4-bit model repo for Apple Silicon.",
    )
    parser.add_argument("--train", default="data/generated/sft_poc_v1/train.jsonl")
    parser.add_argument("--val", default="data/generated/sft_poc_v1/val.jsonl")
    parser.add_argument("--mlx-data-dir", default="data/generated/mlx_sft_poc_v1")
    parser.add_argument("--output-dir", default="checkpoints/qwen3_4b_sft_mlx")
    parser.add_argument("--iters", type=int, default=800)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accumulation", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--num-layers", type=int, default=16)
    parser.add_argument("--max-seq-length", type=int, default=1536)
    parser.add_argument("--dry-run", action="store_true", help="Prepare data and print command without launching.")
    args = parser.parse_args(argv)

    prep = export_mlx_chat_splits(args.train, args.val, args.mlx_data_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cmd = build_mlx_lora_command(
        model_id=args.model,
        mlx_data_dir=args.mlx_data_dir,
        adapter_dir=out_dir / "adapters",
        iters=args.iters,
        batch_size=args.batch_size,
        grad_accumulation=args.grad_accumulation,
        learning_rate=args.learning_rate,
        num_layers=args.num_layers,
        max_seq_length=args.max_seq_length,
    )

    print(json.dumps({"prepared_data": prep, "command": cmd}, indent=2))
    if args.dry_run:
        return 0

    subprocess.run(cmd, check=True)
    print(
        "\nLoRA SFT finished. To evaluate locally with evals/runner.py:\n"
        f"  python3 -m mlx_lm server --model {args.model} --adapter-path {out_dir / 'adapters'} --port 8080\n"
        "  PYTHONPATH=src:. python3 -m evals.runner --backend openai --base-url http://127.0.0.1:8080/v1 "
        "--model qwen3-4b-sft-mlx --dataset evals/datasets/v0_dev.jsonl --disable-thinking "
        "--output results/qwen3_4b_sft_mlx_dev.json"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
