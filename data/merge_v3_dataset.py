"""Merge teacher-distilled v3.0 rows with real base-model probes and pure-local replay.

Produces strictly 4-way disjoint splits ready for Colab A100 SFT + GRPO + calibrator fitting:
  - train.jsonl          (~8,000–10,000 rows: distilled v3.0 + real probes + pure-local/replay)
  - val.jsonl            (strictly disjoint validation split grouped by root conversation)
  - cal.jsonl            (held-out draft benchmark items for fitting the <1 ms calibrator)
  - grpo_prompts.jsonl   (disjoint harder prompts for Stage 3b GRPO calibration)
  - imatrix_calib.txt    (balanced English/code/JSON text for llama-imatrix Q4_K_M quantization)

Runs `validate_sft_splits()` at the end and fails non-zero if any contract, privacy,
boilerplate, or eval-contamination check fails.

Usage:
    PYTHONPATH=src:. python3 -m data.merge_v3_dataset \
      --distilled data/generated/v3_run/distilled_rows.jsonl \
      --probe-traces /content/drive/MyDrive/offline-first-llm/qwen3_1_7b_probe_1600.jsonl \
      --output-dir data/generated/v3_merged
"""

from __future__ import annotations

import argparse
import json
import random
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

from data.build_v1_dataset import (
    DEFAULT_CONV_DEV_PATH,
    DEFAULT_DEV_PATH,
    DEFAULT_OOD_DEV_PATH,
    DEFAULT_TEST_PATH,
    DEFAULT_V2_STATIC_DEV_PATH,
    DEFAULT_V3_UX_DEV_PATH,
    _load_eval_filter_with_ood,
    build_v1_dataset,
)
from data.distill_v3_dataset import has_banned_boilerplate, is_prompt_contaminated
from data.validate_sft_dataset import (
    _extract_user_prompts,
    _norm_text,
    validate_sft_splits,
)
from evals.grader import load_benchmark


def merge_v3_splits(
    distilled_path: str | Path,
    output_dir: str | Path,
    probe_traces_path: str | Path | None = None,
    hf_replay: bool = False,
    base_sft_size: int = 4800,
    base_val_size: int = 500,
    cal_size: int = 400,
    grpo_size: int = 1200,
    distilled_val_ratio: float = 0.10,
    seed: int = 303,
) -> dict[str, Any]:
    """Merge distilled v3.0 rows into a 4-way disjoint v1 base dataset and validate."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)

    # 1. Build base splits (real model probes + pure-local/replay + cal + GRPO + imatrix)
    with tempfile.TemporaryDirectory() as tmp:
        base_summary = build_v1_dataset(
            output_dir=tmp,
            probe_traces_path=probe_traces_path,
            hf_replay=hf_replay,
            sft_size=base_sft_size,
            val_size=base_val_size,
            cal_size=cal_size,
            grpo_size=grpo_size,
            seed=seed,
        )
        base_train = load_benchmark(Path(tmp) / "train.jsonl")
        base_val = load_benchmark(Path(tmp) / "val.jsonl")
        cal_rows = load_benchmark(Path(tmp) / "cal.jsonl")
        grpo_rows = load_benchmark(Path(tmp) / "grpo_prompts.jsonl")
        imatrix_text = (Path(tmp) / "imatrix_calib.txt").read_text(encoding="utf-8")

    # Collect prompt norms already used in base splits to prevent cross-split leakage
    eval_exact, eval_ngrams, eval_secrets = _load_eval_filter_with_ood(
        dev_path=DEFAULT_DEV_PATH,
        ood_path=DEFAULT_OOD_DEV_PATH,
        conv_path=DEFAULT_CONV_DEV_PATH,
        v2_static_path=DEFAULT_V2_STATIC_DEV_PATH,
        v3_ux_path=DEFAULT_V3_UX_DEV_PATH,
        test_path=DEFAULT_TEST_PATH,
    )
    reserved_norms: set[str] = set()
    for row in (*base_train, *base_val):
        for p in _extract_user_prompts(row):
            reserved_norms.add(_norm_text(p))
    for row in cal_rows:
        reserved_norms.add(_norm_text(str(row.get("prompt", ""))))
    for row in grpo_rows:
        meta = row.get("meta") or {}
        if meta.get("prompt"):
            reserved_norms.add(_norm_text(str(meta["prompt"])))

    # 2. Load, filter, and group distilled rows by root Turn-1 conversation prompt
    distilled_raw = load_benchmark(distilled_path)
    by_root: dict[str, list[dict[str, Any]]] = {}
    skipped_distilled = 0
    seen_ids = {str(r.get("id")) for r in (*base_train, *base_val)}

    for idx, row in enumerate(distilled_raw):
        prompts = _extract_user_prompts(row)
        assistant_txt = str((row.get("messages") or [{}])[-1].get("content", ""))
        if has_banned_boilerplate(assistant_txt):
            skipped_distilled += 1
            continue
        if any(
            is_prompt_contaminated(p, eval_exact, eval_ngrams, eval_secrets)
            or _norm_text(p) in reserved_norms
            for p in prompts
        ):
            skipped_distilled += 1
            continue

        rid = str(row.get("id") or f"v3_dist_{idx:05d}")
        while rid in seen_ids:
            rid = f"{rid}_{idx}"
        seen_ids.add(rid)
        clean_row = {
            "id": rid,
            "bucket": row["bucket"],
            "sub_type": row.get("sub_type", "v3_distilled"),
            "mode": row["mode"],
            "messages": row["messages"],
        }
        root_key = _norm_text(prompts[0]) if prompts else rid
        by_root.setdefault(root_key, []).append(clean_row)

    root_keys = list(by_root.keys())
    rng.shuffle(root_keys)
    val_root_count = max(1, int(len(root_keys) * distilled_val_ratio)) if root_keys else 0
    dist_val = [r for k in root_keys[:val_root_count] for r in by_root[k]]
    dist_train = [r for k in root_keys[val_root_count:] for r in by_root[k]]

    merged_train = list(base_train) + dist_train
    merged_val = list(base_val) + dist_val
    rng.shuffle(merged_train)
    rng.shuffle(merged_val)

    # 3. Write final splits + enriched imatrix calibration text
    def _write_jsonl(path: Path, rows: Sequence[dict[str, Any]]) -> None:
        with path.open("w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    train_p = out_path / "train.jsonl"
    val_p = out_path / "val.jsonl"
    cal_p = out_path / "cal.jsonl"
    grpo_p = out_path / "grpo_prompts.jsonl"
    imatrix_p = out_path / "imatrix_calib.txt"

    _write_jsonl(train_p, merged_train)
    _write_jsonl(val_p, merged_val)
    _write_jsonl(cal_p, cal_rows)
    _write_jsonl(grpo_p, grpo_rows)

    # Append a sample of distilled JSON + prose into imatrix_calib.txt for Q4_K_M fidelity
    extra_imatrix = "\n".join(
        str(r["messages"][-1]["content"]) for r in dist_train[:250]
    )
    imatrix_p.write_text(imatrix_text + "\n" + extra_imatrix + "\n", encoding="utf-8")

    # 4. Run full strict dataset audit
    audit = validate_sft_splits(train_p, val_p)
    summary = {
        "passed": audit["passed"],
        "base_probe_source": base_summary["probe_source"],
        "base_train_count": len(base_train),
        "distilled_train_count": len(dist_train),
        "distilled_val_count": len(dist_val),
        "skipped_distilled": skipped_distilled,
        "merged_train_count": len(merged_train),
        "merged_val_count": len(merged_val),
        "cal_count": len(cal_rows),
        "grpo_count": len(grpo_rows),
        "train_modes": dict(Counter(r["mode"] for r in merged_train)),
        "train_multiturn_count": sum(1 for r in merged_train if len(r["messages"]) > 3),
        "audit": audit,
        "output_dir": str(out_path),
    }
    (out_path / "merge_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Merge teacher-distilled v3.0 rows with probes and replay into 4-way disjoint splits."
    )
    parser.add_argument("--distilled", required=True, help="Path to distilled_rows.jsonl")
    parser.add_argument("--probe-traces", default=None, help="Path to real base-model probe JSONL")
    parser.add_argument("--hf-replay", action="store_true")
    parser.add_argument("--base-sft-size", type=int, default=4800)
    parser.add_argument("--base-val-size", type=int, default=500)
    parser.add_argument("--cal-size", type=int, default=400)
    parser.add_argument("--grpo-size", type=int, default=1200)
    parser.add_argument("--seed", type=int, default=303)
    parser.add_argument("--output-dir", default="data/generated/v3_merged")
    args = parser.parse_args(argv)

    summary = merge_v3_splits(
        distilled_path=args.distilled,
        output_dir=args.output_dir,
        probe_traces_path=args.probe_traces,
        hf_replay=args.hf_replay,
        base_sft_size=args.base_sft_size,
        base_val_size=args.base_val_size,
        cal_size=args.cal_size,
        grpo_size=args.grpo_size,
        seed=args.seed,
    )
    print(json.dumps(summary, indent=2))
    return 0 if summary["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
