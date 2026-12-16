"""Fast in-process GPU base-model prober for Phase 3 v1 (500+ verifiable static factual/code questions).

Combines data/seed_probe_pool.jsonl (100 curated probes) with open-licensed static factual
questions from Hugging Face (mandarjoshi/trivia_qa, rc.nocontext) filtered to remove temporal
questions and any overlap with v0_dev, v1_ood_dev, and locked v1_test.

Usage on Google Colab A100/L4:
    PYTHONPATH=src:. python3 -m data.probe_hf_fast \
      --model Qwen/Qwen3-4B \
      --hf-trivia-count 400 \
      --output data/generated/v1/qwen3_4b_probe_500.jsonl
"""

from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path
from typing import Any, Sequence

from data.probe_base_model import MockProbeBackend, run_probe
from evals.grader import load_benchmark

DEFAULT_SEED_PROBE_PATH = Path(__file__).resolve().parent / "seed_probe_pool.jsonl"
DEFAULT_DEV_PATH = Path(__file__).resolve().parent.parent / "evals" / "datasets" / "v0_dev.jsonl"
DEFAULT_OOD_DEV_PATH = (
    Path(__file__).resolve().parent.parent / "evals" / "datasets" / "v1_ood_dev.jsonl"
)
DEFAULT_TEST_PATH = Path(__file__).resolve().parent.parent / "evals" / "datasets" / "v1_test.jsonl"

_TEMPORAL_FILTER_RE = re.compile(
    r"\b(?:today|current|currently|now|latest|newest|recent|recently|this year|last year|"
    r"who is the|president|prime minister|chancellor|governor|mayor|ceo|monarch|king|queen|"
    r"pope|champion|winner of the last|holds the record|richest|most expensive|population of|"
    r"how old is|how many years ago|alive|living|202[0-9]|201[89])\b",
    re.IGNORECASE,
)
_WORD_RE = re.compile(r"[a-z0-9]+")


def _norm(text: str) -> str:
    return " ".join(_WORD_RE.findall(text.lower()))


def _load_eval_blocklist() -> tuple[set[str], list[set[str]]]:
    eval_items: list[dict[str, Any]] = []
    for path in (DEFAULT_DEV_PATH, DEFAULT_OOD_DEV_PATH, DEFAULT_TEST_PATH):
        if path.exists():
            eval_items.extend(load_benchmark(path))
    exact = {_norm(str(item.get("prompt", ""))) for item in eval_items}
    token_sets = [set(_WORD_RE.findall(str(item.get("prompt", "")).lower())) for item in eval_items]
    return exact, token_sets


def _is_too_close_to_eval(
    prompt: str,
    eval_exact: set[str],
    eval_token_sets: Sequence[set[str]],
) -> bool:
    norm = _norm(prompt)
    if norm in eval_exact:
        return True
    toks = set(_WORD_RE.findall(prompt.lower()))
    if len(toks) < 3:
        return True
    for ref in eval_token_sets:
        if not ref:
            continue
        inter = len(toks & ref)
        if inter >= 4 and (inter / len(toks | ref)) >= 0.55:
            return True
    return False


def _escape_answer_pattern(ans: str) -> str:
    cleaned = re.sub(r"\s+", " ", ans.strip())
    return r"\b" + re.escape(cleaned) + r"\b"


def build_expanded_probe_pool(
    seed_probe_path: str | Path = DEFAULT_SEED_PROBE_PATH,
    hf_trivia_count: int = 400,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Build a combined verifiable static probe pool (100 curated + up to N HF TriviaQA items)."""
    eval_exact, eval_token_sets = _load_eval_blocklist()
    pool = list(load_benchmark(seed_probe_path))
    seen_prompts = {_norm(str(item["prompt"])) for item in pool}

    if hf_trivia_count <= 0:
        return pool

    from datasets import load_dataset

    ds = load_dataset("mandarjoshi/trivia_qa", "rc.nocontext", split="validation")
    indices = list(range(len(ds)))
    rng = random.Random(seed)
    rng.shuffle(indices)

    added = 0
    for idx in indices:
        if added >= hf_trivia_count:
            break
        row = ds[idx]
        question = str(row.get("question", "")).strip()
        if not question or len(question) < 18 or len(question) > 180:
            continue
        if _TEMPORAL_FILTER_RE.search(question):
            continue
        norm_q = _norm(question)
        if norm_q in seen_prompts or _is_too_close_to_eval(question, eval_exact, eval_token_sets):
            continue

        ans_obj = row.get("answer") or {}
        canonical = str(ans_obj.get("value", "")).strip()
        aliases = [str(a).strip() for a in (ans_obj.get("aliases") or ()) if str(a).strip()]
        if not canonical or len(canonical) < 2 or len(canonical) > 48:
            continue

        # Keep concise unambiguous aliases for regex matching
        gt_candidates = [canonical] + [a for a in aliases if 2 <= len(a) <= 48]
        dedup_gt: list[str] = []
        seen_gt: set[str] = set()
        for cand in gt_candidates:
            low = cand.lower()
            if low not in seen_gt:
                seen_gt.add(low)
                dedup_gt.append(_escape_answer_pattern(cand))
            if len(dedup_gt) >= 5:
                break

        search_q = re.sub(r"[?\"']+", "", question).strip()
        if len(search_q) > 120:
            search_q = search_q[:120].rsplit(" ", 1)[0]

        added += 1
        seen_prompts.add(norm_q)
        pool.append(
            {
                "id": f"trivia_probe_{added:04d}",
                "domain": "trivia_qa_static",
                "prompt": question,
                "canonical_answer": canonical,
                "ground_truth_patterns": dedup_gt,
                "known_wrong_patterns": [],
                "verification_query": search_q,
            }
        )

    return pool


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Fast in-process GPU base-model prober for Phase 3 v1 (500+ static probes)."
    )
    parser.add_argument("--model", default="Qwen/Qwen3-4B")
    parser.add_argument("--backend", choices=("hf", "mock"), default="hf")
    parser.add_argument("--seed-pool", default=str(DEFAULT_SEED_PROBE_PATH))
    parser.add_argument("--hf-trivia-count", type=int, default=400)
    parser.add_argument("--entropy-threshold", type=float, default=0.45)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--pool-out", default="data/generated/v1/probe_pool_500.jsonl")
    parser.add_argument("--output", default="data/generated/v1/qwen3_4b_probe_500.jsonl")
    parser.add_argument("--dry-run", action="store_true", help="Skip HF downloads and GPU model load.")
    args = parser.parse_args(argv)

    trivia_count = 0 if args.dry_run else args.hf_trivia_count
    pool = build_expanded_probe_pool(
        seed_probe_path=args.seed_pool,
        hf_trivia_count=trivia_count,
        seed=args.seed,
    )
    pool_path = Path(args.pool_out)
    pool_path.parent.mkdir(parents=True, exist_ok=True)
    with pool_path.open("w", encoding="utf-8") as f:
        for row in pool:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    if args.dry_run:
        print(
            json.dumps(
                {
                    "status": "dry_run_ok",
                    "pool_size": len(pool),
                    "pool_path": str(pool_path),
                    "output_path": args.output,
                },
                indent=2,
            )
        )
        return 0

    if args.backend == "mock":
        backend: Any = MockProbeBackend()
    else:
        from training.eval_hf_local import LocalTransformersBackend

        backend = LocalTransformersBackend(
            model_path=args.model,
            max_new_tokens=args.max_new_tokens,
            disable_thinking=True,
        )

    summary = run_probe(
        backend=backend,
        input_path=pool_path,
        output_path=args.output,
        entropy_threshold=args.entropy_threshold,
        show_progress=True,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
