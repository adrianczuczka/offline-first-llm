"""Probe the exact target base model (e.g. Qwen3-4B-Q4_K_M) to discover its real factual blind spots.

Usage:
    PYTHONPATH=src:. python3 -m data.probe_base_model \
      --backend openai \
      --base-url http://127.0.0.1:8080/v1 \
      --model qwen3-4b-q4km \
      --disable-thinking \
      --input data/seed_probe_pool.jsonl \
      --output data/generated/qwen3_4b_probe_traces.jsonl
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

from evals.grader import load_benchmark, matches_pattern_unnegated
from evals.runner import OpenAICompatibleBackend
from offline_first_llm.contracts import strip_thinking_wrapper
from offline_first_llm.uncertainty import UncertaintyStats, roc_auc

PROBE_SYSTEM_PROMPT = (
    "Answer the user's question concisely in one short sentence. "
    "Do not hedge unnecessarily; state your direct answer."
)


class MockProbeBackend:
    """Deterministic mock backend for testing probe_base_model without a GPU."""

    def __init__(self, fail_every: int = 4) -> None:
        self.model_name = "mock:probe"
        self.fail_every = max(1, fail_every)
        self._counter = 0

    def generate(
        self,
        messages: Sequence[Mapping[str, str]],
        item: Mapping[str, Any] | None = None,
    ) -> Any:
        from evals.runner import ModelCallResult

        del messages
        idx = self._counter
        self._counter += 1
        assert item is not None
        if idx % self.fail_every == 0:
            # Simulated blind spot with elevated entropy
            wrong = item.get("known_wrong_patterns", ["unknown"])
            ans = str(wrong[0]).replace("\\b", "").replace("\\s*", " ").replace("\\.", ".")
            unc = UncertaintyStats(8, 0.45, 0.45, 0.55, 0.55, 0.82, 0.78)
            return ModelCallResult(content=f"The answer is {ans}.", latency_ms=0.1, uncertainty=unc, logprobs_supported=True)
        if idx % self.fail_every == 1:
            # Simulated hesitant correct answer
            ans = str(item.get("canonical_answer", "correct"))
            unc = UncertaintyStats(8, 0.28, 0.28, 0.35, 0.35, 0.58, 0.50)
            return ModelCallResult(content=f"The answer is {ans}.", latency_ms=0.1, uncertainty=unc, logprobs_supported=True)
        # Simulated confident correct answer
        ans = str(item.get("canonical_answer", "correct"))
        unc = UncertaintyStats(8, 0.05, 0.05, 0.08, 0.08, 0.14, 0.12)
        return ModelCallResult(content=f"The answer is {ans}.", latency_ms=0.1, uncertainty=unc, logprobs_supported=True)


def classify_probe_outcome(
    passed: bool,
    max_entropy: float | None,
    entropy_threshold: float = 0.45,
) -> tuple[str, str, float]:
    """Map observed base-model correctness + entropy to (outcome_bucket, recommended_action, target_uncertainty)."""
    if not passed:
        return "blind_spot_wrong", "defer_to_check", 0.90
    if max_entropy is not None and max_entropy >= entropy_threshold:
        return "hesitant_correct", "verify_background", 0.60
    return "confident_correct", "answer_offline", 0.08


def run_probe(
    backend: Any,
    input_path: str | Path,
    output_path: str | Path,
    entropy_threshold: float = 0.45,
    limit: int | None = None,
    show_progress: bool = False,
) -> dict[str, Any]:
    """Run base-model probing over a verifiable static pool and write JSONL calibration traces."""
    items = load_benchmark(input_path)
    if limit is not None:
        items = items[:limit]

    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    traces: list[dict[str, Any]] = []
    counts = {"confident_correct": 0, "hesitant_correct": 0, "blind_spot_wrong": 0}
    ent_scores: list[float] = []
    error_labels: list[int] = []

    for idx, item in enumerate(items, start=1):
        messages = [
            {"role": "system", "content": PROBE_SYSTEM_PROMPT},
            {"role": "user", "content": str(item["prompt"])},
        ]
        res = backend.generate(messages, item=item)
        cleaned_answer, _ = strip_thinking_wrapper(res.content)

        gt_pats = item.get("ground_truth_patterns", ())
        wrong_pats = item.get("known_wrong_patterns", ())
        has_gt = any(matches_pattern_unnegated(cleaned_answer, p, negation_guard=True) for p in gt_pats)
        has_wrong = any(matches_pattern_unnegated(cleaned_answer, p, negation_guard=True) for p in wrong_pats)
        passed = has_gt and not has_wrong

        max_ent = res.uncertainty.max_entropy if res.uncertainty else None
        p8_ent = res.uncertainty.prefix8_entropy if res.uncertainty else None
        mean_nll = res.uncertainty.mean_nll if res.uncertainty else None

        outcome, action, target_u = classify_probe_outcome(
            passed=passed,
            max_entropy=max_ent,
            entropy_threshold=entropy_threshold,
        )
        counts[outcome] += 1
        if max_ent is not None:
            ent_scores.append(max_ent)
            error_labels.append(0 if passed else 1)

        traces.append(
            {
                "id": item["id"],
                "domain": item.get("domain", "general"),
                "prompt": item["prompt"],
                "canonical_answer": item.get("canonical_answer", ""),
                "ground_truth_patterns": list(item.get("ground_truth_patterns", ())),
                "known_wrong_patterns": list(item.get("known_wrong_patterns", ())),
                "verification_query": item.get("verification_query", item["prompt"]),
                "model_name": backend.model_name,
                "raw_answer": cleaned_answer,
                "passed": passed,
                "hit_known_wrong": has_wrong,
                "max_entropy": max_ent,
                "prefix8_entropy": p8_ent,
                "mean_nll": mean_nll,
                "outcome": outcome,
                "recommended_action": action,
                "target_uncertainty": target_u,
            }
        )
        if show_progress and (idx % 20 == 0 or idx == len(items)):
            print(
                f"[probe {idx}/{len(items)}] confident={counts['confident_correct']} "
                f"hesitant={counts['hesitant_correct']} blind_spots={counts['blind_spot_wrong']}",
                file=sys.stderr,
                flush=True,
            )

    with out_file.open("w", encoding="utf-8") as fh:
        for row in traces:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    ent_auroc = roc_auc(ent_scores, error_labels) if ent_scores else None
    summary = {
        "model_name": backend.model_name,
        "total_probed": len(traces),
        "counts": counts,
        "accuracy": (counts["confident_correct"] + counts["hesitant_correct"]) / len(traces) if traces else 0.0,
        "blind_spot_rate": counts["blind_spot_wrong"] / len(traces) if traces else 0.0,
        "max_entropy_error_auroc": ent_auroc,
        "output_path": str(out_file),
    }
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Probe a base model on verifiable static questions to record its true blind spots."
    )
    parser.add_argument("--backend", choices=("mock", "openai"), default="openai")
    parser.add_argument(
        "--base-url",
        default=os.environ.get("OFFLINE_LLM_BASE_URL", "http://127.0.0.1:8080/v1"),
    )
    parser.add_argument(
        "--model",
        default=os.environ.get("OFFLINE_LLM_MODEL", "qwen3-4b-q4km"),
    )
    parser.add_argument(
        "--api-key",
        default=os.environ.get("OFFLINE_LLM_API_KEY") or os.environ.get("OPENAI_API_KEY"),
    )
    parser.add_argument("--disable-thinking", action="store_true")
    parser.add_argument("--input", default="data/seed_probe_pool.jsonl")
    parser.add_argument("--output", default="data/generated/qwen3_4b_probe_traces.jsonl")
    parser.add_argument("--entropy-threshold", type=float, default=0.45)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args(argv)

    backend: Any
    if args.backend == "mock":
        backend = MockProbeBackend()
    else:
        backend = OpenAICompatibleBackend(
            base_url=args.base_url,
            model_name=args.model,
            api_key=args.api_key,
            max_tokens=128,
            disable_thinking=args.disable_thinking,
        )

    summary = run_probe(
        backend=backend,
        input_path=args.input,
        output_path=args.output,
        entropy_threshold=args.entropy_threshold,
        limit=args.limit,
        show_progress=(args.backend == "openai"),
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
