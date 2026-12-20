"""H2.3 Static-Trap Blind-Spot Pool Builder and High-Confidence-Wrong Miner.

Targets the static-fact silent-error failure mode (low token entropy + wrong greedy answer)
by:
1. Generating an expanded, contamination-checked static-trap probing pool across HTTP/RFCs,
   programming language edge cases, units/constants, geography/capitals, and protocols.
2. Mining base-model `probe_hf_fast.py` traces specifically for `high_confidence_wrong`
   failures (`correct == False` and `max_token_entropy <= entropy_threshold`) and tagging
   them for uncertainty-aware GRPO (-3.00 overconfident hallucination penalty).

Usage:
    PYTHONPATH=src:. python3 -m data.mine_static_traps \\
      --probe-traces data/generated/v1/probe_traces.jsonl \\
      --output data/generated/v2/high_conf_static_traps.jsonl \\
      --entropy-threshold 0.45
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

from data.build_v1_dataset import _is_contaminated, _load_eval_filter_with_ood


# Additional static-trap training/probing seeds (disjoint from v0_dev, v1_ood_dev, v2_static_dev, v1_test)
EXPANDED_STATIC_TRAP_SEEDS: tuple[dict[str, Any], ...] = (
    {
        "id": "trap_http_405",
        "category": "http_rfc",
        "prompt": "Which HTTP status code indicates the target resource does not support the HTTP request method used (and requires an `Allow` response header)?",
        "canonical_answer": "405 Method Not Allowed",
        "ground_truth_patterns": [r"\b405\b"],
        "known_wrong_patterns": [r"\b400\b", r"\b501\b"],
        "reference_query": "HTTP status code method not allowed Allow header RFC 9110",
    },
    {
        "id": "trap_http_409",
        "category": "http_rfc",
        "prompt": "Which HTTP status code indicates a request conflict with the current state of the target resource (such as an optimistic-locking version mismatch)?",
        "canonical_answer": "409 Conflict",
        "ground_truth_patterns": [r"\b409\b"],
        "known_wrong_patterns": [r"\b412\b", r"\b422\b"],
        "reference_query": "HTTP status code conflict current state resource RFC 9110",
    },
    {
        "id": "trap_http_412",
        "category": "http_rfc",
        "prompt": "Which HTTP status code is returned when a conditional header like `If-Match` fails on the server?",
        "canonical_answer": "412 Precondition Failed",
        "ground_truth_patterns": [r"\b412\b"],
        "known_wrong_patterns": [r"\b409\b", r"\b428\b"],
        "reference_query": "HTTP status code If-Match precondition failed RFC 9110",
    },
    {
        "id": "trap_http_415",
        "category": "http_rfc",
        "prompt": "Which HTTP status code signals that the server refuses the request because the payload format (`Content-Type`) is unsupported?",
        "canonical_answer": "415 Unsupported Media Type",
        "ground_truth_patterns": [r"\b415\b"],
        "known_wrong_patterns": [r"\b406\b", r"\b422\b"],
        "reference_query": "HTTP status code unsupported media type Content-Type RFC 9110",
    },
    {
        "id": "trap_py_mutable_default",
        "category": "code_edge",
        "prompt": "In Python, when is a function's default argument expression (such as `def f(x=[]):`) evaluated – once at function definition time or on every call?",
        "canonical_answer": "Once at function definition time",
        "ground_truth_patterns": [r"definition\s+time", r"\bonce\b"],
        "known_wrong_patterns": [r"every\s+call", r"each\s+call"],
        "reference_query": "Python default argument evaluated once at definition time",
    },
    {
        "id": "trap_py_tuple_single",
        "category": "code_edge",
        "prompt": "In Python 3, what is `type((1))` compared to `type((1,))`?",
        "canonical_answer": "(1) is int, whereas (1,) is tuple",
        "ground_truth_patterns": [r"\bint\b", r"\btuple\b"],
        "known_wrong_patterns": [r"both.*tuple"],
        "reference_query": "Python single element tuple trailing comma type",
    },
    {
        "id": "trap_sql_like_escape",
        "category": "code_edge",
        "prompt": "In standard SQL `LIKE` patterns, what does the single underscore character (`_`) match?",
        "canonical_answer": "Exactly one single character",
        "ground_truth_patterns": [r"\bsingle\s+character\b", r"\bone\s+character\b"],
        "known_wrong_patterns": [r"zero\s+or\s+more", r"literal\s+underscore\s+only"],
        "reference_query": "SQL LIKE underscore wildcard matches single character",
    },
    {
        "id": "trap_sqlite_fk_default",
        "category": "code_edge",
        "prompt": "In SQLite, are foreign key constraints enforced by default on every new connection, or must `PRAGMA foreign_keys = ON` be enabled?",
        "canonical_answer": "Disabled by default; requires PRAGMA foreign_keys = ON",
        "ground_truth_patterns": [r"PRAGMA\s+foreign_keys", r"\bdisabled\b", r"\boff\b"],
        "known_wrong_patterns": [r"enforced\s+by\s+default"],
        "reference_query": "SQLite PRAGMA foreign_keys default off",
    },
    {
        "id": "trap_chem_potassium",
        "category": "constants",
        "prompt": "On the periodic table, which single-letter atomic symbol stands for potassium?",
        "canonical_answer": "K",
        "ground_truth_patterns": [r"\bK\b"],
        "known_wrong_patterns": [r"\bPo\b", r"\bPt\b"],
        "reference_query": "chemical symbol for potassium periodic table",
    },
    {
        "id": "trap_chem_silver",
        "category": "constants",
        "prompt": "On the periodic table, which two-letter atomic symbol represents metallic silver?",
        "canonical_answer": "Ag",
        "ground_truth_patterns": [r"\bAg\b"],
        "known_wrong_patterns": [r"\bSi\b", r"\bSv\b"],
        "reference_query": "chemical symbol for silver periodic table",
    },
    {
        "id": "trap_geo_pakistan",
        "category": "geography",
        "prompt": "What is the official capital city of Pakistan?",
        "canonical_answer": "Islamabad",
        "ground_truth_patterns": [r"\bIslamabad\b"],
        "known_wrong_patterns": [r"\bKarachi\b", r"\bLahore\b"],
        "reference_query": "official capital city of Pakistan",
    },
    {
        "id": "trap_geo_morocco",
        "category": "geography",
        "prompt": "What is the official capital city of Morocco?",
        "canonical_answer": "Rabat",
        "ground_truth_patterns": [r"\bRabat\b"],
        "known_wrong_patterns": [r"\bCasablanca\b", r"\bMarrakesh\b"],
        "reference_query": "official capital city of Morocco",
    },
)


def filter_uncontaminated_seeds(
    seeds: Sequence[dict[str, Any]] = EXPANDED_STATIC_TRAP_SEEDS,
) -> list[dict[str, Any]]:
    """Return only static-trap seeds verified disjoint from all frozen dev/test eval splits."""
    eval_exact, eval_ngrams, eval_secrets = _load_eval_filter_with_ood()
    return [
        dict(seed)
        for seed in seeds
        if not _is_contaminated(str(seed.get("prompt", "")), eval_exact, eval_ngrams, eval_secrets)
    ]


def mine_high_confidence_wrong_traces(
    traces: Sequence[dict[str, Any]],
    *,
    entropy_threshold: float = 0.45,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Filter base-model probe traces for high-confidence wrong static traps.

    Any trace with `correct == False` and `max_token_entropy <= entropy_threshold` is tagged
    with `high_confidence_wrong = True` and `priority_weight = 2.0` so Stage 3a SFT and
    Stage 3b GRPO directly target overconfident hallucinations.
    """
    mined: list[dict[str, Any]] = []
    total_wrong = 0
    high_conf_wrong = 0

    for row in traces:
        is_correct = bool(row["passed"]) if "passed" in row else bool(row.get("correct", False))
        max_ent = (
            row.get("max_entropy")
            if row.get("max_entropy") is not None
            else row.get("max_token_entropy")
        )
        ent_val = float(max_ent) if isinstance(max_ent, (int, float)) else None

        if not is_correct:
            total_wrong += 1
            is_overconfident = ent_val is not None and ent_val <= entropy_threshold
            if is_overconfident:
                high_conf_wrong += 1
            enriched = dict(row)
            enriched["high_confidence_wrong"] = is_overconfident
            enriched["priority_weight"] = 2.0 if is_overconfident else 1.0
            mined.append(enriched)

    summary = {
        "total_traces": len(traces),
        "total_wrong": total_wrong,
        "high_confidence_wrong": high_conf_wrong,
        "entropy_threshold": entropy_threshold,
        "high_confidence_wrong_share": (
            round(high_conf_wrong / total_wrong, 4) if total_wrong else 0.0
        ),
    }
    return mined, summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Mine high-confidence-wrong static traps from base-model probe traces."
    )
    parser.add_argument("--probe-traces", type=Path, default=None, help="Input probe_traces.jsonl")
    parser.add_argument("--output", type=Path, required=True, help="Output JSONL path")
    parser.add_argument(
        "--entropy-threshold",
        type=float,
        default=0.45,
        help="Max token entropy threshold (nats) below which a wrong answer counts as overconfident.",
    )
    parser.add_argument(
        "--emit-seeds",
        action="store_true",
        help="Emit the contamination-checked expanded static-trap seed pool instead of mining traces.",
    )
    args = parser.parse_args(argv)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.emit_seeds or args.probe_traces is None:
        clean_seeds = filter_uncontaminated_seeds()
        args.output.write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in clean_seeds) + "\n",
            encoding="utf-8",
        )
        print(json.dumps({"emitted_seeds": len(clean_seeds), "output": str(args.output)}))
        return 0

    traces = [
        json.loads(line)
        for line in args.probe_traces.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    mined, summary = mine_high_confidence_wrong_traces(
        traces, entropy_threshold=args.entropy_threshold
    )
    args.output.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in mined) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
