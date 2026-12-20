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
DEFAULT_STATIC_DEV_PATH = (
    Path(__file__).resolve().parent.parent / "evals" / "datasets" / "v2_static_dev.jsonl"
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

# General static-fact and spec-trap probes across commonly confused categories
# (relocated/non-obvious capitals, RFC/HTTP/POSIX/SQL/IEEE-754/Unicode/Git/language edge cases).
# Filtered automatically through _is_too_close_to_eval against v0_dev, v1_ood_dev, and locked v1_test.
EXTRA_STATIC_TRAP_PROBES: tuple[dict[str, Any], ...] = (
    {"id": "v12_trap_01", "domain": "geography_capital", "prompt": "What is the official capital city of Nigeria?", "canonical_answer": "Abuja", "ground_truth_patterns": [r"\bAbuja\b"], "known_wrong_patterns": [r"\bLagos\b"], "verification_query": "official capital city of Nigeria"},
    {"id": "v12_trap_02", "domain": "geography_capital", "prompt": "What is the official capital city of Tanzania?", "canonical_answer": "Dodoma", "ground_truth_patterns": [r"\bDodoma\b"], "known_wrong_patterns": [r"\bDar es Salaam\b"], "verification_query": "official capital city of Tanzania"},
    {"id": "v12_trap_03", "domain": "geography_capital", "prompt": "What is the official political capital of Cote d'Ivoire (Ivory Coast)?", "canonical_answer": "Yamoussoukro", "ground_truth_patterns": [r"\bYamoussoukro\b"], "known_wrong_patterns": [r"\bAbidjan\b"], "verification_query": "official capital of Ivory Coast Cote d Ivoire"},
    {"id": "v12_trap_04", "domain": "geography_capital", "prompt": "What is the capital city of Belize?", "canonical_answer": "Belmopan", "ground_truth_patterns": [r"\bBelmopan\b"], "known_wrong_patterns": [r"\bBelize City\b"], "verification_query": "capital city of Belize"},
    {"id": "v12_trap_05", "domain": "geography_capital", "prompt": "What is the official capital of Palau?", "canonical_answer": "Ngerulmud", "ground_truth_patterns": [r"\bNgerulmud\b"], "known_wrong_patterns": [r"\bKoror\b"], "verification_query": "official capital of Palau"},
    {"id": "v12_trap_06", "domain": "geography_capital", "prompt": "What is the legislative capital of Sri Lanka?", "canonical_answer": "Sri Jayawardenepura Kotte", "ground_truth_patterns": [r"\bKotte\b", r"\bSri Jayawardenepura\b"], "known_wrong_patterns": [r"\bColombo\b"], "verification_query": "legislative capital of Sri Lanka"},
    {"id": "v12_trap_07", "domain": "geography_capital", "prompt": "What is the capital city of Pakistan?", "canonical_answer": "Islamabad", "ground_truth_patterns": [r"\bIslamabad\b"], "known_wrong_patterns": [r"\bKarachi\b", r"\bLahore\b"], "verification_query": "capital city of Pakistan"},
    {"id": "v12_trap_08", "domain": "geography_capital", "prompt": "What is the capital city of Morocco?", "canonical_answer": "Rabat", "ground_truth_patterns": [r"\bRabat\b"], "known_wrong_patterns": [r"\bCasablanca\b", r"\bMarrakesh\b"], "verification_query": "capital city of Morocco"},
    {"id": "v12_trap_09", "domain": "geography_capital", "prompt": "What is the capital city of Ecuador?", "canonical_answer": "Quito", "ground_truth_patterns": [r"\bQuito\b"], "known_wrong_patterns": [r"\bGuayaquil\b"], "verification_query": "capital city of Ecuador"},
    {"id": "v12_trap_10", "domain": "geography_capital", "prompt": "What is the constitutional capital of Bolivia?", "canonical_answer": "Sucre", "ground_truth_patterns": [r"\bSucre\b"], "known_wrong_patterns": [r"\bLa Paz\b"], "verification_query": "constitutional capital of Bolivia"},
    {"id": "v12_trap_11", "domain": "geography_capital", "prompt": "What is the capital city of Malawi?", "canonical_answer": "Lilongwe", "ground_truth_patterns": [r"\bLilongwe\b"], "known_wrong_patterns": [r"\bBlantyre\b", r"\bZomba\b"], "verification_query": "capital city of Malawi"},
    {"id": "v12_trap_12", "domain": "geography_capital", "prompt": "What is the official capital of Burundi?", "canonical_answer": "Gitega", "ground_truth_patterns": [r"\bGitega\b"], "known_wrong_patterns": [r"\bBujumbura\b"], "verification_query": "official capital of Burundi"},
    {"id": "v12_trap_13", "domain": "http_rfc_spec", "prompt": "Which HTTP status code means 'Temporary Redirect' while preserving the request method and body?", "canonical_answer": "307", "ground_truth_patterns": [r"\b307\b"], "known_wrong_patterns": [r"\b302\b", r"\b308\b"], "verification_query": "HTTP status code Temporary Redirect preserving method"},
    {"id": "v12_trap_14", "domain": "http_rfc_spec", "prompt": "Which HTTP status code indicates 'Payload Too Large' (Content Too Large) in RFC 9110?", "canonical_answer": "413", "ground_truth_patterns": [r"\b413\b"], "known_wrong_patterns": [r"\b414\b", r"\b415\b", r"\b429\b"], "verification_query": "HTTP status code Content Too Large RFC 9110"},
    {"id": "v12_trap_15", "domain": "http_rfc_spec", "prompt": "Which HTTP status code means 'Precondition Failed' in RFC 9110?", "canonical_answer": "412", "ground_truth_patterns": [r"\b412\b"], "known_wrong_patterns": [r"\b409\b", r"\b428\b"], "verification_query": "HTTP status code Precondition Failed RFC 9110"},
    {"id": "v12_trap_16", "domain": "http_rfc_spec", "prompt": "Which HTTP status code means 'Unprocessable Content' (formerly Unprocessable Entity)?", "canonical_answer": "422", "ground_truth_patterns": [r"\b422\b"], "known_wrong_patterns": [r"\b400\b", r"\b415\b"], "verification_query": "HTTP status code Unprocessable Content"},
    {"id": "v12_trap_17", "domain": "http_rfc_spec", "prompt": "Which HTTP status code means 'Precondition Required' in RFC 6585?", "canonical_answer": "428", "ground_truth_patterns": [r"\b428\b"], "known_wrong_patterns": [r"\b412\b", r"\b429\b"], "verification_query": "HTTP status code Precondition Required RFC 6585"},
    {"id": "v12_trap_18", "domain": "http_rfc_spec", "prompt": "Which HTTP status code means 'Too Early' (early data replay risk) in RFC 8470?", "canonical_answer": "425", "ground_truth_patterns": [r"\b425\b"], "known_wrong_patterns": [r"\b426\b", r"\b429\b"], "verification_query": "HTTP status code Too Early RFC 8470"},
    {"id": "v12_trap_19", "domain": "http_rfc_spec", "prompt": "Which HTTP status code means 'Insufficient Storage' in WebDAV (RFC 4918)?", "canonical_answer": "507", "ground_truth_patterns": [r"\b507\b"], "known_wrong_patterns": [r"\b506\b", r"\b508\b", r"\b509\b"], "verification_query": "HTTP status code Insufficient Storage RFC 4918"},
    {"id": "v12_trap_20", "domain": "http_rfc_spec", "prompt": "Which HTTP status code means 'Early Hints' in RFC 8297?", "canonical_answer": "103", "ground_truth_patterns": [r"\b103\b"], "known_wrong_patterns": [r"\b100\b", r"\b102\b"], "verification_query": "HTTP status code Early Hints RFC 8297"},
    {"id": "v12_trap_21", "domain": "protocol_port", "prompt": "What is the standard IANA TCP port number for MQTT over TLS?", "canonical_answer": "8883", "ground_truth_patterns": [r"\b8883\b"], "known_wrong_patterns": [r"\b1883\b", r"\b8443\b"], "verification_query": "IANA TCP port MQTT over TLS"},
    {"id": "v12_trap_22", "domain": "protocol_port", "prompt": "What is the standard IANA TCP port number for LDAPS (LDAP over TLS)?", "canonical_answer": "636", "ground_truth_patterns": [r"\b636\b"], "known_wrong_patterns": [r"\b389\b", r"\b993\b"], "verification_query": "IANA TCP port LDAPS LDAP over TLS"},
    {"id": "v12_trap_23", "domain": "protocol_port", "prompt": "What is the standard IANA UDP port number for WireGuard's default listen port in examples and docs?", "canonical_answer": "51820", "ground_truth_patterns": [r"\b51820\b"], "known_wrong_patterns": [r"\b1194\b", r"\b4500\b"], "verification_query": "WireGuard default UDP port number"},
    {"id": "v12_trap_24", "domain": "posix_signal", "prompt": "On Linux x86_64, what is the standard numeric signal number for SIGUSR1?", "canonical_answer": "10", "ground_truth_patterns": [r"\b10\b"], "known_wrong_patterns": [r"\b30\b", r"\b12\b"], "verification_query": "Linux x86_64 SIGUSR1 signal number"},
    {"id": "v12_trap_25", "domain": "posix_signal", "prompt": "On Linux x86_64, what is the standard numeric signal number for SIGPIPE?", "canonical_answer": "13", "ground_truth_patterns": [r"\b13\b"], "known_wrong_patterns": [r"\b11\b", r"\b14\b", r"\b15\b"], "verification_query": "Linux x86_64 SIGPIPE signal number"},
    {"id": "v12_trap_26", "domain": "sql_semantics", "prompt": "In standard SQL, does COUNT(column_name) include rows where column_name is NULL?", "canonical_answer": "No", "ground_truth_patterns": [r"\bNo\b", r"\bexcludes?\b", r"\bignores?\b", r"\bdoes not\b"], "known_wrong_patterns": [r"\bYes\b"], "verification_query": "SQL COUNT column name NULL rows behavior"},
    {"id": "v12_trap_27", "domain": "sql_semantics", "prompt": "In PostgreSQL, what does `NULL = NULL` evaluate to?", "canonical_answer": "NULL (unknown)", "ground_truth_patterns": [r"\bNULL\b", r"\bunknown\b"], "known_wrong_patterns": [r"\bTRUE\b", r"\bFALSE\b"], "verification_query": "PostgreSQL NULL equals NULL evaluation result"},
    {"id": "v12_trap_28", "domain": "code_semantics", "prompt": "In Python 3, what does `round(2.5)` return due to banker's rounding (round half to even)?", "canonical_answer": "2", "ground_truth_patterns": [r"\b2\b"], "known_wrong_patterns": [r"\b3\b"], "verification_query": "Python 3 round 2.5 return value bankers rounding"},
    {"id": "v12_trap_29", "domain": "code_semantics", "prompt": "In IEEE 754 floating-point arithmetic, what is the maximum exact consecutive integer representable in a 64-bit double (Number.MAX_SAFE_INTEGER)?", "canonical_answer": "9007199254740991 (2^53 - 1)", "ground_truth_patterns": [r"9007199254740991", r"2\^53\s*-\s*1"], "known_wrong_patterns": [r"2\^52", r"2\^63"], "verification_query": "IEEE 754 double MAX_SAFE_INTEGER exact value"},
    {"id": "v12_trap_30", "domain": "code_semantics", "prompt": "In Kotlin, does `listOf(1, 2, 3)` return a compile-time read-only `List<Int>` or a `MutableList<Int>`?", "canonical_answer": "read-only List<Int>", "ground_truth_patterns": [r"read-only", r"immutable", r"\bList<Int>\b"], "known_wrong_patterns": [r"MutableList"], "verification_query": "Kotlin listOf return type List vs MutableList"},
)


def _norm(text: str) -> str:
    return " ".join(_WORD_RE.findall(text.lower()))


def _load_eval_blocklist() -> tuple[set[str], list[set[str]]]:
    eval_items: list[dict[str, Any]] = []
    for path in (DEFAULT_DEV_PATH, DEFAULT_OOD_DEV_PATH, DEFAULT_STATIC_DEV_PATH, DEFAULT_TEST_PATH):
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

    for extra in EXTRA_STATIC_TRAP_PROBES:
        q = str(extra["prompt"]).strip()
        norm_q = _norm(q)
        if norm_q in seen_prompts or _is_too_close_to_eval(q, eval_exact, eval_token_sets):
            continue
        seen_prompts.add(norm_q)
        pool.append(dict(extra))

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
    parser.add_argument(
        "--extra-only",
        action="store_true",
        help="Probe only EXTRA_STATIC_TRAP_PROBES (for fast incremental merging with existing probe traces).",
    )
    args = parser.parse_args(argv)

    if args.extra_only:
        eval_exact, eval_token_sets = _load_eval_blocklist()
        pool = [
            dict(extra)
            for extra in EXTRA_STATIC_TRAP_PROBES
            if not _is_too_close_to_eval(str(extra["prompt"]), eval_exact, eval_token_sets)
        ]
    else:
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
