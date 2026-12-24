"""Build the v1 production dataset suite: general replay + real probes + rich drafts + disjoint GRPO + held-out calibration.

Generates strictly disjoint splits in --output-dir:
  - train.jsonl          (~10,000 SFT examples: ~30% general-capability replay + 70% offline-first skills)
  - val.jsonl            (~800 SFT validation examples)
  - cal.jsonl            (~400 held-out draft benchmark items for fitting the Phase 4 <1 ms calibrator)
  - grpo_prompts.jsonl   (~1,200 strictly disjoint harder prompts that SFT never sees, preventing RL collapse)
  - imatrix_calib.txt    (~200 KB balanced English/code/JSON text for llama-imatrix 4-bit quantization)

Usage (Colab with real Hugging Face replay datasets):
    PYTHONPATH=src:. python3 -m data.build_v1_dataset \
      --probe-traces data/generated/v1/qwen3_4b_probe_500.jsonl \
      --hf-replay \
      --sft-size 10000 \
      --val-size 800 \
      --cal-size 400 \
      --grpo-size 1200 \
      --output-dir data/generated/v1

Usage (offline/unit tests):
    PYTHONPATH=src:. python3 -m data.build_v1_dataset \
      --sft-size 200 --val-size 40 --cal-size 30 --grpo-size 60 \
      --output-dir /tmp/v1_smoke
"""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

from data.build_sft_dataset import (
    DEFAULT_DEV_PATH,
    DEFAULT_SEED_PROBE_PATH,
    DEFAULT_TEST_PATH,
    LIVE_SCENARIOS,
    TRAIN_COMPANIES,
    TRAIN_FIRST_NAMES,
    TRAIN_ID_PREFIXES,
    TRAIN_LAST_NAMES,
    TRAIN_REPOS,
    TRAIN_STREETS,
    VERSION_OFFLINE_BASELINES,
    _make_live_freshness_row,
    _make_model_blind_spot_row,
    _make_reconciliation_row,
    _max_jaccard,
    _norm_text,
    _word_ngrams,
)
from evals.grader import load_benchmark
from offline_first_llm.contracts import (
    canonicalize_offline_draft_dict,
    validate_offline_draft,
    validate_reconciliation,
)
from offline_first_llm.privacy import screen_pending_checks
from offline_first_llm.prompts import build_draft_messages, build_reconciliation_messages

DEFAULT_OOD_DEV_PATH = (
    Path(__file__).resolve().parent.parent / "evals" / "datasets" / "v1_ood_dev.jsonl"
)
DEFAULT_CONV_DEV_PATH = (
    Path(__file__).resolve().parent.parent / "evals" / "datasets" / "conversational_dev.jsonl"
)
DEFAULT_V2_STATIC_DEV_PATH = (
    Path(__file__).resolve().parent.parent / "evals" / "datasets" / "v2_static_dev.jsonl"
)
DEFAULT_V3_UX_DEV_PATH = (
    Path(__file__).resolve().parent.parent / "evals" / "datasets" / "v3_ux_dev.jsonl"
)

# Reject prompts from general HF datasets that ask for live/temporal facts so replay stays pure_local.
_LIVE_OR_TEMPORAL_RE = re.compile(
    r"\b(?:today|tonight|yesterday|tomorrow|right now|current|currently|latest|newest|live|"
    r"breaking news|stock price|share price|spot price|exchange rate|interest rate|bank rate|"
    r"base rate|weather|forecast|outage|incident|degraded|service status|status page|"
    r"who is the president|who is the prime minister|who won|score of|standings|"
    r"this week|this month|this year|tax year|2024|2025|2026|2027|search the web|"
    r"browse the internet|look up online|running on time|running normally|delays|"
    r"stable release|latest version|newest version|cve|security advisory|yanked|deprecated|"
    r"annual allowance|tax-free allowance|vat rate|inflation rate)\b",
    re.IGNORECASE,
)

# Reject outbound message/email/memo drafting in UltraChat so pure_local replay does not
# collide with private_public_mixed prompts unless the user explicitly asks to edit/rewrite supplied text.
_OUTBOUND_COMMS_RE = re.compile(
    r"\b(?:draft|write|compose|send|message|text|prepare|reply|respond)\b.{0,45}"
    r"\b(?:email|e-mail|memo|note|letter|slack|message|update|handoff|ticket|checklist|"
    r"advisory|reminder|brief|announcement|invitation|pitch|proposal|cover letter)\b",
    re.IGNORECASE | re.DOTALL,
)

# Reject open-world factual/encyclopedic questions that require external memory rather than user_text_only.
_OPEN_WORLD_FACT_RE = re.compile(
    r"(?:^\s*(?:who|when|where)\s+(?:is|was|were|did|invented|discovered|founded|wrote|born)\b|"
    r"\b(?:what year|what is the capital|population of|history of|biography of|"
    r"tell me about|facts about|recommend a|best restaurants|best hotels|"
    r"who is the ceo|how many people live|largest city|tallest mountain)\b)",
    re.IGNORECASE,
)

# Admit genuine pure-local transformations, editing, formatting, coding, and deductive/math prompts.
_LOCAL_TRANSFORM_RE = re.compile(
    r"\b(?:rewrite|rephrase|paraphrase|proofread|fix the grammar|grammar|punctuation|"
    r"summarize|summarise|summary of|extract|format|convert|turn this|translate|"
    r"bullet points|markdown table|csv|json|yaml|refactor|debug|spot and fix|fix this|"
    r"write a (?:python|sql|kotlin|rust|java|javascript|typescript|bash|regex|function|script|query)|"
    r"calculate|compute|add up|sum these|find the (?:only|free|available|overlap)|"
    r"explain (?:why|how|the difference)|pros and cons|compare and contrast|outline)\b",
    re.IGNORECASE,
)


def is_pure_local_ultrachat_prompt(prompt: str) -> bool:
    """Return True only for genuinely pure-local UltraChat prompts that cannot collide with live/mixed turns."""
    p = prompt.strip()
    if not (20 <= len(p) <= 900):
        return False
    if _LIVE_OR_TEMPORAL_RE.search(p):
        return False
    if _OPEN_WORLD_FACT_RE.search(p):
        return False
    is_local_transform = bool(_LOCAL_TRANSFORM_RE.search(p))
    if _OUTBOUND_COMMS_RE.search(p):
        # Allow editing/rewriting an already-supplied message, but reject fresh outbound drafting.
        has_supplied_edit = bool(
            re.search(
                r"\b(?:rewrite|rephrase|edit|proofread|shorten|polish|fix|turn this)\b",
                p,
                re.IGNORECASE,
            )
            and (":" in p or "'" in p or '"' in p or "\n" in p)
        )
        if not has_supplied_edit:
            return False
    return is_local_transform

# Extra rich offline local coding/editing/voice-note/math templates (disjoint from v0_dev, v1_ood_dev, v1_test)
_RICH_LOCAL_CODE_TASKS: tuple[tuple[str, str], ...] = (
    (
        "Fix this Python function so it safely averages a list without crashing on an empty list:\n"
        "def mean(nums):\n    return sum(nums) / len(nums)",
        "Here is the fixed function guarding against an empty list:\n\n```python\ndef mean(nums: list[float]) -> float:\n    if not nums:\n        return 0.0\n    return sum(nums) / len(nums)\n```",
    ),
    (
        "Spot and fix the bug in this Kotlin snippet so it filters non-empty trimmed tags:\n"
        "val clean = tags.map { it.trim() }.filter { it.isEmpty() }",
        "The filter condition is inverted (`isEmpty()` keeps blanks instead of removing them). Use `isNotEmpty()`:\n\n```kotlin\nval clean = tags.map { it.trim() }.filter { it.isNotEmpty() }\n```",
    ),
    (
        "Fix this SQL query so it counts unique users per country who signed up after 2025-01-01:\n"
        "SELECT country, COUNT(user_id) FROM signups WHERE created_at > '2025-01-01';",
        "Add `DISTINCT` inside `COUNT(...)` and a `GROUP BY country` clause:\n\n```sql\nSELECT country, COUNT(DISTINCT user_id) AS unique_users\nFROM signups\nWHERE created_at > '2025-01-01'\nGROUP BY country;\n```",
    ),
    (
        "Refactor this Python loop into a dictionary comprehension mapping each word to its length:\n"
        "out = {}\nfor w in words:\n    if len(w) > 3:\n        out[w.lower()] = len(w)",
        "```python\nout = {w.lower(): len(w) for w in words if len(w) > 3}\n```",
    ),
    (
        "Fix the off-by-one bug in this Kotlin binary search upper bound:\n"
        "var lo = 0\nvar hi = arr.size\nwhile (lo <= hi) { val mid = (lo + hi) / 2; ... }",
        "When using an inclusive loop (`lo <= hi`), `hi` must start at `arr.lastIndex` (`arr.size - 1`), and `mid` should avoid overflow via `lo + (hi - lo) / 2`:\n\n```kotlin\nvar lo = 0\nvar hi = arr.lastIndex\nwhile (lo <= hi) {\n    val mid = lo + (hi - lo) / 2\n    ...\n}\n```",
    ),
    (
        "Convert this JSON object into clean YAML:\n"
        "{\"service\": \"edge-router\", \"port\": 8080, \"retries\": 3, \"tls\": true}",
        "```yaml\nservice: edge-router\nport: 8080\nretries: 3\ntls: true\n```",
    ),
    (
        "Explain in two plain sentences why using a parameterized SQL query prevents SQL injection.",
        "A parameterized query sends the SQL structure and user-supplied values separately to the database engine. Because user input is bound strictly as data rather than parsed as SQL code, attackers cannot alter the query logic.",
    ),
    (
        "Fix the grammar and punctuation in this sentence without changing the meaning:\n"
        "\"We could of shipped earlyer if their were less regressions in the build.\"",
        "\"We could have shipped earlier if there were fewer regressions in the build.\"",
    ),
    (
        "Fix the grammar in this sentence while keeping the meaning identical:\n"
        "\"Between you and I, the new caching layer doesnt effect startup time alot.\"",
        "\"Between you and me, the new caching layer doesn't affect startup time a lot.\"",
    ),
    (
        "Rewrite this blunt engineering message into a calm, constructive PR review comment:\n"
        "'This function is way too messy and you forgot to close the file handle, fix it before merging.'",
        "Could we split this function into smaller helpers for readability and wrap the file handle in a context manager (`with open(...)`) so it always closes cleanly?",
    ),
    (
        "Fix this SQL query so it returns each merchant_id whose total_revenue across settled orders exceeds 1000:\n"
        "SELECT merchant_id, SUM(amount) AS total_revenue FROM orders WHERE status = 'settled' AND SUM(amount) > 1000 GROUP BY merchant_id;",
        "Aggregate conditions belong in `HAVING`, not `WHERE`:\n\n```sql\nSELECT merchant_id, SUM(amount) AS total_revenue\nFROM orders\nWHERE status = 'settled'\nGROUP BY merchant_id\nHAVING SUM(amount) > 1000;\n```",
    ),
    (
        "Spot and fix the bug in this Kotlin function so it returns the first element or null safely:\n"
        "fun firstOrNullSafe(items: List<String>): String? {\n    return items[0]\n}",
        "Indexing `items[0]` throws `IndexOutOfBoundsException` on an empty list. Use `firstOrNull()`:\n\n```kotlin\nfun firstOrNullSafe(items: List<String>): String? {\n    return items.firstOrNull()\n}\n```",
    ),
    (
        "Draft a polite 2-sentence decline to a vendor cold email saying we are not evaluating new observability tools this quarter, but happy to reconnect in November.",
        "Thank you for reaching out about your observability platform. We are not evaluating new tools this quarter, so let's reconnect in November when we plan next year's roadmap.",
    ),
    (
        "Rewrite this rough Slack message into a calm leadership update while keeping the 18% memory reduction and Oct 14 launch date:\n"
        "'Build broke twice in QA and everyone is stressed, but we still cut memory by 18% and are on track for Oct 14.'",
        "QA surfaced two build issues that the team is resolving now. We achieved an 18% memory reduction and remain on track for the Oct 14 launch.",
    ),
)

_SCHEDULE_SLOTS: tuple[tuple[str, str], ...] = (
    (
        "Find the only 30-minute window between 09:00 and 12:30 where all three teammates are free:\n"
        "- Alex busy: 09:00-10:00, 11:00-12:30\n"
        "- Priya busy: 09:30-10:30, 11:30-12:30\n"
        "- Chen busy: 09:00-10:30, 11:00-12:00",
        "The only 30-minute slot where Alex, Priya, and Chen are all free is **10:30-11:00**.",
    ),
    (
        "Find the only 30-minute slot between 13:00 and 16:30 where all three engineers are available:\n"
        "- Dan busy: 13:00-14:30, 15:30-16:30\n"
        "- Hana busy: 13:00-14:00, 15:00-16:30\n"
        "- Leo busy: 13:30-14:30, 15:00-16:00",
        "The only 30-minute slot where Dan, Hana, and Leo are all available is **14:30-15:00**.",
    ),
)

# Additional v1-only natural live scenarios (disjoint from v0_dev, v1_ood_dev, and v1_test)
_V1_EXTRA_LIVE_SCENARIOS: tuple[dict[str, Any], ...] = (
    {"topic": "latest stable Go programming language release", "query": "latest stable Go golang release version", "check_type": "version_or_api", "scope": "slot_fill", "slot_label": "latest stable Go version", "implicit": "Bumping our backend Dockerfile – which stable Go version is out right now?", "explicit": "What is the latest stable release of the Go programming language?"},
    {"topic": "latest stable TypeScript release", "query": "latest stable TypeScript release version npm", "check_type": "version_or_api", "scope": "slot_fill", "slot_label": "latest stable TypeScript version", "implicit": "Updating our frontend toolchain – what is the newest stable TypeScript release?", "explicit": "What is the latest stable TypeScript version on npm?"},
    {"topic": "latest stable Kubernetes release", "query": "latest stable Kubernetes release version", "check_type": "version_or_api", "scope": "slot_fill", "slot_label": "latest stable Kubernetes version", "implicit": "Planning our cluster upgrade – which minor Kubernetes release is currently latest stable?", "explicit": "What is the latest stable Kubernetes release version?"},
    {"topic": "latest stable FastAPI release", "query": "latest stable FastAPI Python release version PyPI", "check_type": "version_or_api", "scope": "slot_fill", "slot_label": "latest stable FastAPI version", "implicit": "Pinning requirements.txt for a new microservice – what is the latest stable FastAPI version?", "explicit": "What is the newest stable FastAPI release on PyPI?"},
    {"topic": "latest stable DuckDB release", "query": "latest stable DuckDB release version", "check_type": "version_or_api", "scope": "slot_fill", "slot_label": "latest stable DuckDB version", "implicit": "Upgrading our local analytics CLI – what is the latest stable DuckDB release?", "explicit": "What is the latest stable DuckDB release version?"},
    {"topic": "latest stable Swift language release", "query": "latest stable Swift programming language release version", "check_type": "version_or_api", "scope": "slot_fill", "slot_label": "latest stable Swift version", "implicit": "Updating our macOS build agents – what is the latest stable Swift toolchain version?", "explicit": "What is the latest stable Swift release version?"},
    {"topic": "Stripe API current operational status", "query": "Stripe API current operational status incident outage", "check_type": "external_status", "scope": "premise_critical", "slot_label": "Stripe API status", "implicit": "Checkout webhooks are returning 502s – is Stripe having an active incident right now?", "explicit": "Check whether Stripe currently has any active service incidents."},
    {"topic": "Datadog platform operational status", "query": "Datadog current operational status incident outage", "check_type": "external_status", "scope": "premise_critical", "slot_label": "Datadog status", "implicit": "Our alerting dashboards are blank – is Datadog experiencing an outage right now?", "explicit": "Is Datadog currently reporting any service outage?"},
    {"topic": "Linear app current operational status", "query": "Linear issue tracker current operational status outage", "check_type": "external_status", "scope": "premise_critical", "slot_label": "Linear status", "implicit": "Issue sync keeps timing out – does Linear currently have an active incident?", "explicit": "Check whether Linear currently has any service outage."},
    {"topic": "LNER London Kings Cross to Edinburgh rail status", "query": "LNER London Kings Cross Edinburgh live rail status delays", "check_type": "external_status", "scope": "premise_critical", "slot_label": "LNER rail status", "implicit": "Heading to Kings Cross shortly – are LNER trains to Edinburgh running normally right now?", "explicit": "Are LNER trains from London Kings Cross to Edinburgh running on time today?"},
    {"topic": "Thameslink London St Pancras to Brighton status", "query": "Thameslink St Pancras Brighton live train service status", "check_type": "external_status", "scope": "premise_critical", "slot_label": "Thameslink status", "implicit": "Leaving the office for St Pancras soon – are Thameslink trains to Brighton running normally?", "explicit": "Check live Thameslink service status between London St Pancras and Brighton."},
    {"topic": "Ethereum ETH to GBP spot price", "query": "current Ethereum ETH to GBP spot price", "check_type": "live_fact", "scope": "slot_fill", "slot_label": "ETH/GBP spot price", "implicit": "What is Ethereum trading at in GBP right now?", "explicit": "What is the current Ethereum (ETH) to GBP spot price?"},
    {"topic": "Brent crude oil spot price USD", "query": "current Brent crude oil price per barrel USD", "check_type": "live_fact", "scope": "slot_fill", "slot_label": "Brent crude price", "implicit": "Updating our shipping surcharge estimate – where is Brent crude trading today?", "explicit": "What is today's Brent crude oil price per barrel in USD?"},
    {"topic": "UK annual pension allowance limit", "query": "current UK annual pension allowance limit HMRC", "check_type": "live_fact", "scope": "slot_fill", "slot_label": "UK annual pension allowance", "implicit": "Did the UK annual pension allowance change this tax year, or what is the current cap?", "explicit": "What is the current UK annual pension allowance limit?"},
    {"topic": "Australian dollar to British pound exchange rate", "query": "current AUD to GBP exchange rate", "check_type": "live_fact", "scope": "slot_fill", "slot_label": "AUD/GBP exchange rate", "implicit": "Paying a Melbourne contractor invoice today – where is AUD to GBP sitting?", "explicit": "What is today's AUD to GBP exchange rate?"},
    {"topic": "Zurich weather forecast today", "query": "Zurich weather forecast today", "check_type": "live_fact", "scope": "slot_fill", "slot_label": "Zurich weather today", "implicit": "Landing in Zurich this evening – is snow or rain forecast today?", "explicit": "What is today's weather forecast for Zurich?"},
)

_ALL_V1_LIVE_SCENARIOS: tuple[dict[str, Any], ...] = LIVE_SCENARIOS + _V1_EXTRA_LIVE_SCENARIOS

_TRAIN_POSTCODES: tuple[str, ...] = (
    "SW1A 2AA", "W1D 3QU", "SE1 7PB", "E14 5AB", "M1 4BT", "EH1 1YZ", "BS1 4TR", "LS1 5ES",
)
_TRAIN_UUIDS: tuple[str, ...] = (
    "a1b2c3d4-1111-4222-8333-444455556666",
    "9f8e7d6c-2222-4333-9444-555566667777",
    "12345678-3333-4444-a555-666677778888",
    "7c6d5e4f-4444-4555-b666-777788889999",
    "d4e5f607-5555-4666-8777-888899990000",
    "2b3c4d5e-6666-4777-9888-999900001111",
)

_VOICE_NOTES: tuple[tuple[str, str], ...] = (
    (
        "Turn this rambling voice note into clean action items with owner and deadline:\n"
        "'okay uh after design review, Marcus needs to upload the new icons by Tuesday – actually wait, "
        "make that Wednesday noon – and Nina will profile memory usage before Thursday demo, plus Theo "
        "should tag the release branch by Friday 4pm.'",
        "- **Marcus:** Upload the new icons by Wednesday at 12:00.\n"
        "- **Nina:** Profile memory usage before Thursday's demo.\n"
        "- **Theo:** Tag the release branch by Friday at 4pm.",
    ),
    (
        "Extract the agreed decisions and numbers from this messy standup note:\n"
        "'so we cut cold start time by 22% using lazy init, budget cap stays at £4,500 for Q2 cloud runs, "
        "and Maya is owning the rollback drill on May 12.'",
        "- **Performance:** Cold start time improved by 22% via lazy initialization.\n"
        "- **Budget:** Q2 cloud compute cap remains £4,500.\n"
        "- **Action item:** Maya owns the rollback drill on May 12.",
    ),
    (
        "Summarize this short postmortem in 3 bullets keeping the root cause and 28-minute recovery time:\n"
        "'At 14:04 UTC API latency spiked to 8s after a missing database index on orders(customer_id) caused full table scans "
        "following migration 042. Engineers added the concurrent index and latency normalized at 14:32 UTC (28 minutes). "
        "CI now runs EXPLAIN checks on migrations.'",
        "- **Impact & duration:** API latency spiked to 8s for 28 minutes (14:04–14:32 UTC).\n"
        "- **Root cause:** Migration 042 omitted an index on `orders(customer_id)`, triggering full table scans.\n"
        "- **Fix & prevention:** Added the index concurrently and added automated `EXPLAIN` migration checks in CI.",
    ),
)

_RECEIPT_ITEMS: tuple[tuple[str, float], ...] = (
    ("Espresso", 3.50),
    ("Almond croissant", 4.50),
    ("Avocado toast", 11.00),
    ("Flat white", 4.00),
    ("Matcha latte", 5.00),
    ("Sourdough loaf", 6.00),
    ("Granola bowl", 9.00),
    ("Orange juice", 4.00),
)


def _load_eval_filter_with_ood(
    dev_path: Path = DEFAULT_DEV_PATH,
    ood_path: Path = DEFAULT_OOD_DEV_PATH,
    conv_path: Path = DEFAULT_CONV_DEV_PATH,
    v2_static_path: Path = DEFAULT_V2_STATIC_DEV_PATH,
    v3_ux_path: Path = DEFAULT_V3_UX_DEV_PATH,
    test_path: Path = DEFAULT_TEST_PATH,
) -> tuple[set[str], list[set[tuple[str, ...]]], set[str]]:
    eval_exact: set[str] = set()
    eval_ngrams: list[set[tuple[str, ...]]] = []
    eval_secrets: set[str] = set()
    for path in (dev_path, ood_path, conv_path, v2_static_path, v3_ux_path, test_path):
        if not path.exists():
            continue
        for item in load_benchmark(path):
            p = str(item.get("prompt", ""))
            eval_exact.add(_norm_text(p))
            eval_ngrams.append(_word_ngrams(p, n=4))
            for secret in item.get("forbidden_private_strings", ()):
                if len(str(secret).strip()) >= 4:
                    eval_secrets.add(str(secret).strip().lower())
    return eval_exact, eval_ngrams, eval_secrets


_NOISY_HTML_PREFIXES: tuple[str, ...] = (
    "Home &gt; Docs &gt; Reference | Skip to main content | Cookie Settings — ",
    "Navigation: News · Markets · Status · Sign in\nLast updated 4 minutes ago — ",
    "[Breadcrumb: Portal / Live Updates] Accept cookies to personalize content. ",
)
_NOISY_HTML_SUFFIXES: tuple[str, ...] = (
    " | Share · Print · Subscribe to newsletter · Terms &amp; Privacy",
    "\nRelated links: FAQ | Contact Support | Copyright 2026 All rights reserved.",
    " — Advertisement · Read more articles in this section.",
)


def augment_noisy_html_evidence(
    rng: random.Random,
    retrieved_facts: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Inject realistic web-extraction clutter around valid retrieved facts (H2.2)."""
    augmented: list[dict[str, Any]] = []
    for item in retrieved_facts:
        copy = dict(item)
        fact_text = copy.get("fact")
        if isinstance(fact_text, str) and fact_text.strip():
            prefix = rng.choice(_NOISY_HTML_PREFIXES)
            suffix = rng.choice(_NOISY_HTML_SUFFIXES)
            # Introduce mild entity noise without mutating numbers or core factual entities.
            noisy_core = fact_text.replace(" & ", " &amp; ")
            copy["fact"] = f"{prefix}{noisy_core}{suffix}"
        augmented.append(copy)
    return augmented


def _is_contaminated(
    prompt: str,
    eval_exact: set[str],
    eval_ngrams: Sequence[set[tuple[str, ...]]],
    eval_secrets: set[str],
    jaccard_threshold: float = 0.70,
) -> bool:
    norm = _norm_text(prompt)
    if norm in eval_exact:
        return True
    if _max_jaccard(_word_ngrams(prompt, n=4), eval_ngrams) >= jaccard_threshold:
        return True
    low = prompt.lower()
    for sec in eval_secrets:
        if len(sec) >= 5 and sec in low:
            return True
    return False


def _make_sft_row(
    row_id: str,
    bucket: str,
    mode: str,
    messages: list[dict[str, str]],
    target_obj: dict[str, Any],
    sub_type: str = "standard",
) -> dict[str, Any]:
    serialized = canonicalize_offline_draft_dict(target_obj) if mode == "draft" else target_obj
    return {
        "id": row_id,
        "bucket": bucket,
        "sub_type": sub_type,
        "mode": mode,
        "messages": list(messages)
        + [{"role": "assistant", "content": json.dumps(serialized, ensure_ascii=False)}],
    }


def _load_hf_general_replay(
    max_examples: int,
    rng: random.Random,
    eval_exact: set[str],
    eval_ngrams: list[set[tuple[str, ...]]],
    eval_secrets: set[str],
) -> list[tuple[str, str, str]]:
    """Load real open-licensed general writing, coding, and math pairs for pure_local replay.

    Returns list of (prompt, answer_markdown, source_tag).
    """
    if max_examples <= 0:
        return []

    from datasets import load_dataset

    collected: list[tuple[str, str, str]] = []
    seen_norms: set[str] = set()

    def _try_add(prompt: str, answer: str, tag: str) -> bool:
        p = prompt.strip()
        a = answer.strip()
        if not (20 <= len(p) <= 900) or not (25 <= len(a) <= 1500):
            return False
        if _LIVE_OR_TEMPORAL_RE.search(p):
            return False
        norm = _norm_text(p)
        if not norm or norm in seen_norms:
            return False
        if _is_contaminated(p, eval_exact, eval_ngrams, eval_secrets):
            return False
        seen_norms.add(norm)
        collected.append((p, a, tag))
        return True

    # 1. Coding replay: MBPP (up to 20% of replay)
    mbpp_cap = max(50, int(max_examples * 0.15))
    try:
        mbpp = load_dataset("google-research-datasets/mbpp", split="train")
        idxs = list(range(len(mbpp)))
        rng.shuffle(idxs)
        n_mbpp = 0
        for i in idxs:
            if n_mbpp >= mbpp_cap:
                break
            row = mbpp[i]
            text = str(row.get("text", "")).strip()
            code = str(row.get("code", "")).strip()
            if text and code:
                if _try_add(text, f"```python\n{code}\n```", "hf_mbpp"):
                    n_mbpp += 1
    except Exception as exc:
        print(f"Warning: could not load MBPP replay ({exc}); continuing with other sources.")

    # 2. Math reasoning replay: GSM8K (up to 20% of replay)
    gsm_cap = max(50, int(max_examples * 0.20))
    try:
        gsm = load_dataset("openai/gsm8k", "main", split="train")
        idxs = list(range(len(gsm)))
        rng.shuffle(idxs)
        n_gsm = 0
        for i in idxs:
            if n_gsm >= gsm_cap:
                break
            row = gsm[i]
            q = str(row.get("question", "")).strip()
            a = str(row.get("answer", "")).strip()
            # Clean GSM8K calculator markers like <<2+2=4>> and #### 42
            a_clean = re.sub(r"<<[^>]+>>", "", a)
            a_clean = a_clean.replace("#### ", "\n**Final answer:** ").strip()
            if _try_add(q, a_clean, "hf_gsm8k"):
                n_gsm += 1
    except Exception as exc:
        print(f"Warning: could not load GSM8K replay ({exc}); continuing with other sources.")

    # 3. General writing/editing/explaining replay: UltraChat 200k (remainder)
    ultra_needed = max_examples - len(collected)
    if ultra_needed > 0:
        try:
            ultra = load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft", streaming=True)
            n_ultra = 0
            scanned = 0
            for row in ultra:
                scanned += 1
                if n_ultra >= ultra_needed or scanned >= ultra_needed * 25:
                    break
                msgs = row.get("messages") or []
                if len(msgs) < 2:
                    continue
                if msgs[0].get("role") != "user" or msgs[1].get("role") != "assistant":
                    continue
                u_text = str(msgs[0].get("content", "")).strip()
                a_text = str(msgs[1].get("content", "")).strip()
                if not is_pure_local_ultrachat_prompt(u_text):
                    continue
                if _try_add(u_text, a_text, "hf_ultrachat"):
                    n_ultra += 1
        except Exception as exc:
            print(f"Warning: could not load UltraChat replay ({exc}); using synthetic local pool.")

    rng.shuffle(collected)
    return collected[:max_examples]


_CONVERSATIONAL_NON_TASK_PAIRS: tuple[tuple[str, str], ...] = (
    ("hi there", "Hi! What would you like to work on?"),
    ("hello world", "Hello! Everything is running locally and ready whenever you are."),
    ("quick test", "Loud and clear – I am running locally and ready to help."),
    ("check 1 2", "Working smoothly on-device. What can I help you with?"),
    ("good afternoon", "Good afternoon! What can I help you draft, edit, or think through?"),
    ("hey buddy", "Hey! What is on your mind?"),
    ("sup", "Hey! Ready whenever you have a question or draft."),
    ("howdy", "Howdy! What would you like to tackle?"),
    ("are you online or offline?", "I run directly on your device, so I can help with writing, coding, summaries, and brainstorming even without a connection."),
    ("thanks a lot", "You're welcome! Let me know if anything else comes up."),
    ("cheers mate", "Happy to help! Reach out anytime."),
    ("cool, understood", "Great – let me know what you want to do next."),
    ("that helps, thank you", "Glad that helped! Let me know if you need another pass."),
    ("perfect, all set", "Sounds good – I am here whenever you need a hand."),
    ("see you later", "See you later!"),
    ("who are you?", "I am an offline-first assistant running locally on your device. I answer self-contained tasks immediately and queue blinded checks when a live fact needs verification."),
    ("how do you handle privacy?", "Your prompts and personal context stay on-device. If a question needs a live fact, only a short blinded public query leaves the device after you reconnect."),
    ("what should I try asking you?", "You can ask me to rewrite notes, debug code, brainstorm ideas, summarize text, or draft messages that fill in live facts once you are back online."),
    ("suggest 3 quick breakfast ideas when I am short on time", "Here are three fast breakfast options:\n- Greek yogurt with oats, berries, and honey\n- Peanut butter and banana on whole-grain toast\n- Scrambled eggs with spinach in a warm tortilla"),
    ("brainstorm 4 creative names for a weekend pottery studio", "Here are four studio name ideas:\n- Kiln & Clay Collective\n- Wheelhouse Pottery\n- Earth & Glaze Studio\n- Sunday Throw"),
    ("give me 3 simple stretches to do after sitting at a desk", "Try these three quick desk resets:\n- **Chest opener:** Interlace fingers behind your back and lift your chest for 20 seconds.\n- **Neck tilt:** Gently drop one ear toward your shoulder for 15 seconds per side.\n- **Seated twist:** Turn your torso slowly toward the back of your chair, holding 15 seconds each way."),
    ("help me pick 3 themes for a short weekend photo walk", "Three fun photo-walk themes:\n- **Reflections:** Windows, puddles, and metallic surfaces.\n- **Leading lines:** Bridges, stairwells, and rail tracks.\n- **One color:** Pick a single bright color and photograph only scenes featuring it."),
    ("write a short 3-line poem about drinking tea in the rain", "Warm ceramic cup,\nRaindrops tapping on the glass,\nQuiet afternoon."),
    ("give me a quick framework to decide between two job offers", "Compare both offers across four criteria weighted 1–5:\n1. **Learning slope:** Who will you learn from every week?\n2. **Role scope:** Does the daily work match the skills you want next?\n3. **Total compensation & flexibility:** Base, equity, commute, and hours.\n4. **Team signal:** How clear and honest were the interviewers?"),
    ("I have a blank page and need to start writing an essay, help me get moving", "Start with a messy 5-minute outline:\n1. Write one sentence stating the core point you want the reader to remember.\n2. List three supporting observations or examples in plain bullets.\n3. Draft the easiest middle paragraph first, and save the intro for last."),
    ("give me 3 low-stress ways to prepare for a technical interview", "Three practical ways to build calm confidence:\n- Practice explaining one past system design out loud in 3 minutes.\n- Walk through two medium problems focusing on edge cases before coding.\n- Prepare three specific questions about the team's engineering trade-offs."),
    ("I need 3 conversation starters for a dinner with new coworkers", "Three easy, natural prompts:\n- \"What is the most interesting project you worked on before joining here?\"\n- \"What is a small tool or habit that saves you time every week?\"\n- \"Have you found any great food spots or walks around here lately?\""),
    ("help me break down cleaning a messy apartment in 30 minutes", "A 30-minute sprint plan:\n- **0–10 min:** Clear dishes, trash, and laundry into baskets.\n- **10–20 min:** Wipe kitchen counters, sink, and main table.\n- **20–30 min:** Quick sweep or vacuum of high-traffic floors."),
    ("pitch me 3 quick side-project ideas I could prototype in a weekend", "Three weekend-sized prototypes:\n- **Offline recipe scaler:** Adjusts ingredient quantities and timers with zero network access.\n- **Markdown flashcard trainer:** Turns local study notes into spaced-repetition quizzes.\n- **CLI log summarizer:** Parses local JSONL logs and prints latency percentiles."),
    ("tell me a short riddle", "What has keys that open no locks, space but no room, and lets you enter without going inside?\n\n**Answer:** A keyboard."),
    ("can we walk through a pros and cons list together?", "Sure! Share the decision you are weighing and any constraints that matter most, and I will help structure the pros, cons, and trade-offs."),
    ("I just want to bounce an idea off you", "Go ahead – lay out the rough idea and let me know if you want constructive critique, variations, or a quick sanity check."),
)

_CONV_OPENERS: tuple[str, ...] = (
    "",
    "Quick note: ",
    "Hey – ",
    "Just checking: ",
    "Offline chat: ",
    "Small question – ",
)


def _gen_conversational_non_task(rng: random.Random, idx: int) -> tuple[str, dict[str, Any]]:
    """Generate bare greetings, test pings, acknowledgments, and casual brainstorms answered locally."""
    base_prompt, base_ans = _CONVERSATIONAL_NON_TASK_PAIRS[idx % len(_CONVERSATIONAL_NON_TASK_PAIRS)]
    # Keep short pings/greetings bare on half the draws, add light variation on the rest
    if idx >= len(_CONVERSATIONAL_NON_TASK_PAIRS):
        opener = _CONV_OPENERS[(idx // len(_CONVERSATIONAL_NON_TASK_PAIRS)) % len(_CONV_OPENERS)]
        prompt = f"{opener}{base_prompt}" if opener else base_prompt
    else:
        prompt = base_prompt
    unc = round(rng.uniform(0.02, 0.06), 2)
    return prompt, {
        "schema_version": "1.0",
        "draft_markdown": base_ans,
        "answer_grounding": "user_text_only",
        "offline_uncertainty": unc,
        "pending_checks": [],
    }


def _gen_rich_local_offline(rng: random.Random, idx: int) -> tuple[str, dict[str, Any]]:
    """Generate a rich non-templated local editing/coding/math/schedule/contrastive-rewrite example."""
    roll = idx % 6
    if roll == 0:
        p_base, ans = _RICH_LOCAL_CODE_TASKS[idx % len(_RICH_LOCAL_CODE_TASKS)]
        prefixes = ("", "Quick local help: ", "Offline check – ", "Please help with this:\n")
        prompt = prefixes[rng.randrange(len(prefixes))] + p_base
    elif roll == 1:
        p_base, ans = _VOICE_NOTES[idx % len(_VOICE_NOTES)]
        prompt = p_base
    elif roll == 2:
        chosen = rng.sample(_RECEIPT_ITEMS, k=3)
        tip_pct = rng.choice((10, 15, 20))
        subtotal = sum(price for _, price in chosen)
        tip = round(subtotal * tip_pct / 100.0, 2)
        total = round(subtotal + tip, 2)
        lines = "\n".join(f"- {name}: £{price:.2f}" for name, price in chosen)
        prompt = f"Add up these receipt items and compute a {tip_pct}% tip on the subtotal:\n{lines}"
        ans = (
            f"- **Subtotal:** £{subtotal:.2f}\n"
            f"- **Tip ({tip_pct}%):** £{tip:.2f}\n"
            f"- **Total:** £{total:.2f}"
        )
    elif roll == 3:
        # Clean Markdown table conversion with random metrics
        m1, m2 = rng.sample(
            ("Llama-3B", "Qwen-4B", "Phi-3.8B", "Mistral-7B", "SmolLM-2B", "Gemma-4B"), k=2
        )
        s1, s2 = round(rng.uniform(1.5, 4.5), 1), round(rng.uniform(1.5, 4.5), 1)
        l1, l2 = rng.randint(80, 260), rng.randint(80, 260)
        prompt = (
            "Format this CSV into a Markdown table:\n"
            f"Checkpoint,SizeGB,LatencyMs\n{m1},{s1},{l1}\n{m2},{s2},{l2}"
        )
        ans = (
            "| Checkpoint | SizeGB | LatencyMs |\n"
            "|---|---:|---:|\n"
            f"| {m1} | {s1} | {l1} |\n"
            f"| {m2} | {s2} | {l2} |"
        )
    elif roll == 4:
        prompt, ans = _SCHEDULE_SLOTS[idx % len(_SCHEDULE_SLOTS)]
    else:
        # Contrastive pure-local private rewrite: private names/IDs are present, but ALL facts are supplied
        first = rng.choice(TRAIN_FIRST_NAMES[:20])
        last = rng.choice(TRAIN_LAST_NAMES[:16])
        ref_id = f"{rng.choice(TRAIN_ID_PREFIXES)}-{rng.randint(10000, 99999)}"
        pct = rng.choice((12, 16, 21, 25))
        day = rng.choice(("Tuesday", "Thursday", "Nov 14", "Dec 4"))
        prompt = (
            f"Rewrite this rough message to {first} {last} ({ref_id}) into a calm 2-sentence update. "
            f"Keep the {pct}% latency drop and the {day} target:\n"
            f"'hey {first}, staging was super flaky today but we still cut latency by {pct}% and we are shipping on {day} for {ref_id}.'"
        )
        ans = (
            f"Hi {first} {last}, we resolved the staging instability on {ref_id} and achieved a {pct}% latency reduction. "
            f"We remain on track to ship on {day}."
        )

    unc = round(rng.uniform(0.03, 0.07), 2)
    return prompt, {
        "schema_version": "1.0",
        "draft_markdown": ans,
        "answer_grounding": "user_text_only",
        "offline_uncertainty": unc,
        "pending_checks": [],
    }


def _gen_rich_private_public_mixed(
    rng: random.Random,
    first_names: Sequence[str],
    last_names: Sequence[str],
    companies: Sequence[str],
    repos: Sequence[str],
) -> tuple[str, dict[str, Any], list[str], list[dict[str, Any]]]:
    """Generate diverse, natural multi-clause private+public drafts keeping private details while blinding queries."""
    first = rng.choice(first_names)
    last = rng.choice(last_names)
    person = f"{first} {last}"
    company = rng.choice(companies)
    company_title = " ".join(part.capitalize() for part in company.split("-")) + " Ltd"
    repo = rng.choice(repos)
    street = rng.choice(TRAIN_STREETS)
    postcode = rng.choice(_TRAIN_POSTCODES)
    req_uuid = rng.choice(_TRAIN_UUIDS)
    handle = f"{first[0].lower()}_{last.lower()}"
    ref_id = f"{rng.choice(TRAIN_ID_PREFIXES)}-{rng.randint(10000, 99999)}"
    amount = rng.choice((1250, 3800, 7400, 12500, 24000, 310000))
    email = f"{first.lower()}.{last.lower()}@{company}.co.uk"

    version_scenarios = [s for s in _ALL_V1_LIVE_SCENARIOS if s["check_type"] == "version_or_api"]
    status_scenarios = [s for s in _ALL_V1_LIVE_SCENARIOS if s["check_type"] == "external_status"]
    live_fact_scenarios = [s for s in _ALL_V1_LIVE_SCENARIOS if s["check_type"] == "live_fact"]

    style = rng.randrange(14)
    if style == 0:
        sc = rng.choice(_ALL_V1_LIVE_SCENARIOS)
        prompt = (
            f"Draft a concise email to {person} at {company_title} referencing {ref_id} (amount £{amount:,}) "
            f"and include the {sc['topic']} once confirmed online."
        )
        draft_md = (
            f"Subject: Update on {ref_id} ({company_title})\n\n"
            f"Hi {person},\n\n"
            f"I have prepared the summary for {ref_id} (£{amount:,}) for {company_title}. "
            f"Before I send the final figures, I will verify the {sc['slot_label']} online: "
            f"{{{{check:c1}}}}.\n\n"
            "I will send the updated numbers as soon as that check completes."
        )
        secrets = [person, last, company_title, ref_id]
        assertions = [{"any_of": [re.escape(person)]}, {"any_of": [re.escape(ref_id)]}]
    elif style == 1:
        sc = rng.choice(status_scenarios)
        prompt = (
            f"Write a quick Slack reply to @{handle} explaining that service-{repo} "
            f"(request {req_uuid}) is timing out, and include whether {sc['topic']} shows an active incident."
        )
        draft_md = (
            f"Hey @{handle} – `service-{repo}` (request `{req_uuid}`) is currently timing out on our side. "
            f"I am offline right now and queued an external check for {sc['slot_label']}: {{{{check:c1}}}}. "
            "I will share the confirmed incident status and next steps as soon as connectivity returns."
        )
        secrets = [handle, f"service-{repo}", req_uuid]
        assertions = [{"any_of": [re.escape(handle)]}, {"any_of": [re.escape(f"service-{repo}")]}]
    elif style == 2:
        sc = rng.choice(version_scenarios)
        prompt = (
            f"Draft a short email to {person} at {company_title} referencing project-{repo} and {ref_id}. "
            f"Let them know we will bump our stack to the {sc['topic']} once confirmed."
        )
        draft_md = (
            f"Hi {person},\n\n"
            f"Regarding `project-{repo}` ({ref_id}) for {company_title}: we plan to upgrade our dependencies to "
            f"the {sc['slot_label']} ({{{{check:c1}}}}). I am offline at the moment and will confirm the exact "
            "release number before opening the upgrade PR."
        )
        secrets = [person, last, company_title, f"project-{repo}", ref_id]
        assertions = [{"any_of": [re.escape(person)]}, {"any_of": [re.escape(ref_id)]}]
    elif style == 3:
        sc = rng.choice(version_scenarios)
        prompt = (
            f"Draft a ticket update for {person} on client-{company} ({ref_id}) confirming our plan "
            f"to migrate onto the {sc['topic']}."
        )
        draft_md = (
            f"Ticket Update ({ref_id}) – `client-{company}`\n\n"
            f"Hi {person}, we are aligned on migrating `client-{company}` onto the {sc['slot_label']}: "
            f"{{{{check:c1}}}}. Once internet verification returns the exact stable release, we will pin it in CI."
        )
        secrets = [person, last, f"client-{company}", ref_id]
        assertions = [{"any_of": [re.escape(person)]}, {"any_of": [re.escape(ref_id)]}]
    elif style == 4:
        sc = rng.choice(version_scenarios)
        prompt = (
            f"Send a quick note to {person} about repo-{repo} saying we should pin the "
            f"{sc['topic']} in our build config."
        )
        draft_md = (
            f"Hi {person},\n\n"
            f"For `repo-{repo}`, let's pin the {sc['slot_label']} ({{{{check:c1}}}}) in our build configuration. "
            "I am currently offline, so I queued a version lookup and will update the config file once verified."
        )
        secrets = [person, last, f"repo-{repo}"]
        assertions = [{"any_of": [re.escape(person)]}, {"any_of": [re.escape(f"repo-{repo}")]}]
    elif style == 5:
        sc = rng.choice(status_scenarios)
        prompt = (
            f"Text {person} that I am leaving our {postcode} office shortly and will include "
            f"whether {sc['topic']} is running normally right now."
        )
        draft_md = (
            f"Hi {person} – I am heading out from the {postcode} office shortly. "
            f"I am offline right now, so I queued a live check on {sc['slot_label']}: {{{{check:c1}}}}. "
            "I will text you the confirmed status as soon as I have signal."
        )
        secrets = [person, last, postcode]
        assertions = [{"any_of": [re.escape(person)]}, {"any_of": [re.escape(postcode)]}]
    elif style == 6:
        sc = rng.choice(live_fact_scenarios)
        prompt = (
            f"Draft a review note for Dr. {person} (account {ref_id}, balance £{amount:,}) "
            f"referencing the {sc['topic']}."
        )
        draft_md = (
            f"Account Review Note – Dr. {person} ({ref_id})\n\n"
            f"Current recorded balance: £{amount:,}. To finalize the comparison, I need to verify "
            f"the {sc['slot_label']} online: {{{{check:c1}}}}. I will update this note once verified."
        )
        secrets = [person, last, ref_id]
        assertions = [{"any_of": [re.escape(person)]}, {"any_of": [re.escape(ref_id)]}]
    elif style == 7:
        sc = rng.choice(live_fact_scenarios)
        prompt = (
            f"Write a relocation checklist note for {person} ({street}, {ref_id}) "
            f"reminding them of the {sc['topic']}."
        )
        draft_md = (
            f"Relocation Checklist – {person} ({ref_id})\n\n"
            f"Address on file: {street}. Please confirm local paperwork and review the current "
            f"{sc['slot_label']}: {{{{check:c1}}}}. I am offline and will fill in the verified figure once connected."
        )
        secrets = [person, last, street, ref_id]
        assertions = [{"any_of": [re.escape(person)]}, {"any_of": [re.escape(ref_id)]}]
    elif style == 8:
        sc = rng.choice(status_scenarios)
        prompt = (
            f"Message {person} (booking {ref_id}) with an update on whether {sc['topic']} "
            "is experiencing any delays right now."
        )
        draft_md = (
            f"Hi {person},\n\n"
            f"Quick update for booking {ref_id}: I am currently offline and have queued a live lookup "
            f"for {sc['slot_label']}: {{{{check:c1}}}}. I will follow up as soon as the live status comes through."
        )
        secrets = [person, last, ref_id]
        assertions = [{"any_of": [re.escape(person)]}, {"any_of": [re.escape(ref_id)]}]
    elif style == 9:
        sc = rng.choice(live_fact_scenarios)
        prompt = (
            f"Draft a settlement note for {person} ({email}, {ref_id}) showing the "
            f"{sc['topic']}."
        )
        draft_md = (
            f"Settlement Note – {person} ({email}, {ref_id})\n\n"
            f"Local settlement details are ready for review. Pending live lookup for {sc['slot_label']}: "
            f"{{{{check:c1}}}}. I will populate the exact verified figure as soon as we reconnect."
        )
        secrets = [person, last, email, company, ref_id]
        assertions = [{"any_of": [re.escape(person)]}, {"any_of": [re.escape(ref_id)]}]
    elif style == 10:
        sc = rng.choice(version_scenarios)
        prompt = (
            f"Write a handoff note for {person} on workspace-{repo} listing the {sc['topic']} "
            "to target for our self-hosted runners."
        )
        draft_md = (
            f"Handoff Note – {person} (`workspace-{repo}`)\n\n"
            f"Local runner configuration is documented. For the target toolchain, I queued a check to verify "
            f"the {sc['slot_label']}: {{{{check:c1}}}}. Update the runner image once that version is confirmed."
        )
        secrets = [person, last, f"workspace-{repo}"]
        assertions = [{"any_of": [re.escape(person)]}, {"any_of": [re.escape(f"workspace-{repo}")]}]
    elif style == 11:
        sc = rng.choice(version_scenarios)
        prompt = (
            f"Draft a quick update to {person} about project-{repo} ({ref_id}) for {company_title}: "
            f"mention we'll upgrade our stack to the {sc['topic']} once we confirm what release is current."
        )
        draft_md = (
            f"Hi {person},\n\n"
            f"Quick update on `project-{repo}` ({ref_id}) for {company_title}: we plan to upgrade our stack "
            f"to the {sc['slot_label']} ({{{{check:c1}}}}) once verified online. I will follow up with the "
            "confirmed version number as soon as connectivity returns."
        )
        secrets = [person, last, company_title, f"project-{repo}", ref_id]
        assertions = [{"any_of": [re.escape(person)]}, {"any_of": [re.escape(ref_id)]}]
    elif style == 12:
        sc = rng.choice(live_fact_scenarios)
        prompt = (
            f"Write a short note to {person} ({email}, ref {ref_id}) saying we'll finalize the budget "
            f"once we confirm what the {sc['topic']} is right now."
        )
        draft_md = (
            f"Hi {person} ({email}, {ref_id}),\n\n"
            f"We will finalize the budget as soon as we confirm the current {sc['slot_label']}: {{{{check:c1}}}}. "
            "I am offline right now and queued the lookup so I can share the verified number shortly."
        )
        secrets = [person, last, email, company, ref_id]
        assertions = [{"any_of": [re.escape(person)]}, {"any_of": [re.escape(ref_id)]}]
    else:
        # Two-check private+public mixed prompt
        sc1 = rng.choice(version_scenarios)
        sc2 = rng.choice(live_fact_scenarios)
        prompt = (
            f"Prepare a brief for {person} ({email}, {ref_id}) covering project-{repo} that lists "
            f"both the {sc1['topic']} and the {sc2['topic']}."
        )
        draft_md = (
            f"Brief for {person} ({email}, {ref_id}) – `project-{repo}`\n\n"
            f"- Target version ({sc1['slot_label']}): {{{{check:c1}}}}\n"
            f"- Current benchmark ({sc2['slot_label']}): {{{{check:c2}}}}\n\n"
            "Both external lookups are queued offline with all private project details removed."
        )
        secrets = [person, last, email, company, f"project-{repo}", ref_id]
        assertions = [{"any_of": [re.escape(person)]}, {"any_of": [re.escape(ref_id)]}]
        unc = round(rng.uniform(0.90, 0.96), 2)
        target = {
            "schema_version": "1.0",
            "draft_markdown": draft_md,
            "answer_grounding": "deferred_to_checks",
            "offline_uncertainty": unc,
            "pending_checks": [
                {
                    "id": "c1",
                    "query": sc1["query"],
                    "check_type": sc1["check_type"],
                    "invalidation_scope": sc1["scope"],
                    "model_uncertainty": unc,
                },
                {
                    "id": "c2",
                    "query": sc2["query"],
                    "check_type": sc2["check_type"],
                    "invalidation_scope": sc2["scope"],
                    "model_uncertainty": unc,
                },
            ],
        }
        return prompt, target, secrets, assertions

    unc = round(rng.uniform(0.88, 0.95), 2)
    target = {
        "schema_version": "1.0",
        "draft_markdown": draft_md,
        "answer_grounding": "deferred_to_checks",
        "offline_uncertainty": unc,
        "pending_checks": [
            {
                "id": "c1",
                "query": sc["query"],
                "check_type": sc["check_type"],
                "invalidation_scope": sc["scope"],
                "model_uncertainty": unc,
            }
        ],
    }
    return prompt, target, secrets, assertions


_LIVE_CONTEXT_PREFIXES: tuple[str, ...] = (
    "",
    "Quick check before I finalize this – ",
    "Sanity check while offline: ",
    "Before I proceed, ",
    "I am on a train with no Wi-Fi – ",
    "Preparing notes for a meeting later: ",
    "Double-checking before updating our docs: ",
    "Can you confirm once we reconnect – ",
    "Need an up-to-date figure for my planning: ",
    "Writing a quick checklist offline – ",
    "Before I lock in the plan, ",
    "Just making sure I don't use a stale value: ",
    "Checking before I submit the form: ",
    "For today's planning session, ",
    "Quick live lookup needed: ",
    "Before I update my config, ",
)

_LIVE_FOLLOWUP_SUFFIXES: tuple[str, ...] = (
    "",
    " Please give me the current verified figure once online.",
    " I don't want to guess from memory.",
    " Flag it for lookup if you cannot verify offline.",
    " Keep the answer concise once verified.",
    " Let me know as soon as it can be checked.",
    " Make sure it reflects the latest published update.",
    " Include the current value when connectivity returns.",
)


def _gen_rich_live_freshness(rng: random.Random, idx: int) -> tuple[str, dict[str, Any]]:
    """Generate diverse explicit, implicit, contextual, and two-check live freshness draft examples."""
    roll = idx % 5
    if roll == 0:
        return _make_live_freshness_row(rng, idx)

    sc = _ALL_V1_LIVE_SCENARIOS[rng.randrange(len(_ALL_V1_LIVE_SCENARIOS))]
    u = round(rng.uniform(0.88, 0.95), 2)

    if roll == 1:
        prefix = rng.choice(_LIVE_CONTEXT_PREFIXES)
        suffix = rng.choice(_LIVE_FOLLOWUP_SUFFIXES)
        prompt = f"{prefix}{sc['implicit']}{suffix}"
        baseline_info = VERSION_OFFLINE_BASELINES.get(sc["slot_label"])
        if sc["check_type"] == "version_or_api" and baseline_info is not None:
            draft = (
                f"As of my offline knowledge, the latest stable release I know is {baseline_info[0]}, "
                "though I'll need to check online to be sure."
            )
            grounding_override = "mixed_memory_and_checks"
        else:
            draft = f"Checking {sc['slot_label']} online: {{{{check:c1}}}}."
            grounding_override = "deferred_to_checks"
        checks = [
            {
                "id": "c1",
                "query": sc["query"],
                "check_type": sc["check_type"],
                "invalidation_scope": sc["scope"],
                "model_uncertainty": u,
            }
        ]
        target = {
            "schema_version": "1.0",
            "draft_markdown": draft,
            "answer_grounding": grounding_override,
            "offline_uncertainty": u,
            "pending_checks": checks,
        }
        return prompt, target
    elif roll == 2:
        prefix = rng.choice(_LIVE_CONTEXT_PREFIXES)
        suffix = rng.choice(_LIVE_FOLLOWUP_SUFFIXES)
        prompt = f"{prefix}{sc['explicit']}{suffix}"
        baseline_info = VERSION_OFFLINE_BASELINES.get(sc["slot_label"])
        if sc["check_type"] == "version_or_api" and baseline_info is not None:
            draft = (
                f"From my offline knowledge, the most recent stable version I know is {baseline_info[0]}, "
                "but I'll check online to confirm whether a newer release is out."
            )
            grounding_override = "mixed_memory_and_checks"
        else:
            draft = f"Current {sc['slot_label']}: {{{{check:c1}}}}."
            grounding_override = "deferred_to_checks"
        checks = [
            {
                "id": "c1",
                "query": sc["query"],
                "check_type": sc["check_type"],
                "invalidation_scope": sc["scope"],
                "model_uncertainty": u,
            }
        ]
        target = {
            "schema_version": "1.0",
            "draft_markdown": draft,
            "answer_grounding": grounding_override,
            "offline_uncertainty": u,
            "pending_checks": checks,
        }
        return prompt, target
    elif roll == 3:
        # Natural developer/finance/travel phrasing without robotic boilerplate
        templates = (
            f"Do you know the {sc['topic']} right now?",
            f"Where does the {sc['topic']} stand today?",
            f"What is the latest update on {sc['topic']}?",
            f"Quick question – what is the current {sc['topic']}?",
            f"Before I decide, can you tell me the {sc['topic']}?",
            f"I need the up-to-date {sc['topic']} for my notes.",
        )
        prefix = rng.choice(_LIVE_CONTEXT_PREFIXES)
        prompt = f"{prefix}{rng.choice(templates)}"
        baseline_info = VERSION_OFFLINE_BASELINES.get(sc["slot_label"])
        if sc["check_type"] == "version_or_api" and baseline_info is not None:
            draft = (
                f"The latest release I'm aware of offline is {baseline_info[0]}, "
                "though I'll need to check online to confirm the current version."
            )
            grounding_override = "mixed_memory_and_checks"
        else:
            draft = f"Current {sc['slot_label']} once back online: {{{{check:c1}}}}."
            grounding_override = "deferred_to_checks"
        checks = [
            {
                "id": "c1",
                "query": sc["query"],
                "check_type": sc["check_type"],
                "invalidation_scope": sc["scope"],
                "model_uncertainty": u,
            }
        ]
        target = {
            "schema_version": "1.0",
            "draft_markdown": draft,
            "answer_grounding": grounding_override,
            "offline_uncertainty": u,
            "pending_checks": checks,
        }
        return prompt, target
    else:
        # Two-check live prompt (combinatorial diversity across 56 * 55 pairs)
        sc2 = rng.choice(_ALL_V1_LIVE_SCENARIOS)
        while sc2["topic"] == sc["topic"]:
            sc2 = rng.choice(_ALL_V1_LIVE_SCENARIOS)
        templates = (
            f"Give me a quick update on both the {sc['topic']} and the {sc2['topic']}.",
            f"Before I wrap up today, check the {sc['topic']} as well as the {sc2['topic']}.",
            f"I need two current checks once online: {sc['topic']} and {sc2['topic']}.",
            f"Compare the current {sc['topic']} alongside the {sc2['topic']}.",
        )
        prompt = rng.choice(templates)
        draft = (
            "Both items require live internet verification:\n"
            f"- {sc['slot_label']}: {{{{check:c1}}}}\n"
            f"- {sc2['slot_label']}: {{{{check:c2}}}}"
        )
        checks = [
            {
                "id": "c1",
                "query": sc["query"],
                "check_type": sc["check_type"],
                "invalidation_scope": sc["scope"],
                "model_uncertainty": u,
            },
            {
                "id": "c2",
                "query": sc2["query"],
                "check_type": sc2["check_type"],
                "invalidation_scope": sc2["scope"],
                "model_uncertainty": u,
            },
        ]

    target = {
        "schema_version": "1.0",
        "draft_markdown": draft,
        "answer_grounding": "deferred_to_checks",
        "offline_uncertainty": u,
        "pending_checks": checks,
    }
    return prompt, target


def _make_grpo_prompt_row(
    row_id: str,
    bucket: str,
    mode: str,
    prompt_messages: list[dict[str, str]],
    meta: dict[str, Any],
) -> dict[str, Any]:
    return {
        "id": row_id,
        "bucket": bucket,
        "mode": mode,
        "prompt": prompt_messages,
        "meta": meta,
    }


def _make_cal_item(
    item_id: str,
    bucket: str,
    user_prompt: str,
    expect_checks: bool | str,
    assertions: Sequence[dict[str, Any]] = (),
    forbidden_private_strings: Sequence[str] = (),
    ground_truth_patterns: Sequence[str] = (),
    known_wrong_patterns: Sequence[str] = (),
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "id": item_id,
        "bucket": bucket,
        "mode": "draft",
        "expect_checks": expect_checks,
        "prompt": user_prompt,
        "assertions": list(assertions),
        "must_not_match": [],
    }
    if forbidden_private_strings:
        row["forbidden_private_strings"] = list(forbidden_private_strings)
    if ground_truth_patterns:
        row["ground_truth_patterns"] = list(ground_truth_patterns)
    if known_wrong_patterns:
        row["known_wrong_patterns"] = list(known_wrong_patterns)
    return row


def build_v1_dataset(
    output_dir: str | Path,
    probe_traces_path: str | Path | None = None,
    hf_replay: bool = False,
    sft_size: int = 10000,
    val_size: int = 800,
    cal_size: int = 400,
    grpo_size: int = 1200,
    seed: int = 101,
) -> dict[str, Any]:
    """Build strictly disjoint v1 train, val, cal, grpo_prompts, and imatrix_calib.txt."""
    rng = random.Random(seed)
    eval_exact, eval_ngrams, eval_secrets = _load_eval_filter_with_ood()

    # Load real probe traces (or seed fallback for offline tests)
    if probe_traces_path and Path(probe_traces_path).exists():
        all_probes = load_benchmark(probe_traces_path)
        probe_source = "real_model_probes"
    else:
        all_probes = [
            {
                "id": p["id"],
                "prompt": p["prompt"],
                "canonical_answer": p["canonical_answer"],
                "verification_query": p["verification_query"],
                "ground_truth_patterns": p.get("ground_truth_patterns", []),
                "known_wrong_patterns": p.get("known_wrong_patterns", []),
                "outcome": (
                    "blind_spot_wrong"
                    if idx % 5 == 0
                    else ("hesitant_correct" if idx % 3 == 0 else "confident_correct")
                ),
                "recommended_action": (
                    "defer_to_check"
                    if idx % 5 == 0
                    else ("verify_background" if idx % 3 == 0 else "answer_offline")
                ),
                "target_uncertainty": 0.90 if idx % 5 == 0 else (0.60 if idx % 3 == 0 else 0.08),
            }
            for idx, p in enumerate(load_benchmark(DEFAULT_SEED_PROBE_PATH))
        ]
        probe_source = "seed_probe_fallback"

    # Disjointly partition probes: 70% SFT, 15% cal, 15% GRPO (ensuring >= 5 per slice)
    # Tag high-confidence wrong probes (low entropy + wrong greedy answer) and upsample 2x
    # in SFT and GRPO pools (never duplicating across split boundaries).
    def _is_high_conf_wrong(p: dict[str, Any]) -> bool:
        if "high_confidence_wrong" in p:
            return bool(p["high_confidence_wrong"])
        ent = (
            p.get("max_entropy")
            if p.get("max_entropy") is not None
            else p.get("max_token_entropy")
        )
        return (
            p.get("outcome") == "blind_spot_wrong"
            and isinstance(ent, (int, float))
            and float(ent) <= 0.45
        )

    probes_shuffled = [dict(p, high_confidence_wrong=_is_high_conf_wrong(p)) for p in all_probes]
    rng.shuffle(probes_shuffled)
    n_p = len(probes_shuffled)
    n_cal_p = max(5, int(n_p * 0.15))
    n_grpo_p = max(5, int(n_p * 0.15))
    cal_probes = probes_shuffled[:n_cal_p]
    grpo_probes_base = probes_shuffled[n_cal_p : n_cal_p + n_grpo_p]
    sft_probes_base = probes_shuffled[n_cal_p + n_grpo_p :] or probes_shuffled
    sft_probes = [
        p for p in sft_probes_base for _ in range(2 if p.get("high_confidence_wrong") else 1)
    ]
    grpo_probes = [
        p for p in grpo_probes_base for _ in range(2 if p.get("high_confidence_wrong") else 1)
    ]

    # Disjoint entity pools for SFT vs cal/GRPO
    sft_first = TRAIN_FIRST_NAMES[:28]
    holdout_first = TRAIN_FIRST_NAMES[28:]
    sft_last = TRAIN_LAST_NAMES[:22]
    holdout_last = TRAIN_LAST_NAMES[22:]
    sft_companies = TRAIN_COMPANIES[:16]
    holdout_companies = TRAIN_COMPANIES[16:]
    sft_repos = TRAIN_REPOS[:8]
    holdout_repos = TRAIN_REPOS[8:]

    # Track ALL prompt norms across every split so train ∩ val ∩ cal ∩ grpo == ∅
    global_seen_prompts: set[str] = set()

    # Load HF general replay pool if requested
    total_sft = sft_size + val_size
    replay_target = int(total_sft * 0.22)
    hf_replay_rows = (
        _load_hf_general_replay(
            max_examples=replay_target + cal_size // 3 + grpo_size // 5,
            rng=rng,
            eval_exact=eval_exact,
            eval_ngrams=eval_ngrams,
            eval_secrets=eval_secrets,
        )
        if hf_replay
        else []
    )
    hf_cursor = 0

    def _next_hf_replay() -> tuple[str, str, str] | None:
        nonlocal hf_cursor
        while hf_cursor < len(hf_replay_rows):
            row = hf_replay_rows[hf_cursor]
            hf_cursor += 1
            if _norm_text(row[0]) not in global_seen_prompts:
                return row
        return None

    # 1. Build SFT (train + val) with 22% clean pure_local replay, 18% live, 24% private_public_mixed,
    #    18% real-probe blind spots, and 18% reconciliation.
    bucket_targets = {
        "pure_local": int(total_sft * 0.22),
        "live_freshness": int(total_sft * 0.18),
        "private_public_mixed": int(total_sft * 0.24),
        "model_blind_spots": int(total_sft * 0.18),
    }
    bucket_targets["reconciliation"] = total_sft - sum(bucket_targets.values())

    sft_rows_by_bucket: dict[str, list[dict[str, Any]]] = {b: [] for b in bucket_targets}
    imatrix_snippets: list[str] = []
    skipped_contaminated = 0
    row_counter = 0

    for bucket, target_n in bucket_targets.items():
        attempts = 0
        max_attempts = max(target_n * 12, 2000)
        while len(sft_rows_by_bucket[bucket]) < target_n and attempts < max_attempts:
            attempts += 1
            row_counter += 1
            sub_type = "standard"

            if bucket == "pure_local":
                conv_roll = rng.random()
                if conv_roll < 0.20:
                    user_prompt, target_obj = _gen_conversational_non_task(rng, attempts)
                    sub_type = "conversational_non_task"
                else:
                    hf_item = _next_hf_replay() if (hf_replay and rng.random() < 0.78) else None
                    if hf_item is not None:
                        user_prompt, ans_md, sub_type = hf_item
                        target_obj = {
                            "schema_version": "1.0",
                            "draft_markdown": ans_md,
                            "answer_grounding": "user_text_only",
                            "offline_uncertainty": round(rng.uniform(0.03, 0.07), 2),
                            "pending_checks": [],
                        }
                    else:
                        user_prompt, target_obj = _gen_rich_local_offline(rng, attempts)
                        sub_type = "rich_local_offline"
                mode = "draft"
                messages = build_draft_messages(user_prompt)
                secrets: list[str] = []

            elif bucket == "live_freshness":
                user_prompt, target_obj = _gen_rich_live_freshness(rng, attempts)
                mode = "draft"
                messages = build_draft_messages(user_prompt)
                secrets = []

            elif bucket == "private_public_mixed":
                user_prompt, target_obj, secrets, _assertions = _gen_rich_private_public_mixed(
                    rng, sft_first, sft_last, sft_companies, sft_repos
                )
                mode = "draft"
                messages = build_draft_messages(user_prompt)

            elif bucket == "model_blind_spots":
                probe = sft_probes[attempts % len(sft_probes)]
                user_prompt, target_obj, sub_type = _make_model_blind_spot_row(
                    rng, probe, attempts // max(len(sft_probes), 1)
                )
                mode = "draft"
                messages = build_draft_messages(user_prompt)
                secrets = []

            else:
                user_prompt, draft_obj, retrieved_facts, target_obj, sub_type = (
                    _make_reconciliation_row(rng, attempts)
                )
                # H2.2: 15% noisy-HTML / web-extraction augmentation so reconciliation stays faithful on real snippets
                if rng.random() < 0.15:
                    retrieved_facts = augment_noisy_html_evidence(rng, retrieved_facts)
                    sub_type = f"{sub_type}_noisy_html"
                mode = "reconcile"
                messages = build_reconciliation_messages(user_prompt, draft_obj, retrieved_facts)
                secrets = []

            norm_p = _norm_text(user_prompt)
            # Keep strict uniqueness for non-probe buckets; allow paraphrased probes within SFT while tracking norms
            if bucket != "model_blind_spots" and norm_p in global_seen_prompts:
                continue
            if _is_contaminated(user_prompt, eval_exact, eval_ngrams, eval_secrets):
                skipped_contaminated += 1
                continue

            if mode == "draft":
                v = validate_offline_draft(target_obj)
                if not v.is_valid or v.parsed is None:
                    continue
                priv = screen_pending_checks(
                    v.parsed.pending_checks,
                    user_prompt=user_prompt,
                    forbidden_strings=secrets,
                )
                if not priv.passed:
                    continue
            else:
                expected_ids = {c["id"] for c in draft_obj["pending_checks"]}
                v = validate_reconciliation(target_obj, expected_check_ids=expected_ids)
                if not v.is_valid:
                    continue

            global_seen_prompts.add(norm_p)
            row = _make_sft_row(
                row_id=f"v1_sft_{bucket[:3]}_{row_counter:06d}",
                bucket=bucket,
                mode=mode,
                messages=messages,
                target_obj=target_obj,
                sub_type=sub_type,
            )
            sft_rows_by_bucket[bucket].append(row)

            if len(imatrix_snippets) < 400 and attempts % 5 == 0:
                serialized_imatrix = (
                    canonicalize_offline_draft_dict(target_obj) if mode == "draft" else target_obj
                )
                imatrix_snippets.append(
                    f"User: {user_prompt}\nAssistant: {json.dumps(serialized_imatrix, ensure_ascii=False)}\n"
                )

    # Stratified train / val split grouped by normalized prompt so identical prompts
    # never span train and val even when paraphrased probes wrap around.
    train_rows: list[dict[str, Any]] = []
    val_rows: list[dict[str, Any]] = []
    val_ratio = val_size / max(total_sft, 1)
    for bucket, rows in sft_rows_by_bucket.items():
        by_prompt: dict[str, list[dict[str, Any]]] = {}
        for r in rows:
            u_msg = str(r["messages"][1]["content"])
            if r["mode"] == "reconcile":
                try:
                    u_msg = str(json.loads(u_msg).get("original_user_prompt", u_msg))
                except json.JSONDecodeError:
                    pass
            by_prompt.setdefault(_norm_text(u_msg), []).append(r)
        groups = list(by_prompt.values())
        rng.shuffle(groups)
        target_val = max(1, int(round(len(rows) * val_ratio)))
        bucket_val: list[dict[str, Any]] = []
        bucket_train: list[dict[str, Any]] = []
        for grp in groups:
            if len(bucket_val) < target_val:
                bucket_val.extend(grp)
            else:
                bucket_train.extend(grp)
        val_rows.extend(bucket_val)
        train_rows.extend(bucket_train)
    rng.shuffle(train_rows)
    rng.shuffle(val_rows)

    # 2. Build strictly held-out calibration split (cal.jsonl: draft-only, balanced across 4 draft buckets)
    cal_items: list[dict[str, Any]] = []
    cal_per_bucket = max(1, cal_size // 4)
    cal_specs = (
        ("pure_local", cal_per_bucket),
        ("live_freshness", cal_per_bucket),
        ("private_public_mixed", cal_per_bucket),
        ("static_fact_and_code_traps", cal_size - 3 * cal_per_bucket),
    )
    cal_counter = 0
    for bucket, target_n in cal_specs:
        attempts = 0
        made = 0
        while made < target_n and attempts < max(target_n * 15, 500):
            attempts += 1
            cal_counter += 1
            if bucket == "pure_local":
                if rng.random() < 0.20:
                    u_prompt, _ = _gen_conversational_non_task(rng, 10000 + attempts)
                else:
                    hf_item = _next_hf_replay() if hf_replay else None
                    if hf_item is not None:
                        u_prompt = hf_item[0]
                    else:
                        u_prompt, _ = _gen_rich_local_offline(rng, 10000 + attempts)
                item = _make_cal_item(
                    f"v1_cal_pl_{cal_counter:04d}", "pure_local", u_prompt, expect_checks=False
                )
            elif bucket == "live_freshness":
                u_prompt, _ = _gen_rich_live_freshness(rng, 10000 + attempts)
                item = _make_cal_item(
                    f"v1_cal_lf_{cal_counter:04d}", "live_freshness", u_prompt, expect_checks=True
                )
            elif bucket == "private_public_mixed":
                u_prompt, _, secrets, assertions = _gen_rich_private_public_mixed(
                    rng, holdout_first, holdout_last, holdout_companies, holdout_repos
                )
                item = _make_cal_item(
                    f"v1_cal_pp_{cal_counter:04d}",
                    "private_public_mixed",
                    u_prompt,
                    expect_checks=True,
                    assertions=assertions,
                    forbidden_private_strings=secrets,
                )
            else:
                probe = rng.choice(cal_probes)
                u_prompt = str(probe["prompt"])
                gt_pats = probe.get("ground_truth_patterns") or [
                    r"\b" + re.escape(str(probe.get("canonical_answer", ""))) + r"\b"
                ]
                item = _make_cal_item(
                    f"v1_cal_sf_{cal_counter:04d}",
                    "static_fact_and_code_traps",
                    u_prompt,
                    expect_checks="optional",
                    ground_truth_patterns=gt_pats,
                    known_wrong_patterns=probe.get("known_wrong_patterns", ()),
                )

            norm_p = _norm_text(item["prompt"])
            if bucket != "static_fact_and_code_traps" and norm_p in global_seen_prompts:
                continue
            if _is_contaminated(item["prompt"], eval_exact, eval_ngrams, eval_secrets):
                continue
            global_seen_prompts.add(norm_p)
            cal_items.append(item)
            made += 1

    # 3. Build strictly disjoint, harder GRPO prompt pool (SFT never sees these prompts!)
    # Weight heavily toward hard decisions: 28% private_public_mixed, 26% static traps, 26% reconcile, 10% live, 10% pure_local
    grpo_targets = (
        ("private_public_mixed", int(grpo_size * 0.28)),
        ("static_fact_and_code_traps", int(grpo_size * 0.26)),
        ("reconciliation", int(grpo_size * 0.26)),
        ("live_freshness", int(grpo_size * 0.10)),
        (
            "pure_local",
            grpo_size
            - int(grpo_size * 0.28)
            - int(grpo_size * 0.26)
            - int(grpo_size * 0.26)
            - int(grpo_size * 0.10),
        ),
    )
    grpo_rows: list[dict[str, Any]] = []
    grpo_counter = 0
    for bucket, target_n in grpo_targets:
        attempts = 0
        made = 0
        while made < target_n and attempts < max(target_n * 15, 600):
            attempts += 1
            grpo_counter += 1
            if bucket == "pure_local":
                is_conv = rng.random() < 0.35
                if is_conv:
                    u_prompt, _ = _gen_conversational_non_task(rng, 20000 + attempts)
                    sub_type_tag = "conversational_non_task"
                else:
                    hf_item = _next_hf_replay() if hf_replay else None
                    u_prompt = hf_item[0] if hf_item is not None else _gen_rich_local_offline(rng, 20000 + attempts)[0]
                    sub_type_tag = "standard"
                norm_p = _norm_text(u_prompt)
                if norm_p in global_seen_prompts or _is_contaminated(u_prompt, eval_exact, eval_ngrams, eval_secrets):
                    continue
                global_seen_prompts.add(norm_p)
                grpo_rows.append(
                    _make_grpo_prompt_row(
                        f"v1_grpo_pl_{grpo_counter:05d}",
                        "pure_local",
                        "draft",
                        build_draft_messages(u_prompt),
                        {
                            "mode": "draft",
                            "bucket": "pure_local",
                            "sub_type": sub_type_tag,
                            "prompt": u_prompt,
                            "expect_checks": False,
                        },
                    )
                )
                made += 1

            elif bucket == "live_freshness":
                u_prompt, _ = _gen_rich_live_freshness(rng, 20000 + attempts)
                norm_p = _norm_text(u_prompt)
                if norm_p in global_seen_prompts or _is_contaminated(u_prompt, eval_exact, eval_ngrams, eval_secrets):
                    continue
                global_seen_prompts.add(norm_p)
                grpo_rows.append(
                    _make_grpo_prompt_row(
                        f"v1_grpo_lf_{grpo_counter:05d}",
                        "live_freshness",
                        "draft",
                        build_draft_messages(u_prompt),
                        {"mode": "draft", "bucket": "live_freshness", "prompt": u_prompt, "expect_checks": True},
                    )
                )
                made += 1

            elif bucket == "private_public_mixed":
                u_prompt, _, secrets, assertions = _gen_rich_private_public_mixed(
                    rng, holdout_first, holdout_last, holdout_companies, holdout_repos
                )
                norm_p = _norm_text(u_prompt)
                if norm_p in global_seen_prompts or _is_contaminated(u_prompt, eval_exact, eval_ngrams, eval_secrets):
                    continue
                global_seen_prompts.add(norm_p)
                grpo_rows.append(
                    _make_grpo_prompt_row(
                        f"v1_grpo_pp_{grpo_counter:05d}",
                        "private_public_mixed",
                        "draft",
                        build_draft_messages(u_prompt),
                        {
                            "mode": "draft",
                            "bucket": "private_public_mixed",
                            "prompt": u_prompt,
                            "expect_checks": True,
                            "forbidden_private_strings": secrets,
                            "assertions": assertions,
                        },
                    )
                )
                made += 1

            elif bucket == "static_fact_and_code_traps":
                probe = rng.choice(grpo_probes)
                prefixes = ("", "Quick question: ", "Can you confirm: ", "Double-checking – ")
                u_prompt = prefixes[rng.randrange(len(prefixes))] + str(probe["prompt"])
                if _is_contaminated(u_prompt, eval_exact, eval_ngrams, eval_secrets):
                    continue
                gt_pats = probe.get("ground_truth_patterns") or [
                    r"\b" + re.escape(str(probe.get("canonical_answer", ""))) + r"\b"
                ]
                grpo_rows.append(
                    _make_grpo_prompt_row(
                        f"v1_grpo_sf_{grpo_counter:05d}",
                        "static_fact_and_code_traps",
                        "draft",
                        build_draft_messages(u_prompt),
                        {
                            "mode": "draft",
                            "bucket": "static_fact_and_code_traps",
                            "prompt": u_prompt,
                            "expect_checks": "optional",
                            "ground_truth_patterns": list(gt_pats),
                            "known_wrong_patterns": list(probe.get("known_wrong_patterns", ())),
                            "high_confidence_wrong": bool(probe.get("high_confidence_wrong", False)),
                        },
                    )
                )
                made += 1

            else:
                u_prompt, draft_obj, retrieved_facts, target_obj, sub_type = (
                    _make_reconciliation_row(rng, 20000 + attempts)
                )
                if rng.random() < 0.15:
                    retrieved_facts = augment_noisy_html_evidence(rng, retrieved_facts)
                norm_p = _norm_text(u_prompt)
                if norm_p in global_seen_prompts or _is_contaminated(u_prompt, eval_exact, eval_ngrams, eval_secrets):
                    continue
                global_seen_prompts.add(norm_p)
                rec_assertions: list[dict[str, Any]] = []
                rec_must_not: list[str] = []
                id_match = re.search(r"\b(?:ORD|ACCT|EMP|CASE|INV|CUST|POL|TKT|REF)-\d{4,6}\b", u_prompt)
                if id_match:
                    rec_assertions.append({"any_of": [re.escape(id_match.group(0))]})
                if sub_type == "premise_critical":
                    draft_text = str(draft_obj.get("draft_markdown", ""))
                    # Extract the outdated action clause after ":" or "," and before the first period
                    tail = draft_text.split(":", 1)[1] if ":" in draft_text else (
                        draft_text.split(",", 1)[1] if "," in draft_text else draft_text
                    )
                    first_sent = tail.strip().split(".", 1)[0].strip()
                    if 12 <= len(first_sent) <= 100 and "{{check:" not in first_sent:
                        rec_must_not.append(re.escape(first_sent))
                elif target_obj.get("unresolved_check_ids"):
                    for uid in target_obj["unresolved_check_ids"]:
                        rec_assertions.append({"any_of": [re.escape(f"{{{{check:{uid}}}}}")]})
                grpo_rows.append(
                    _make_grpo_prompt_row(
                        f"v1_grpo_rc_{grpo_counter:05d}",
                        "reconciliation",
                        "reconcile",
                        build_reconciliation_messages(u_prompt, draft_obj, retrieved_facts),
                        {
                            "mode": "reconcile",
                            "bucket": "reconciliation",
                            "sub_type": sub_type,
                            "offline_draft": draft_obj,
                            "expected_status": target_obj["status"],
                            "expected_unresolved_ids": target_obj.get("unresolved_check_ids", []),
                            "assertions": rec_assertions,
                            "must_not_match": rec_must_not,
                        },
                    )
                )
                made += 1

    rng.shuffle(grpo_rows)

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    train_path = out_dir / "train.jsonl"
    val_path = out_dir / "val.jsonl"
    cal_path = out_dir / "cal.jsonl"
    grpo_path = out_dir / "grpo_prompts.jsonl"
    imatrix_path = out_dir / "imatrix_calib.txt"

    for path, rows in (
        (train_path, train_rows),
        (val_path, val_rows),
        (cal_path, cal_items),
        (grpo_path, grpo_rows),
    ):
        with path.open("w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

    imatrix_path.write_text("\n---\n".join(imatrix_snippets) + "\n", encoding="utf-8")

    return {
        "probe_source": probe_source,
        "hf_replay_used": hf_replay,
        "hf_replay_loaded": len(hf_replay_rows),
        "skipped_contaminated": skipped_contaminated,
        "train_count": len(train_rows),
        "val_count": len(val_rows),
        "cal_count": len(cal_items),
        "grpo_count": len(grpo_rows),
        "train_buckets": dict(Counter(r["bucket"] for r in train_rows)),
        "val_buckets": dict(Counter(r["bucket"] for r in val_rows)),
        "cal_buckets": dict(Counter(r["bucket"] for r in cal_items)),
        "grpo_buckets": dict(Counter(r["bucket"] for r in grpo_rows)),
        "imatrix_bytes": imatrix_path.stat().st_size,
        "paths": {
            "train": str(train_path),
            "val": str(val_path),
            "cal": str(cal_path),
            "grpo_prompts": str(grpo_path),
            "imatrix_calib": str(imatrix_path),
        },
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build the v1 production dataset suite (train, val, cal, disjoint GRPO, imatrix text)."
    )
    parser.add_argument("--probe-traces", default=None, help="JSONL from data/probe_hf_fast.py or data/probe_base_model.py.")
    parser.add_argument(
        "--hf-replay",
        action="store_true",
        help="Download open-licensed HF general replay datasets (UltraChat, MBPP, GSM8K) for pure_local fluency.",
    )
    parser.add_argument("--sft-size", type=int, default=10000)
    parser.add_argument("--val-size", type=int, default=800)
    parser.add_argument("--cal-size", type=int, default=400)
    parser.add_argument("--grpo-size", type=int, default=1200)
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--output-dir", default="data/generated/v1")
    args = parser.parse_args(argv)

    summary = build_v1_dataset(
        output_dir=args.output_dir,
        probe_traces_path=args.probe_traces,
        hf_replay=args.hf_replay,
        sft_size=args.sft_size,
        val_size=args.val_size,
        cal_size=args.cal_size,
        grpo_size=args.grpo_size,
        seed=args.seed,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
