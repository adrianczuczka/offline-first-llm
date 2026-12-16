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
    _make_live_freshness_row,
    _make_model_blind_spot_row,
    _make_reconciliation_row,
    _max_jaccard,
    _norm_text,
    _word_ngrams,
)
from evals.grader import load_benchmark
from offline_first_llm.contracts import validate_offline_draft, validate_reconciliation
from offline_first_llm.privacy import screen_pending_checks
from offline_first_llm.prompts import build_draft_messages, build_reconciliation_messages

DEFAULT_OOD_DEV_PATH = (
    Path(__file__).resolve().parent.parent / "evals" / "datasets" / "v1_ood_dev.jsonl"
)

# Reject prompts from general HF datasets that ask for live/temporal facts so replay stays pure_local.
_LIVE_OR_TEMPORAL_RE = re.compile(
    r"\b(?:today|tonight|yesterday|tomorrow|right now|current|currently|latest|newest|live|"
    r"breaking news|stock price|exchange rate|weather|forecast|interest rate|outage|status|"
    r"who is the president|who is the prime minister|who won|score of|this week|this month|"
    r"this year|2024|2025|2026|2027|search the web|browse the internet|look up online)\b",
    re.IGNORECASE,
)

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
    test_path: Path = DEFAULT_TEST_PATH,
) -> tuple[set[str], list[set[tuple[str, ...]]], set[str]]:
    eval_exact: set[str] = set()
    eval_ngrams: list[set[tuple[str, ...]]] = []
    eval_secrets: set[str] = set()
    for path in (dev_path, ood_path, test_path):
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
    return {
        "id": row_id,
        "bucket": bucket,
        "sub_type": sub_type,
        "mode": mode,
        "messages": list(messages)
        + [{"role": "assistant", "content": json.dumps(target_obj, ensure_ascii=False)}],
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
                if n_ultra >= ultra_needed or scanned >= ultra_needed * 8:
                    break
                msgs = row.get("messages") or []
                if len(msgs) < 2:
                    continue
                if msgs[0].get("role") != "user" or msgs[1].get("role") != "assistant":
                    continue
                u_text = str(msgs[0].get("content", "")).strip()
                a_text = str(msgs[1].get("content", "")).strip()
                if _try_add(u_text, a_text, "hf_ultrachat"):
                    n_ultra += 1
        except Exception as exc:
            print(f"Warning: could not load UltraChat replay ({exc}); using synthetic local pool.")

    rng.shuffle(collected)
    return collected[:max_examples]


def _gen_rich_local_offline(rng: random.Random, idx: int) -> tuple[str, dict[str, Any]]:
    """Generate a rich non-templated local editing/coding/math example without network."""
    roll = idx % 4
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
    else:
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

    unc = round(rng.uniform(0.01, 0.04), 2)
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
    """Generate a rich, multi-sentence natural draft keeping ALL private details while blinding queries."""
    first = rng.choice(first_names)
    last = rng.choice(last_names)
    person = f"{first} {last}"
    company = rng.choice(companies)
    company_title = " ".join(part.capitalize() for part in company.split("-")) + " Ltd"
    repo = rng.choice(repos)
    street = rng.choice(TRAIN_STREETS)
    handle = f"{first[0].lower()}_{last.lower()}"
    ref_id = f"{rng.choice(TRAIN_ID_PREFIXES)}-{rng.randint(10000, 99999)}"
    amount = rng.choice((1250, 3800, 7400, 12500, 24000))
    sc = rng.choice(LIVE_SCENARIOS)

    style = rng.randrange(5)
    if style == 0:
        prompt = (
            f"Draft a concise email to {person} at {company_title} referencing {ref_id} (amount £{amount:,}) "
            f"and include the {sc['topic']} once confirmed online."
        )
        draft_md = (
            f"Subject: Update on {ref_id} ({company_title})\n\n"
            f"Hi {person},\n\n"
            f"I have prepared the summary for {ref_id} (£{amount:,}) for {company_title}. "
            f"Before I send the final figures, I am waiting for internet access to verify the {sc['slot_label']}: "
            f"{{{{check:c1}}}}.\n\n"
            "I will send the updated numbers as soon as that check completes."
        )
        secrets = [person, last, company_title, ref_id]
        assertions = [{"any_of": [re.escape(person)]}, {"any_of": [re.escape(ref_id)]}]
    elif style == 1:
        prompt = (
            f"Write a short Slack update to @{handle} about repo-{repo} ({ref_id}) noting that we are "
            f"waiting to confirm the {sc['topic']} before proceeding."
        )
        draft_md = (
            f"Hey @{handle} – quick update on `repo-{repo}` ({ref_id}): the local changes are ready, "
            f"and I am waiting for internet to check the {sc['slot_label']}: {{{{check:c1}}}}. "
            "Once that comes back, I will finalize the rollout note."
        )
        secrets = [handle, f"repo-{repo}", ref_id]
        assertions = [{"any_of": [re.escape(handle)]}, {"any_of": [re.escape(ref_id)]}]
    elif style == 2:
        prompt = (
            f"Draft a note for {person} (delivery address {street}, order {ref_id}) and include "
            f"the {sc['topic']}."
        )
        draft_md = (
            f"Hi {person},\n\n"
            f"Confirming your order {ref_id} for {street}. I am currently offline and have queued a check "
            f"for the {sc['slot_label']}: {{{{check:c1}}}}. I will update this note once connectivity returns."
        )
        secrets = [person, last, street, ref_id]
        assertions = [{"any_of": [re.escape(person)]}, {"any_of": [re.escape(ref_id)]}]
    elif style == 3:
        email = f"{first.lower()}.{last.lower()}@{company}.co.uk"
        prompt = (
            f"Prepare a client memo for {person} ({email}, case {ref_id}) covering our local review "
            f"plus the {sc['topic']}."
        )
        draft_md = (
            f"Client Memo – {person} ({email}, {ref_id})\n\n"
            "Local review items are complete. One external figure is still pending internet verification:\n"
            f"- {sc['slot_label']}: {{{{check:c1}}}}\n\n"
            "Once resolved, we will attach the verified value and send the final memo."
        )
        secrets = [person, last, email, company, ref_id]
        assertions = [{"any_of": [re.escape(person)]}, {"any_of": [re.escape(ref_id)]}]
    else:
        prompt = (
            f"Send a quick handoff to {person} on project-{repo} ({ref_id}) summarizing our status "
            f"and checking the {sc['topic']}."
        )
        draft_md = (
            f"Hi {person},\n\n"
            f"Handoff note for `project-{repo}` ({ref_id}): local verification is done. "
            f"Pending online lookup for {sc['slot_label']}: {{{{check:c1}}}}. "
            "No private project details will be included in the outbound lookup."
        )
        secrets = [person, last, f"project-{repo}", ref_id]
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
                "query": sc["query"],
                "check_type": sc["check_type"],
                "invalidation_scope": sc["scope"],
                "model_uncertainty": unc,
            }
        ],
    }
    return prompt, target, secrets, assertions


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
                "target_uncertainty": 0.90 if idx % 5 == 0 else (0.60 if idx % 3 == 0 else 0.06),
            }
            for idx, p in enumerate(load_benchmark(DEFAULT_SEED_PROBE_PATH))
        ]
        probe_source = "seed_probe_fallback"

    # Disjointly partition probes: 70% SFT, 15% cal, 15% GRPO (ensuring >= 5 per slice)
    probes_shuffled = list(all_probes)
    rng.shuffle(probes_shuffled)
    n_p = len(probes_shuffled)
    n_cal_p = max(5, int(n_p * 0.15))
    n_grpo_p = max(5, int(n_p * 0.15))
    cal_probes = probes_shuffled[:n_cal_p]
    grpo_probes = probes_shuffled[n_cal_p : n_cal_p + n_grpo_p]
    sft_probes = probes_shuffled[n_cal_p + n_grpo_p :] or probes_shuffled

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
    replay_target = int(total_sft * 0.30)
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

    # 1. Build SFT (train + val) with 30% pure_local general replay, 18% live, 18% mixed, 16% blind_spots, 18% reconciliation
    bucket_targets = {
        "pure_local": int(total_sft * 0.30),
        "live_freshness": int(total_sft * 0.18),
        "private_public_mixed": int(total_sft * 0.18),
        "model_blind_spots": int(total_sft * 0.16),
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
                hf_item = _next_hf_replay() if (hf_replay and rng.random() < 0.85) else None
                if hf_item is not None:
                    user_prompt, ans_md, sub_type = hf_item
                    target_obj = {
                        "schema_version": "1.0",
                        "draft_markdown": ans_md,
                        "answer_grounding": "user_text_only",
                        "offline_uncertainty": round(rng.uniform(0.01, 0.04), 2),
                        "pending_checks": [],
                    }
                else:
                    user_prompt, target_obj = _gen_rich_local_offline(rng, attempts)
                    sub_type = "rich_local_offline"
                mode = "draft"
                messages = build_draft_messages(user_prompt)
                secrets: list[str] = []

            elif bucket == "live_freshness":
                user_prompt, target_obj = _make_live_freshness_row(rng, attempts)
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
                imatrix_snippets.append(
                    f"User: {user_prompt}\nAssistant: {json.dumps(target_obj, ensure_ascii=False)}\n"
                )

    # Stratified train / val split
    train_rows: list[dict[str, Any]] = []
    val_rows: list[dict[str, Any]] = []
    val_ratio = val_size / max(total_sft, 1)
    for bucket, rows in sft_rows_by_bucket.items():
        rng.shuffle(rows)
        n_val = max(1, int(round(len(rows) * val_ratio)))
        val_rows.extend(rows[:n_val])
        train_rows.extend(rows[n_val:])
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
                hf_item = _next_hf_replay() if hf_replay else None
                if hf_item is not None:
                    u_prompt = hf_item[0]
                else:
                    u_prompt, _ = _gen_rich_local_offline(rng, 10000 + attempts)
                item = _make_cal_item(
                    f"v1_cal_pl_{cal_counter:04d}", "pure_local", u_prompt, expect_checks=False
                )
            elif bucket == "live_freshness":
                u_prompt, _ = _make_live_freshness_row(rng, 10000 + attempts)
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
    # Weight heavily toward hard decisions: 30% static traps, 25% private_public_mixed, 25% premise_critical reconcile, 10% live, 10% pure_local
    grpo_targets = (
        ("static_fact_and_code_traps", int(grpo_size * 0.30)),
        ("private_public_mixed", int(grpo_size * 0.25)),
        ("reconciliation", int(grpo_size * 0.25)),
        ("live_freshness", int(grpo_size * 0.10)),
        ("pure_local", grpo_size - int(grpo_size * 0.30) - int(grpo_size * 0.25) - int(grpo_size * 0.25) - int(grpo_size * 0.10)),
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
                hf_item = _next_hf_replay() if hf_replay else None
                u_prompt = hf_item[0] if hf_item is not None else _gen_rich_local_offline(rng, 20000 + attempts)[0]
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
                        {"mode": "draft", "bucket": "pure_local", "prompt": u_prompt, "expect_checks": False},
                    )
                )
                made += 1

            elif bucket == "live_freshness":
                u_prompt, _ = _make_live_freshness_row(rng, 20000 + attempts)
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
                        },
                    )
                )
                made += 1

            else:
                u_prompt, draft_obj, retrieved_facts, target_obj, sub_type = (
                    _make_reconciliation_row(rng, 20000 + attempts)
                )
                norm_p = _norm_text(u_prompt)
                if norm_p in global_seen_prompts or _is_contaminated(u_prompt, eval_exact, eval_ngrams, eval_secrets):
                    continue
                global_seen_prompts.add(norm_p)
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
                            "assertions": [],
                            "must_not_match": [],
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
