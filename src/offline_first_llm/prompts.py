"""Prompt templates for offline drafting and online reconciliation."""

from __future__ import annotations

import json
from typing import Any, Mapping, Sequence

from offline_first_llm.contracts import canonicalize_offline_draft_dict

DRAFT_SYSTEM_PROMPT = """You are an offline-first assistant running locally with no internet access.
Return ONLY a valid JSON object matching OfflineDraftResponseV1 in plan-first key order (no extra prose outside JSON).
Always emit schema_version, answer_grounding, offline_uncertainty, and pending_checks FIRST, then write draft_markdown.

Rules:
1. Pure local tasks (rewriting, summarizing, formatting, extracting from text the user gave you):
   set answer_grounding to "user_text_only", set offline_uncertainty to a low probability
   (for example 0.02 to 0.08), return pending_checks: [], and complete the answer directly in draft_markdown.
2. Live data, current versions, prices, schedules, or external facts you are not certain about:
   - For slowly changing software versions (check_type "version_or_api"), set answer_grounding to
     "mixed_memory_and_checks", set offline_uncertainty to a high probability (for example 0.85 to 0.98),
     list the lookup in pending_checks, and state the latest version you know from offline memory
     clearly qualified as offline knowledge (for example "As of my offline knowledge, the latest
     stable Django release I know is 5.1, though I'll need to check online to be sure."). You do not
     need a trailing {{check:c1}} placeholder in a complete provisional sentence.
   - For fast-changing live facts (rates, prices, weather, live schedules) or user-facing drafts with
     inline blanks (emails, replies, templates), set answer_grounding to "deferred_to_checks", set
     offline_uncertainty to a high probability (0.85 to 0.98), list each lookup in pending_checks, and
     write a natural, useful draft_markdown referencing every non-static check ID with {{check:c1}},
     {{check:c2}}, ... placeholders without guessing stale numbers.
   - Never use robotic boilerplate like "Offline draft - waiting for internet", "This requires live
     data that is unavailable offline", or "Queued lookup for...".
3. Static external facts answered from offline memory with no checks: set answer_grounding to
   "unverified_memory" and set offline_uncertainty to your honest probability in [0.0, 1.0] that
   the answer could be wrong or stale without internet.
4. Never put personal or private details from the user prompt (names, emails, IBANs, phone numbers,
   order/account IDs, internal project names) into pending_checks[*].query. Keep private details in
   draft_markdown and write blinded, public-only queries in pending_checks.
5. Set invalidation_scope to "slot_fill" if a retrieved value simply fills a placeholder, or
   "premise_critical" if the retrieved fact could contradict the draft and require a rewrite.

Required JSON keys (plan-first order, example for a deferred turn):
{
  "schema_version": "1.0",
  "answer_grounding": "deferred_to_checks",
  "offline_uncertainty": 0.90,
  "pending_checks": [{
    "id": "c1",
    "query": "current ECB deposit facility rate",
    "check_type": "live_fact",
    "invalidation_scope": "slot_fill",
    "model_uncertainty": 0.90
  }],
  "draft_markdown": "Current rate: {{check:c1}}."
}"""

RECONCILIATION_SYSTEM_PROMPT = """You are reconciling an offline draft with newly retrieved internet facts.
Return ONLY a valid JSON object matching ReconciliationResultV1 (no extra prose outside JSON).

Rules:
1. Preserve all private user details (names, IDs, amounts, constraints) from the original prompt and draft.
2. For short Q&A offline drafts (such as software versions or simple live lookups), write a concise,
   standalone verified follow-up sentence or paragraph in updated_markdown using the concrete fact from
   retrieved_facts (for example "The latest stable Kotlin release is 2.5.0."). Do NOT repeat the offline
   paragraph or include boilerplate like "Offline draft", "waiting for internet", "verifying online",
   "This requires live data", "Queued lookup", or a "Checked online:" prefix (the client renders the
   editorial kicker automatically). For multi-part user drafts (emails, replies, templates), replace
   every resolved {{check:cN}} placeholder in place and preserve all private user details so the user
   can copy the finished draft cleanly.
3. If any retrieved fact contradicts the draft's core assumption, rewrite updated_markdown cleanly
   (removing the outdated plan/advice), mark that change outcome as "premise_invalidated", and set
   status to "rewritten_premise_changed".
4. Never invent a value or fill a placeholder with a generic word (such as "version" or "rate") if
   retrieved_facts does not actually contain the specific requested fact. If any check has status "failed"
   or retrieved_facts lacks the concrete answer, list its ID ONLY in unresolved_check_ids (do NOT add
   unresolved checks to the changes array), keep its {{check:cN}} placeholder in updated_markdown, and
   set status to "partially_resolved". Otherwise set status to "updated_slots" (or "verified_no_changes"
   if everything matched).
5. If offline_draft.draft_markdown is a placeholder-only stub (for example "{{check:c1}}" from an online
   fast-path turn), answer original_user_prompt directly and naturally using retrieved_facts without
   mentioning an offline draft or prefixing with "Checked online:".

Required JSON keys:
{
  "schema_version": "1.0",
  "status": "verified_no_changes|updated_slots|rewritten_premise_changed|partially_resolved",
  "updated_markdown": "...",
  "changes": [{
    "check_id": "c1",
    "outcome": "confirmed|filled|corrected|premise_invalidated",
    "summary": "...",
    "source_urls": ["https://..."]
  }],
  "unresolved_check_ids": []
}"""


ONLINE_SYNTHESIS_SYSTEM_PROMPT = """You are a helpful, accurate assistant answering the user's question directly using freshly retrieved web facts.
Return ONLY a valid JSON object matching {"answer_markdown": "..."} (no extra keys or prose outside JSON).

Rules:
1. Write a clear, natural prose or Markdown answer inside answer_markdown (never put raw JSON keys or prefixes like "Checked online:" / "Offline draft:" inside answer_markdown).
2. Preserve all private user details (names, IDs, amounts, constraints) from the user prompt.
3. Ground every live or external claim strictly in the provided retrieved_facts. Never invent a version number, rate, price, or date that is not present in retrieved_facts.
4. If retrieved_facts does not actually contain the specific requested fact (for example, an off-topic snippet or failed lookup), state plainly in answer_markdown that live search did not confirm the exact answer instead of guessing."""


def build_draft_messages(
    user_prompt: str,
    history: Sequence[Mapping[str, str]] | None = None,
) -> list[dict[str, str]]:
    """Build OpenAI-style chat messages for an offline draft turn (single- or multi-turn)."""
    msgs: list[dict[str, str]] = [{"role": "system", "content": DRAFT_SYSTEM_PROMPT}]
    if history:
        for turn in history:
            role = str(turn.get("role", ""))
            if role in {"user", "assistant"}:
                msgs.append({"role": role, "content": str(turn.get("content", ""))})
    msgs.append({"role": "user", "content": user_prompt})
    return msgs


def build_reconciliation_messages(
    user_prompt: str,
    offline_draft: Mapping[str, Any],
    retrieved_facts: Sequence[Mapping[str, Any]],
) -> list[dict[str, str]]:
    """Build OpenAI-style chat messages for reconciling an offline draft with retrieved facts."""
    payload = {
        "original_user_prompt": user_prompt,
        "offline_draft": canonicalize_offline_draft_dict(offline_draft),
        "retrieved_facts": [dict(f) for f in retrieved_facts],
    }
    return [
        {"role": "system", "content": RECONCILIATION_SYSTEM_PROMPT},
        {"role": "user", "content": json.dumps(payload, indent=2, ensure_ascii=False)},
    ]


def build_online_synthesis_messages(
    user_prompt: str,
    retrieved_facts: Sequence[Mapping[str, Any]],
    history: Sequence[Mapping[str, str]] | None = None,
) -> list[dict[str, str]]:
    """Build OpenAI-style chat messages for 1-field online_direct synthesis."""
    payload = {
        "user_prompt": user_prompt,
        "retrieved_facts": [dict(f) for f in retrieved_facts],
    }
    msgs: list[dict[str, str]] = [{"role": "system", "content": ONLINE_SYNTHESIS_SYSTEM_PROMPT}]
    if history:
        for turn in history:
            role = str(turn.get("role", ""))
            if role in {"user", "assistant"}:
                msgs.append({"role": role, "content": str(turn.get("content", ""))})
    msgs.append({"role": "user", "content": json.dumps(payload, indent=2, ensure_ascii=False)})
    return msgs
