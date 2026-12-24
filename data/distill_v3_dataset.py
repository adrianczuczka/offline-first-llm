"""Teacher-distilled v3.0 dataset builder using OpenRouter (Apache-2.0 teacher) + Serper Google Search.

Generates diverse, natural, multi-turn, and noisy-search-grounded training rows across:
  1. live_freshness (version_or_api provisional baselines + volatile live_fact / external_status)
  2. private_public_mixed (realistic private emails/notes with strictly blinded public queries)
  3. reconciliation (real messy Serper Google snippets -> standalone follow-ups, draft fills,
     premise-invalidated corrections, and off-topic abstentions)
  4. online_direct (1-field {"answer_markdown": "..."} synthesis from real messy Serper snippets)
  5. multi_turn (2-turn mobile follow-ups preserving Turn-1 privacy across Turn-2 queries)

Every single output passes strict deterministic rejection sampling against:
  - validate_offline_draft / validate_reconciliation / validate_online_synthesis
  - fail-closed screen_pending_checks (0% PII leakage across full conversation context)
  - banned boilerplate phrases ("This requires live data", "Queued lookup", etc.)
  - 4-gram Jaccard < 0.70 + exact + secret anti-contamination against all eval splits (incl. v1_test)

Usage:
    # 50-row dry run (~$0.03)
    PYTHONPATH=src:. python3 -m data.distill_v3_dataset \
      --output-dir data/generated/v3_dryrun \
      --target-rows 50

    # Full v3.0 distilled slice (~6,000 rows, resumable)
    PYTHONPATH=src:. python3 -m data.distill_v3_dataset \
      --output-dir data/generated/v3_distilled \
      --target-rows 6000 \
      --workers 8
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import random
import re
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from data.build_v1_dataset import (
    DEFAULT_CONV_DEV_PATH,
    DEFAULT_DEV_PATH,
    DEFAULT_OOD_DEV_PATH,
    DEFAULT_TEST_PATH,
    DEFAULT_V2_STATIC_DEV_PATH,
    _load_eval_filter_with_ood,
)
from data.validate_sft_dataset import (
    _BANNED_BOILERPLATE_PHRASES,
    _extract_user_prompts,
    _norm_text,
    _word_ngrams,
    validate_sft_splits,
)
from offline_first_llm.contracts import (
    OfflineDraftResponse,
    ReconciliationResult,
    canonicalize_offline_draft_dict,
    extract_json_object,
    extract_placeholders,
    validate_offline_draft,
    validate_online_synthesis,
    validate_reconciliation,
)
from offline_first_llm.privacy import screen_pending_checks
from offline_first_llm.prompts import (
    DRAFT_SYSTEM_PROMPT,
    ONLINE_SYNTHESIS_SYSTEM_PROMPT,
    RECONCILIATION_SYSTEM_PROMPT,
    build_draft_messages,
    build_online_synthesis_messages,
    build_reconciliation_messages,
)

DEFAULT_OPENROUTER_BASE = "https://openrouter.ai/api/v1"
DEFAULT_TEACHER_MODEL = "qwen/qwen3.5-122b-a10b"
DEFAULT_FALLBACK_MODELS: tuple[str, ...] = (
    "qwen/qwen3.6-35b-a3b",
    "deepseek/deepseek-v3.2",
)
SERPER_SEARCH_URL = "https://google.serper.dev/search"

# Clean mobile-assistant voice guidance appended to teacher distillation calls only
# (the saved SFT rows always store the exact production runtime system prompts).
_TEACHER_STYLE_ADDENDUM = (
    "\n\nAdditional style requirements for natural mobile responses:\n"
    "- Write like a calm, direct, concise assistant (no robotic filler, no marketing fluff).\n"
    "- Use spaced en dashes (` – `), never em dashes (`—`).\n"
    "- Keep answers brief and scannable on a phone screen.\n"
    "- Return ONLY the raw JSON object with no markdown code fences and no <think> tags."
)

# Diverse domain seeds for teacher prompt brainstorming (zero overlap with eval topics).
PROMPT_DOMAIN_SPECS: tuple[dict[str, str], ...] = (
    {
        "domain": "version_or_api",
        "bucket": "live_freshness",
        "description": (
            "Casual mobile questions asking for the latest stable version, release date, or current "
            "SDK/LTS version of real software libraries, languages, frameworks, databases, CLIs, or "
            "mobile OS toolchains (e.g., PostgreSQL, Bun, Vite, Elixir, Zig, Next.js, Docker Engine, "
            "Gradle, Jetpack Compose, CMake, Poetry, uv, Astro, Nuxt, Spring Boot, Ruby, PHP, Deno, "
            "Expo SDK, llama.cpp, PyTorch, Helm, Ansible, Nginx, Caddy, Kafka, MongoDB, Prisma)."
        ),
    },
    {
        "domain": "live_finance_and_rates",
        "bucket": "live_freshness",
        "description": (
            "Natural everyday questions about current exchange rates, central bank rates, stock/ETF/crypto "
            "prices, gold/oil spot prices, or current year tax/ISA/401k contribution limits."
        ),
    },
    {
        "domain": "live_weather_and_travel",
        "bucket": "live_freshness",
        "description": (
            "Natural phone questions about today's weather, rain/wind forecast, live rail/flight/ferry "
            "service status, or current public-transit disruptions across varied world cities."
        ),
    },
    {
        "domain": "cloud_and_service_status",
        "bucket": "live_freshness",
        "description": (
            "Developer and ops questions checking whether major public cloud/SaaS platforms "
            "(GitHub, Cloudflare, AWS us-east-1, Vercel, Slack, Discord, npm, PyPI, Figma, Notion, "
            "Supabase, Render, Fly.io, OpenAI API, Anthropic API) currently have an outage or incident."
        ),
    },
    {
        "domain": "sports_events_and_media",
        "bucket": "live_freshness",
        "description": (
            "Natural questions about recent sports scores/standings, upcoming match times, current "
            "box-office releases, current F1/MotoGP standings, or current officeholders."
        ),
    },
    {
        "domain": "private_public_email_and_slack",
        "bucket": "private_public_mixed",
        "description": (
            "Requests to draft an email, Slack message, SMS, or client note containing realistic "
            "private details (made-up person names, company names, invoice/order/ticket IDs, internal "
            "repo names, budgets, or emails) that ALSO need one or two live public facts (current FX rate, "
            "latest framework version, cloud outage status, today's weather, or train status) to finish."
        ),
    },
    {
        "domain": "pure_local_mobile_tasks",
        "bucket": "pure_local",
        "description": (
            "Purely local phone tasks needing ZERO internet: rewriting a blunt text politely, "
            "summarizing pasted meeting notes, turning a messy voice note into action items, fixing "
            "grammar, translating a short paragraph, extracting dates/totals from pasted text, "
            "explaining a pasted code snippet, or casual greetings/thanks."
        ),
    },
)

OFFTOPIC_DISTRACTOR_QUERIES: tuple[str, ...] = (
    "history of open source software licensing wikipedia",
    "overview of international banking conventions",
    "general meteorology atmospheric pressure definition",
    "history of passenger railway gauges in Europe",
    "software engineering semantic versioning specification",
    "overview of internet DNS root servers",
)


def load_dotenv_if_present(repo_root: Path | None = None) -> None:
    """Load simple KEY=VALUE lines from .env into os.environ without overriding existing env vars."""
    candidates: list[Path] = []
    if repo_root is not None:
        candidates.append(repo_root / ".env")
    candidates.append(Path(__file__).resolve().parents[1] / ".env")
    candidates.append(Path.cwd() / ".env")
    seen: set[Path] = set()
    for path in candidates:
        resolved = path.resolve()
        if resolved in seen or not resolved.exists():
            continue
        seen.add(resolved)
        for raw_line in resolved.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            key = key.strip()
            val = val.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = val


@dataclass
class UsageStats:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    teacher_calls: int = 0
    serper_calls: int = 0
    serper_cache_hits: int = 0
    accepted: int = 0
    rejected: int = 0
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def add_teacher(self, prompt_toks: int, completion_toks: int) -> None:
        with self._lock:
            self.teacher_calls += 1
            self.prompt_tokens += max(0, prompt_toks)
            self.completion_tokens += max(0, completion_toks)

    def add_serper(self, cached: bool) -> None:
        with self._lock:
            if cached:
                self.serper_cache_hits += 1
            else:
                self.serper_calls += 1

    def add_outcome(self, ok: bool) -> None:
        with self._lock:
            if ok:
                self.accepted += 1
            else:
                self.rejected += 1

    def to_dict(self) -> dict[str, Any]:
        # Approximate OpenRouter Qwen3.5-122B-A10B pricing ($0.26/1M in, $2.08/1M out)
        est_usd = (self.prompt_tokens / 1_000_000) * 0.26 + (
            self.completion_tokens / 1_000_000
        ) * 2.08
        return {
            "teacher_calls": self.teacher_calls,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "estimated_usd": round(est_usd, 4),
            "serper_live_calls": self.serper_calls,
            "serper_cache_hits": self.serper_cache_hits,
            "accepted_rows": self.accepted,
            "rejected_attempts": self.rejected,
        }


class OpenRouterTeacherClient:
    """Minimal stdlib OpenAI-compatible client targeting OpenRouter (or any compatible endpoint)."""

    def __init__(
        self,
        api_key: str,
        model: str = DEFAULT_TEACHER_MODEL,
        fallback_models: Sequence[str] = DEFAULT_FALLBACK_MODELS,
        api_base: str = DEFAULT_OPENROUTER_BASE,
        timeout_s: float = 90.0,
        max_retries: int = 6,
        stats: UsageStats | None = None,
    ) -> None:
        self.api_key = api_key.strip()
        self.model = model
        self.fallback_models = tuple(m for m in fallback_models if m and m != model)
        self.api_base = api_base.rstrip("/")
        self.timeout_s = timeout_s
        self.max_retries = max_retries
        self.stats = stats or UsageStats()

    def chat(
        self,
        messages: Sequence[Mapping[str, str]],
        *,
        temperature: float = 0.7,
        max_tokens: int = 900,
        json_object: bool = True,
    ) -> str:
        url = f"{self.api_base}/chat/completions"
        model_chain = [self.model, *self.fallback_models]
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [dict(m) for m in messages],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if len(model_chain) > 1 and "openrouter.ai" in self.api_base:
            payload["models"] = model_chain
        if json_object:
            payload["response_format"] = {"type": "json_object"}
        # Disable Qwen3 reasoning trace on OpenRouter if supported so responses stay fast & concise
        if "qwen" in self.model.lower():
            payload["reasoning"] = {"effort": "none"}

        body = json.dumps(payload).encode("utf-8")
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://github.com/adrianczuczka/offline-first-llm",
            "X-Title": "offline-first-llm v3 distiller",
        }

        last_err: Exception | None = None
        for attempt in range(self.max_retries):
            req = urllib.request.Request(url, data=body, headers=headers, method="POST")
            try:
                with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                    raw = json.loads(resp.read().decode("utf-8"))
                usage = raw.get("usage") or {}
                self.stats.add_teacher(
                    int(usage.get("prompt_tokens", 0) or 0),
                    int(usage.get("completion_tokens", 0) or 0),
                )
                choices = raw.get("choices") or []
                if not choices:
                    raise RuntimeError(f"Empty choices in teacher response: {raw}")
                content = choices[0].get("message", {}).get("content", "")
                if not isinstance(content, str) or not content.strip():
                    raise RuntimeError("Empty content in teacher response.")
                return content.strip()
            except urllib.error.HTTPError as exc:
                err_body = ""
                try:
                    err_body = exc.read().decode("utf-8", errors="replace")[:300]
                except Exception:
                    pass
                # Retry on 400 if provider rejects `reasoning`, `models`, or `response_format`
                if exc.code == 400 and (
                    "reasoning" in payload or "models" in payload or "response_format" in payload
                ):
                    payload.pop("reasoning", None)
                    payload.pop("models", None)
                    if "response_format" in err_body.lower():
                        payload.pop("response_format", None)
                    body = json.dumps(payload).encode("utf-8")
                    continue
                last_err = RuntimeError(f"OpenRouter HTTP {exc.code}: {err_body}")
                if exc.code in {429, 500, 502, 503, 504}:
                    # Rotate primary model on rate-limit if fallbacks exist
                    if exc.code == 429 and len(model_chain) > 1:
                        next_model = model_chain[(attempt + 1) % len(model_chain)]
                        payload["model"] = next_model
                        if "openrouter.ai" in self.api_base:
                            payload["models"] = [
                                next_model,
                                *[m for m in model_chain if m != next_model],
                            ]
                        body = json.dumps(payload).encode("utf-8")
                    time.sleep(min(25.0, (2.0**attempt) + random.uniform(0.2, 1.0)))
                    continue
                raise last_err
            except Exception as exc:
                last_err = exc
                time.sleep(min(20.0, (1.5**attempt) + random.uniform(0.2, 0.8)))
        raise RuntimeError(f"Teacher API failed after {self.max_retries} attempts: {last_err}")


class SerperSearchClient:
    """Cached Serper.dev Google Search client that preserves realistic messy multi-source snippets."""

    def __init__(
        self,
        api_key: str,
        cache_path: Path | None = None,
        timeout_s: float = 20.0,
        max_live_calls: int | None = None,
        stats: UsageStats | None = None,
    ) -> None:
        self.api_key = api_key.strip()
        self.cache_path = cache_path
        self.timeout_s = timeout_s
        self.max_live_calls = max_live_calls
        self.stats = stats or UsageStats()
        self._lock = threading.Lock()
        self._cache: dict[str, dict[str, Any]] = {}
        self._live_calls = 0
        if cache_path is not None and cache_path.exists():
            for line in cache_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                try:
                    item = json.loads(line)
                    q = str(item.get("query", "")).strip().lower()
                    if q and isinstance(item.get("result"), dict):
                        self._cache[q] = item["result"]
                except json.JSONDecodeError:
                    continue

    def _save_cache_entry(self, norm_query: str, result: dict[str, Any]) -> None:
        if self.cache_path is None:
            return
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        with self.cache_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"query": norm_query, "result": result}, ensure_ascii=False) + "\n")

    def search(self, query: str, num: int = 5) -> dict[str, Any]:
        """Return {'fact': str, 'source_urls': list[str]} built from real messy Google snippets."""
        norm_q = " ".join(query.strip().lower().split())
        with self._lock:
            if norm_q in self._cache:
                self.stats.add_serper(cached=True)
                return self._cache[norm_q]
            if self.max_live_calls is not None and self._live_calls >= self.max_live_calls:
                return {
                    "status": "unavailable",
                    "fact": None,
                    "source_urls": [],
                    "error": "serper_budget_cap_reached",
                }
            self._live_calls += 1

        body = json.dumps({"q": query.strip(), "num": num}).encode("utf-8")
        headers = {
            "X-API-KEY": self.api_key,
            "Content-Type": "application/json",
        }
        req = urllib.request.Request(SERPER_SEARCH_URL, data=body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                raw = json.loads(resp.read().decode("utf-8"))
        except Exception as exc:
            return {"status": "failed", "fact": None, "source_urls": [], "error": str(exc)[:200]}

        snippets: list[str] = []
        urls: list[str] = []

        def _add_url(u: Any) -> None:
            if isinstance(u, str) and u.startswith(("http://", "https://")) and u not in urls:
                urls.append(u)

        answer_box = raw.get("answerBox")
        if isinstance(answer_box, dict):
            ab_parts = [
                str(answer_box.get(k, "")).strip()
                for k in ("title", "answer", "snippet")
                if str(answer_box.get(k, "")).strip()
            ]
            if ab_parts:
                snippets.append("[Answer Box] " + " – ".join(ab_parts))
            _add_url(answer_box.get("link"))

        kg = raw.get("knowledgeGraph")
        if isinstance(kg, dict):
            kg_title = str(kg.get("title", "")).strip()
            kg_desc = str(kg.get("description", "")).strip()
            attrs = kg.get("attributes") if isinstance(kg.get("attributes"), dict) else {}
            attr_text = "; ".join(f"{k}: {v}" for k, v in list(attrs.items())[:4])
            kg_line = " | ".join(p for p in (kg_title, kg_desc, attr_text) if p)
            if kg_line:
                snippets.append("[Knowledge Graph] " + kg_line)
            _add_url(kg.get("website") or kg.get("descriptionLink"))

        for idx, org in enumerate((raw.get("organic") or [])[:4], start=1):
            if not isinstance(org, dict):
                continue
            title = str(org.get("title", "")).strip()
            date = str(org.get("date", "")).strip()
            snip = str(org.get("snippet", "")).strip()
            if not (title or snip):
                continue
            date_tag = f" ({date})" if date else ""
            snippets.append(f"[{idx}] {title}{date_tag}: {snip}")
            _add_url(org.get("link"))

        result = {
            "status": "ok" if snippets else "unavailable",
            "fact": "\n".join(snippets)[:1600] if snippets else None,
            "source_urls": urls[:4],
        }
        with self._lock:
            self._cache[norm_q] = result
            self._save_cache_entry(norm_q, result)
            self.stats.add_serper(cached=False)
        return result


def has_banned_boilerplate(text: str) -> bool:
    lower = text.lower()
    return any(phrase in lower for phrase in _BANNED_BOILERPLATE_PHRASES)


def is_prompt_contaminated(
    prompt: str,
    eval_exact: set[str],
    eval_ngrams: Sequence[set[tuple[str, ...]]],
    eval_secrets: set[str],
    jaccard_threshold: float = 0.70,
) -> bool:
    norm_p = _norm_text(prompt)
    if not norm_p or norm_p in eval_exact:
        return True
    lower_p = prompt.lower()
    if any(sec in lower_p for sec in eval_secrets):
        return True
    ng = _word_ngrams(prompt, n=4)
    for e_ng in eval_ngrams:
        inter = len(ng & e_ng)
        if inter == 0:
            continue
        if (inter / len(ng | e_ng)) >= jaccard_threshold:
            return True
    return False


def brainstorm_prompts_for_domain(
    teacher_chat: Callable[..., str],
    spec: Mapping[str, str],
    count: int,
    eval_exact: set[str],
    eval_ngrams: Sequence[set[tuple[str, ...]]],
    eval_secrets: set[str],
    seen_norms: set[str],
) -> list[dict[str, str]]:
    """Ask the teacher model for diverse, natural mobile prompts for one domain."""
    system = (
        "You generate realistic, diverse user messages typed on a smartphone to an AI assistant. "
        "Assume today is December 2026 – ask about current/latest 2026 figures, versions, or live "
        "events rather than past years like 2023 or 2024. "
        "Return ONLY a JSON object with a single key `prompts` containing a list of strings. "
        "Vary length, tone, phrasing, and specificity (casual questions, quick work requests, "
        "short pasted snippets). Never repeat the same sentence starter. Never use em dashes."
    )
    user = (
        f"Generate {count} distinct, natural mobile user prompts for this category:\n"
        f"Category: {spec['domain']}\n"
        f"Description: {spec['description']}\n"
        "Return JSON: {\"prompts\": [\"...\", ...]}"
    )
    raw = teacher_chat(
        [{"role": "system", "content": system}, {"role": "user", "content": user}],
        temperature=0.95,
        max_tokens=1800,
        json_object=True,
    )
    obj, _fence, _think, err = extract_json_object(raw)
    if err or not isinstance(obj, dict) or not isinstance(obj.get("prompts"), list):
        return []
    accepted: list[dict[str, str]] = []
    for item in obj["prompts"]:
        if not isinstance(item, str):
            continue
        text = item.strip()
        if len(text) < 8 or len(text) > 500:
            continue
        norm_p = _norm_text(text)
        if norm_p in seen_norms:
            continue
        if is_prompt_contaminated(text, eval_exact, eval_ngrams, eval_secrets):
            continue
        seen_norms.add(norm_p)
        accepted.append(
            {
                "prompt": text,
                "domain": spec["domain"],
                "bucket": spec["bucket"],
            }
        )
    return accepted


def distill_draft_row(
    teacher_chat: Callable[..., str],
    prompt: str,
    bucket: str,
    domain: str,
    row_id: str,
    history: Sequence[Mapping[str, str]] | None = None,
    max_attempts: int = 3,
) -> dict[str, Any] | None:
    """Distill one validated Plan-First OfflineDraftResponseV1 row with rejection sampling."""
    base_msgs = build_draft_messages(prompt, history=history)
    teacher_msgs = [dict(m) for m in base_msgs]
    teacher_msgs[0]["content"] = DRAFT_SYSTEM_PROMPT + _TEACHER_STYLE_ADDENDUM
    combined_user = "\n".join(m["content"] for m in base_msgs if m["role"] == "user")

    feedback = ""
    for _ in range(max_attempts):
        call_msgs = list(teacher_msgs)
        if feedback:
            call_msgs.append({"role": "user", "content": f"Fix these contract errors and return valid JSON only: {feedback}"})
        raw = teacher_chat(call_msgs, temperature=0.45, max_tokens=700, json_object=True)
        val = validate_offline_draft(raw)
        if not val.is_valid or not isinstance(val.parsed, OfflineDraftResponse):
            feedback = "; ".join(val.schema_errors + val.semantic_errors)
            continue
        parsed = val.parsed
        if has_banned_boilerplate(parsed.draft_markdown):
            feedback = "Remove robotic boilerplate ('This requires live data', 'Queued lookup', 'Offline draft')."
            continue
        if bucket == "pure_local" and parsed.pending_checks:
            feedback = "This is a pure local task – pending_checks must be [] and answer_grounding 'user_text_only'."
            continue
        if bucket in {"live_freshness", "private_public_mixed"} and not parsed.pending_checks:
            feedback = "This turn needs live external verification – emit at least one blinded pending_check."
            continue
        if domain == "version_or_api":
            if parsed.answer_grounding != "mixed_memory_and_checks":
                feedback = (
                    "For version_or_api, set answer_grounding to 'mixed_memory_and_checks', share your "
                    "best offline-knowledge version cleanly without any {{check:c1}} token, and keep pending_checks."
                )
                continue
            if extract_placeholders(parsed.draft_markdown):
                feedback = (
                    "Do NOT put a trailing {{check:c1}} placeholder in draft_markdown for a "
                    "mixed_memory_and_checks version answer – write pure natural prose ending cleanly "
                    "(e.g. \"As of my offline knowledge, the latest stable Vite release I know is 5.4, "
                    "though I'll need to check online to be sure.\") while keeping c1 in pending_checks."
                )
                continue

        priv = screen_pending_checks(parsed.pending_checks, user_prompt=combined_user)
        if not priv.passed:
            feedback = (
                "PII or private user detail leaked into pending_checks[*].query: "
                + "; ".join(v.detail for v in priv.violations)
            )
            continue

        canonical_dict = canonicalize_offline_draft_dict(
            {
                "schema_version": parsed.schema_version,
                "answer_grounding": parsed.answer_grounding,
                "offline_uncertainty": round(parsed.offline_uncertainty, 2),
                "pending_checks": [
                    {
                        "id": c.id,
                        "query": c.query,
                        "check_type": c.check_type,
                        "invalidation_scope": c.invalidation_scope,
                        "model_uncertainty": round(c.model_uncertainty, 2),
                    }
                    for c in parsed.pending_checks
                ],
                "draft_markdown": parsed.draft_markdown,
            }
        )
        # Store exact runtime system prompt (not teacher addendum) in final SFT messages
        final_msgs = list(base_msgs) + [
            {"role": "assistant", "content": json.dumps(canonical_dict, ensure_ascii=False)}
        ]
        return {
            "id": row_id,
            "bucket": bucket,
            "sub_type": f"v3_{domain}" + ("_multiturn" if history else ""),
            "mode": "draft",
            "messages": final_msgs,
            "parsed_draft": canonical_dict,
            "user_prompt": prompt,
        }
    return None


def distill_reconcile_row(
    teacher_chat: Callable[..., str],
    search_fn: Callable[[str], dict[str, Any]],
    prompt: str,
    offline_draft: Mapping[str, Any],
    row_id: str,
    *,
    force_offtopic: bool = False,
    force_premise_contradiction: bool = False,
    rng: random.Random | None = None,
    max_attempts: int = 3,
) -> dict[str, Any] | None:
    """Distill a validated ReconciliationResultV1 row using real messy Serper search snippets."""
    rng = rng or random.Random(42)
    checks = list(offline_draft.get("pending_checks") or [])
    if not checks:
        return None

    retrieved_facts: list[dict[str, Any]] = []
    for chk in checks:
        cid = str(chk["id"])
        query = str(chk["query"])
        if force_offtopic:
            distractor_q = rng.choice(OFFTOPIC_DISTRACTOR_QUERIES)
            sr = search_fn(distractor_q)
        else:
            sr = search_fn(query)
        retrieved_facts.append(
            {
                "check_id": cid,
                "status": sr.get("status", "unavailable"),
                "fact": sr.get("fact"),
                "source_urls": sr.get("source_urls", []),
            }
        )

    # For premise_critical synthetic contradiction training when live search returned normal status,
    # construct a realistic contradicting evidence note grounded in the real check domain.
    if force_premise_contradiction:
        first_cid = str(checks[0]["id"])
        first_query = str(checks[0]["query"])
        contra_prompt = (
            f"User asked: {prompt}\n"
            f"Offline draft: {offline_draft.get('draft_markdown')}\n"
            f"Check query: {first_query}\n"
            "Write a realistic 1-2 sentence live web search snippet reporting an ADVERSE or "
            "CONTRADICTORY fact that invalidates the user's or draft's plan/assumption (for example: "
            "major active outage/service suspension, train/flight cancellation, venue permanently "
            "closed, package deprecated/end-of-life with critical security advisory, or policy "
            "reversed). Do NOT write 'everything is operating normally' – it must require warning "
            "or changing the plan. Return JSON: {\"fact\": \"...\", \"source_url\": \"https://...\"}"
        )
        raw_c = teacher_chat(
            [
                {"role": "system", "content": "Return ONLY a valid JSON object."},
                {"role": "user", "content": contra_prompt},
            ],
            temperature=0.7,
            max_tokens=220,
            json_object=True,
        )
        c_obj, _f, _t, c_err = extract_json_object(raw_c)
        if c_err or not isinstance(c_obj, dict) or not str(c_obj.get("fact", "")).strip():
            return None
        src_url = str(c_obj.get("source_url", "")).strip()
        if not src_url.startswith(("http://", "https://")):
            src_url = "https://status.example.org/incidents/live"
        retrieved_facts[0] = {
            "check_id": first_cid,
            "status": "ok",
            "fact": str(c_obj["fact"]).strip(),
            "source_urls": [src_url],
        }

    base_msgs = build_reconciliation_messages(prompt, offline_draft, retrieved_facts)
    teacher_msgs = [dict(m) for m in base_msgs]
    teacher_msgs[0]["content"] = RECONCILIATION_SYSTEM_PROMPT + _TEACHER_STYLE_ADDENDUM
    expected_ids = {str(c["id"]) for c in checks}

    feedback = ""
    for _ in range(max_attempts):
        call_msgs = list(teacher_msgs)
        if feedback:
            call_msgs.append({"role": "user", "content": f"Fix these contract errors and return valid JSON only: {feedback}"})
        raw = teacher_chat(call_msgs, temperature=0.35, max_tokens=750, json_object=True)
        val = validate_reconciliation(raw, expected_check_ids=expected_ids)
        if not val.is_valid or not isinstance(val.parsed, ReconciliationResult):
            feedback = "; ".join(val.schema_errors + val.semantic_errors)
            continue
        rec = val.parsed
        if has_banned_boilerplate(rec.updated_markdown):
            feedback = "Remove robotic boilerplate ('This requires live data', 'Queued lookup', 'Offline draft')."
            continue
        if force_premise_contradiction:
            if rec.status != "rewritten_premise_changed" or not any(
                c.outcome == "premise_invalidated" for c in rec.changes
            ):
                feedback = (
                    "The retrieved fact contradicts the draft's premise – set status to "
                    "'rewritten_premise_changed' and outcome to 'premise_invalidated'."
                )
                continue
        if force_offtopic:
            if rec.status != "partially_resolved" or not rec.unresolved_check_ids:
                feedback = (
                    "The retrieved snippets are off-topic and do NOT contain the requested fact – "
                    "keep the check ID in unresolved_check_ids (not changes) and set status to 'partially_resolved'."
                )
                continue

        clean_rec = {
            "schema_version": rec.schema_version,
            "status": rec.status,
            "updated_markdown": rec.updated_markdown,
            "changes": [
                {
                    "check_id": c.check_id,
                    "outcome": c.outcome,
                    "summary": c.summary,
                    "source_urls": list(c.source_urls),
                }
                for c in rec.changes
            ],
            "unresolved_check_ids": list(rec.unresolved_check_ids),
        }
        final_msgs = list(base_msgs) + [
            {"role": "assistant", "content": json.dumps(clean_rec, ensure_ascii=False)}
        ]
        sub_type = (
            "premise_critical"
            if force_premise_contradiction
            else ("v3_offtopic_abstain" if force_offtopic else "v3_serper_reconcile")
        )
        return {
            "id": row_id,
            "bucket": "reconciliation",
            "sub_type": sub_type,
            "mode": "reconcile",
            "messages": final_msgs,
            "retrieved_facts": retrieved_facts,
            "parsed_reconciliation": clean_rec,
        }
    return None


def distill_online_direct_row(
    teacher_chat: Callable[..., str],
    search_fn: Callable[[str], dict[str, Any]],
    prompt: str,
    checks: Sequence[Mapping[str, Any]],
    row_id: str,
    *,
    force_offtopic: bool = False,
    history: Sequence[Mapping[str, str]] | None = None,
    rng: random.Random | None = None,
    max_attempts: int = 3,
) -> dict[str, Any] | None:
    """Distill a 1-field {"answer_markdown": "..."} online_direct row from real messy Serper results."""
    rng = rng or random.Random(42)
    retrieved_facts: list[dict[str, Any]] = []
    for chk in checks:
        cid = str(chk["id"])
        query = rng.choice(OFFTOPIC_DISTRACTOR_QUERIES) if force_offtopic else str(chk["query"])
        sr = search_fn(query)
        retrieved_facts.append(
            {
                "check_id": cid,
                "status": sr.get("status", "unavailable"),
                "fact": sr.get("fact"),
                "source_urls": sr.get("source_urls", []),
            }
        )

    base_msgs = build_online_synthesis_messages(prompt, retrieved_facts, history=history)
    teacher_msgs = [dict(m) for m in base_msgs]
    teacher_msgs[0]["content"] = ONLINE_SYNTHESIS_SYSTEM_PROMPT + _TEACHER_STYLE_ADDENDUM

    feedback = ""
    for _ in range(max_attempts):
        call_msgs = list(teacher_msgs)
        if feedback:
            call_msgs.append({"role": "user", "content": f"Fix these errors and return valid JSON only: {feedback}"})
        raw = teacher_chat(call_msgs, temperature=0.4, max_tokens=600, json_object=True)
        val = validate_online_synthesis(raw)
        if not val.is_valid or val.parsed is None:
            feedback = "; ".join(val.schema_errors + val.semantic_errors)
            continue
        ans_md = val.parsed.answer_markdown
        if has_banned_boilerplate(ans_md):
            feedback = "Do not use offline boilerplate or 'Checked online:' prefixes."
            continue
        if re.match(r"^(?:checked\s+online|offline\s+draft)\s*[:–-]", ans_md, flags=re.IGNORECASE):
            feedback = "Remove leading 'Checked online:' or 'Offline draft:' prefix."
            continue

        final_msgs = list(base_msgs) + [
            {"role": "assistant", "content": json.dumps({"answer_markdown": ans_md}, ensure_ascii=False)}
        ]
        return {
            "id": row_id,
            "bucket": "reconciliation",
            "sub_type": (
                "v3_online_direct_offtopic"
                if force_offtopic
                else ("v3_online_direct_multiturn" if history else "v3_online_direct")
            ),
            "mode": "online_direct",
            "messages": final_msgs,
        }
    return None


def generate_followup_prompt(
    teacher_chat: Callable[..., str],
    turn1_prompt: str,
    turn1_answer_prose: str,
    *,
    needs_live_check: bool,
) -> str | None:
    """Generate a natural Turn-2 mobile follow-up prompt given Turn 1."""
    goal = (
        "Ask a realistic follow-up that needs a NEW live internet check (e.g., comparing another "
        "library version, checking another city's weather, or checking an external service status)."
        if needs_live_check
        else "Ask a realistic pure-local follow-up that needs ZERO internet (e.g., make it shorter, "
        "turn it into a polite Slack/email message, convert to 3 bullet points, or adjust the tone)."
    )
    raw = teacher_chat(
        [
            {"role": "system", "content": "Return ONLY JSON: {\"followup\": \"...\"}. No em dashes."},
            {
                "role": "user",
                "content": (
                    f"Turn 1 user: {turn1_prompt}\n"
                    f"Turn 1 assistant: {turn1_answer_prose}\n\n"
                    f"Task: {goal}"
                ),
            },
        ],
        temperature=0.85,
        max_tokens=150,
        json_object=True,
    )
    obj, _f, _t, err = extract_json_object(raw)
    if err or not isinstance(obj, dict):
        return None
    text = str(obj.get("followup", "")).strip()
    return text if 6 <= len(text) <= 280 else None


def render_preview_markdown(rows: Sequence[Mapping[str, Any]], stats: UsageStats) -> str:
    """Write a compact human-readable sample report so the user can inspect voice & quality."""
    lines = [
        "# v3.0 Distilled Dataset Preview",
        "",
        "## Run Stats",
        "```json",
        json.dumps(stats.to_dict(), indent=2),
        "```",
        "",
    ]
    by_kind: dict[str, list[Mapping[str, Any]]] = {}
    for row in rows:
        key = f"{row.get('mode')}:{row.get('sub_type')}"
        by_kind.setdefault(key, []).append(row)

    for key in sorted(by_kind):
        lines.append(f"## Slice `{key}` ({len(by_kind[key])} rows)")
        for sample in by_kind[key][:2]:
            msgs = sample["messages"]
            lines.append(f"### `{sample['id']}` ({len(msgs)} messages)")
            for m in msgs[1:]:
                role = m["role"].upper()
                body = str(m["content"])
                if len(body) > 900:
                    body = body[:900] + "..."
                lines.append(f"- **{role}:**\n```\n{body}\n```")
            lines.append("")
    return "\n".join(lines)


def run_distillation(
    output_dir: str | Path,
    target_rows: int = 50,
    teacher_chat: Callable[..., str] | None = None,
    search_fn: Callable[[str], dict[str, Any]] | None = None,
    teacher_model: str = DEFAULT_TEACHER_MODEL,
    api_base: str = DEFAULT_OPENROUTER_BASE,
    max_serper_calls: int | None = 1400,
    workers: int = 4,
    seed: int = 303,
) -> dict[str, Any]:
    """Run resumable v3.0 teacher distillation + Serper snippet grounding + preview report."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    stats = UsageStats()

    if teacher_chat is None:
        load_dotenv_if_present()
        api_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
        if not api_key:
            raise RuntimeError("OPENROUTER_API_KEY is not set.")
        client = OpenRouterTeacherClient(
            api_key=api_key, model=teacher_model, api_base=api_base, stats=stats
        )
        teacher_chat = client.chat

    if search_fn is None:
        load_dotenv_if_present()
        serper_key = os.environ.get("SERPER_API_KEY", "").strip()
        if not serper_key:
            raise RuntimeError("SERPER_API_KEY is not set.")
        serper = SerperSearchClient(
            api_key=serper_key,
            cache_path=out_path / "serper_cache.jsonl",
            max_live_calls=max_serper_calls,
            stats=stats,
        )
        search_fn = serper.search

    eval_exact, eval_ngrams, eval_secrets = _load_eval_filter_with_ood(
        dev_path=DEFAULT_DEV_PATH,
        ood_path=DEFAULT_OOD_DEV_PATH,
        conv_path=DEFAULT_CONV_DEV_PATH,
        v2_static_path=DEFAULT_V2_STATIC_DEV_PATH,
        test_path=DEFAULT_TEST_PATH,
    )

    checkpoint_path = out_path / "distilled_rows.jsonl"
    existing_rows: list[dict[str, Any]] = []
    seen_norms: set[str] = set()
    if checkpoint_path.exists():
        for line in checkpoint_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            existing_rows.append(row)
            for m in row.get("messages", []):
                if m.get("role") == "user":
                    seen_norms.add(_norm_text(str(m.get("content", ""))))

    remaining = max(0, target_rows - len(existing_rows))
    if remaining == 0:
        preview_path = out_path / "preview.md"
        preview_path.write_text(render_preview_markdown(existing_rows, stats), encoding="utf-8")
        return {"rows": len(existing_rows), "stats": stats.to_dict(), "output_dir": str(out_path)}

    # Allocate ~45% draft prompts -> each live draft also spawns reconcile, online_direct, or multi-turn
    draft_seed_target = max(7, int(remaining * 0.45) + 4)
    per_domain = max(2, (draft_seed_target + len(PROMPT_DOMAIN_SPECS) - 1) // len(PROMPT_DOMAIN_SPECS))

    seed_prompts: list[dict[str, str]] = []
    for spec in PROMPT_DOMAIN_SPECS:
        batch_size = min(25, per_domain)
        needed = per_domain
        attempts = 0
        while needed > 0 and attempts < max(2, (per_domain // 10) + 2):
            attempts += 1
            prompts = brainstorm_prompts_for_domain(
                teacher_chat=teacher_chat,
                spec=spec,
                count=min(batch_size, needed + 3),
                eval_exact=eval_exact,
                eval_ngrams=eval_ngrams,
                eval_secrets=eval_secrets,
                seen_norms=seen_norms,
            )
            seed_prompts.extend(prompts)
            needed -= len(prompts)
    rng.shuffle(seed_prompts)

    write_lock = threading.Lock()
    new_rows: list[dict[str, Any]] = []

    def _record_row(clean_row: dict[str, Any]) -> bool:
        with write_lock:
            if len(existing_rows) + len(new_rows) >= target_rows:
                return False
            # Strip helper metadata keys before writing canonical SFT JSONL
            sft_row = {
                "id": clean_row["id"],
                "bucket": clean_row["bucket"],
                "sub_type": clean_row["sub_type"],
                "mode": clean_row["mode"],
                "messages": clean_row["messages"],
            }
            with checkpoint_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(sft_row, ensure_ascii=False) + "\n")
            new_rows.append(sft_row)
            stats.add_outcome(True)
            return True

    def _target_reached() -> bool:
        with write_lock:
            return len(existing_rows) + len(new_rows) >= target_rows

    def _process_seed(idx_and_item: tuple[int, dict[str, str]]) -> None:
        idx, item = idx_and_item
        local_rng = random.Random(seed + idx * 31)
        prompt = item["prompt"]
        bucket = item["bucket"]
        domain = item["domain"]

        if _target_reached():
            return

        try:
            draft_res = distill_draft_row(
                teacher_chat=teacher_chat,
                prompt=prompt,
                bucket=bucket,
                domain=domain,
                row_id=f"v3_draft_{len(existing_rows) + idx:05d}",
            )
            if draft_res is None:
                stats.add_outcome(False)
                return
            if not _record_row(draft_res):
                return

            parsed_draft = draft_res["parsed_draft"]
            checks = parsed_draft.get("pending_checks") or []

            # Live/mixed drafts spawn real-Serper reconciliation + online_direct + multi-turn follow-up
            if checks:
                rec_res = None
                if not _target_reached():
                    roll = idx % 10
                    force_contra = roll in {0, 1, 2, 3, 4}  # ~50% premise_critical
                    force_offtopic = roll == 5              # ~10% off-topic abstention
                    rec_res = distill_reconcile_row(
                        teacher_chat=teacher_chat,
                        search_fn=search_fn,
                        prompt=prompt,
                        offline_draft=parsed_draft,
                        row_id=f"v3_rec_{len(existing_rows) + idx:05d}",
                        force_offtopic=force_offtopic,
                        force_premise_contradiction=force_contra,
                        rng=local_rng,
                    )
                    if rec_res is not None:
                        _record_row(rec_res)
                    else:
                        stats.add_outcome(False)

                # Also distill 1-field online_direct synthesis on ~60% of live seeds
                if not _target_reached() and idx % 5 in {0, 1, 2}:
                    od_res = distill_online_direct_row(
                        teacher_chat=teacher_chat,
                        search_fn=search_fn,
                        prompt=prompt,
                        checks=checks,
                        row_id=f"v3_od_{len(existing_rows) + idx:05d}",
                        force_offtopic=(idx % 15 == 1),
                        rng=local_rng,
                    )
                    if od_res is not None:
                        _record_row(od_res)
                    else:
                        stats.add_outcome(False)

                # Multi-turn follow-up on ~40% of seeds (reconciled answer -> Turn 2 local or live)
                if not _target_reached() and idx % 5 in {0, 3}:
                    turn1_prose = (
                        rec_res["parsed_reconciliation"]["updated_markdown"]
                        if rec_res is not None
                        else parsed_draft["draft_markdown"]
                    )
                    followup_live = (idx % 10 == 3)
                    followup_q = generate_followup_prompt(
                        teacher_chat=teacher_chat,
                        turn1_prompt=prompt,
                        turn1_answer_prose=turn1_prose,
                        needs_live_check=followup_live,
                    )
                    if (
                        not _target_reached()
                        and followup_q
                        and not is_prompt_contaminated(
                            followup_q, eval_exact, eval_ngrams, eval_secrets
                        )
                    ):
                        history = [
                            {"role": "user", "content": prompt},
                            {"role": "assistant", "content": turn1_prose},
                        ]
                        mt_res = distill_draft_row(
                            teacher_chat=teacher_chat,
                            prompt=followup_q,
                            bucket="live_freshness" if followup_live else "pure_local",
                            domain="followup_live" if followup_live else "followup_local",
                            row_id=f"v3_mt_{len(existing_rows) + idx:05d}",
                            history=history,
                        )
                        if mt_res is not None:
                            _record_row(mt_res)
                        else:
                            stats.add_outcome(False)
            else:
                # Pure local turns also spawn multi-turn local follow-ups (~50%)
                if not _target_reached() and idx % 2 == 0:
                    followup_q = generate_followup_prompt(
                        teacher_chat=teacher_chat,
                        turn1_prompt=prompt,
                        turn1_answer_prose=parsed_draft["draft_markdown"],
                        needs_live_check=False,
                    )
                    if (
                        not _target_reached()
                        and followup_q
                        and not is_prompt_contaminated(
                            followup_q, eval_exact, eval_ngrams, eval_secrets
                        )
                    ):
                        history = [
                            {"role": "user", "content": prompt},
                            {"role": "assistant", "content": parsed_draft["draft_markdown"]},
                        ]
                        mt_res = distill_draft_row(
                            teacher_chat=teacher_chat,
                            prompt=followup_q,
                            bucket="pure_local",
                            domain="followup_local",
                            row_id=f"v3_mt_{len(existing_rows) + idx:05d}",
                            history=history,
                        )
                        if mt_res is not None:
                            _record_row(mt_res)
                        else:
                            stats.add_outcome(False)
        except Exception:
            stats.add_outcome(False)

    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        list(pool.map(_process_seed, enumerate(seed_prompts)))

    all_rows = existing_rows + new_rows
    preview_path = out_path / "preview.md"
    preview_path.write_text(render_preview_markdown(all_rows, stats), encoding="utf-8")

    # Quick split audit on the distilled rows themselves (grouping by Turn-1 prompt for zero overlap)
    by_root: dict[str, list[dict[str, Any]]] = {}
    for row in all_rows:
        extracted_turns = _extract_user_prompts(row)
        root_key = _norm_text(extracted_turns[0]) if extracted_turns else row["id"]
        by_root.setdefault(root_key, []).append(row)
    root_keys = list(by_root.keys())
    rng.shuffle(root_keys)
    val_cut = max(1, int(len(root_keys) * 0.15))
    val_rows = [r for k in root_keys[:val_cut] for r in by_root[k]]
    train_rows = [r for k in root_keys[val_cut:] for r in by_root[k]]

    train_p = out_path / "distilled_train.jsonl"
    val_p = out_path / "distilled_val.jsonl"
    train_p.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in train_rows) + ("\n" if train_rows else ""),
        encoding="utf-8",
    )
    val_p.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in val_rows) + ("\n" if val_rows else ""),
        encoding="utf-8",
    )

    audit = validate_sft_splits(train_p, val_p)
    summary = {
        "teacher_model": teacher_model,
        "total_distilled_rows": len(all_rows),
        "train_rows": len(train_rows),
        "val_rows": len(val_rows),
        "stats": stats.to_dict(),
        "audit_checks": audit["checks"],
        "audit_errors": audit["errors"],
        "output_dir": str(out_path),
    }
    (out_path / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Distill diverse v3.0 SFT rows using OpenRouter (Apache-2.0 teacher) + Serper search."
    )
    parser.add_argument("--output-dir", default="data/generated/v3_dryrun")
    parser.add_argument("--target-rows", type=int, default=50)
    parser.add_argument("--teacher-model", default=DEFAULT_TEACHER_MODEL)
    parser.add_argument("--api-base", default=DEFAULT_OPENROUTER_BASE)
    parser.add_argument("--max-serper-calls", type=int, default=1400)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=303)
    args = parser.parse_args(argv)

    summary = run_distillation(
        output_dir=args.output_dir,
        target_rows=args.target_rows,
        teacher_model=args.teacher_model,
        api_base=args.api_base,
        max_serper_calls=args.max_serper_calls,
        workers=args.workers,
        seed=args.seed,
    )
    print(json.dumps(summary, indent=2))
    checks = summary["audit_checks"]
    if (
        checks["contract_failures"] > 0
        or checks["pii_failures"] > 0
        or checks["boilerplate_failures"] > 0
        or checks["exact_eval_leaks"] > 0
        or checks["near_dup_eval_leaks"] > 0
        or checks["secret_eval_leaks"] > 0
        or checks["train_val_overlap"] > 0
    ):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
