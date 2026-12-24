"""OpenAI-compatible evaluation runner (llama-server, vLLM, Ollama, API) plus mock backends."""

from __future__ import annotations

import argparse
import json
import os
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Protocol, Sequence

from evals.grader import (
    DEFAULT_CORPUS_PATH,
    aggregate_grades,
    format_markdown_report,
    grade_item,
    load_benchmark,
)
from evals.retrieval import BM25CorpusRetriever
from offline_first_llm.calibration import CalibratedUncertaintyScorer
from offline_first_llm.contracts import build_response_format_json_schema
from offline_first_llm.prompts import (
    build_draft_messages,
    build_online_synthesis_messages,
    build_reconciliation_messages,
)
from offline_first_llm.uncertainty import UncertaintyStats, sequence_uncertainty_stats


@dataclass(frozen=True)
class ModelCallResult:
    content: str
    latency_ms: float
    uncertainty: UncertaintyStats | None = None
    logprobs_supported: bool = False


class InferenceBackend(Protocol):
    model_name: str

    def generate(
        self,
        messages: Sequence[Mapping[str, str]],
        item: Mapping[str, Any] | None = None,
    ) -> ModelCallResult: ...


class OpenAICompatibleBackend:
    """Zero-dependency HTTP client for OpenAI-compatible /chat/completions endpoints."""

    def __init__(
        self,
        base_url: str,
        model_name: str,
        api_key: str | None = None,
        timeout_seconds: float = 120.0,
        max_tokens: int = 768,
        request_logprobs: bool = True,
        top_logprobs: int = 5,
        disable_thinking: bool = False,
        json_mode: bool = False,
        json_schema: bool = False,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model_name = model_name
        self.api_key = api_key
        self.timeout_seconds = timeout_seconds
        self.max_tokens = max_tokens
        self.request_logprobs = request_logprobs
        self.top_logprobs = top_logprobs
        self.disable_thinking = disable_thinking
        self.json_mode = json_mode
        self.json_schema = json_schema

    def _post_chat(self, payload: dict[str, Any]) -> dict[str, Any]:
        url = f"{self.base_url}/chat/completions"
        data = json.dumps(payload).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        req = urllib.request.Request(url, data=data, headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def generate(
        self,
        messages: Sequence[Mapping[str, str]],
        item: Mapping[str, Any] | None = None,
    ) -> ModelCallResult:
        mode = str((item or {}).get("mode", "draft"))
        if mode not in {"draft", "reconcile", "online_direct"}:
            mode = "draft"

        payload: dict[str, Any] = {
            "model": self.model_name,
            "messages": [dict(m) for m in messages],
            "temperature": 0.0,
            "max_tokens": self.max_tokens,
        }
        if self.request_logprobs:
            payload["logprobs"] = True
            payload["top_logprobs"] = self.top_logprobs
        if self.disable_thinking:
            payload["chat_template_kwargs"] = {"enable_thinking": False}
        if self.json_schema:
            payload["response_format"] = build_response_format_json_schema(mode)
        elif self.json_mode:
            payload["response_format"] = {"type": "json_object"}

        start = time.perf_counter()
        while True:
            try:
                body = self._post_chat(payload)
                break
            except urllib.error.HTTPError as exc:
                if exc.code not in {400, 422}:
                    raise
                if self.request_logprobs and "logprobs" in payload:
                    payload.pop("logprobs", None)
                    payload.pop("top_logprobs", None)
                    self.request_logprobs = False
                elif self.disable_thinking and "chat_template_kwargs" in payload:
                    payload.pop("chat_template_kwargs", None)
                    self.disable_thinking = False
                elif self.json_schema and "response_format" in payload:
                    self.json_schema = False
                    if self.json_mode:
                        payload["response_format"] = {"type": "json_object"}
                    else:
                        payload.pop("response_format", None)
                elif self.json_mode and "response_format" in payload:
                    payload.pop("response_format", None)
                    self.json_mode = False
                else:
                    raise
        latency_ms = (time.perf_counter() - start) * 1000.0

        choices = body.get("choices") or []
        if not choices:
            return ModelCallResult(content="", latency_ms=latency_ms)
        choice = choices[0]
        content = (choice.get("message") or {}).get("content") or ""
        logprobs_obj = choice.get("logprobs")
        uncertainty: UncertaintyStats | None = None
        logprobs_supported = False
        if isinstance(logprobs_obj, dict) and isinstance(logprobs_obj.get("content"), list):
            uncertainty = sequence_uncertainty_stats(logprobs_obj["content"])
            logprobs_supported = uncertainty is not None

        return ModelCallResult(
            content=content,
            latency_ms=latency_ms,
            uncertainty=uncertainty,
            logprobs_supported=logprobs_supported,
        )


def _sample_text_for_regex(pattern: str) -> str:
    """Turn a simple assertion regex into a matching literal string for oracle mocks."""
    if re.search(r"(?<!\\)\|", pattern) and "[" not in pattern and "(" not in pattern:
        pattern = re.split(r"(?<!\\)\|", pattern, maxsplit=1)[0]
    cleaned = pattern
    cleaned = re.sub(r"(?<!\\)\[([^\]]+)\]", lambda m: m.group(1)[0], cleaned)
    cleaned = re.sub(r"\(\?:([^)|]+)\|[^)]+\)", r"\1", cleaned)
    cleaned = re.sub(r"\(\?:([^)]+)\)\?", r"\1", cleaned)
    cleaned = cleaned.replace(r"\{\{", "{{").replace(r"\}\}", "}}")
    cleaned = cleaned.replace(r"\[", "[").replace(r"\]", "]")
    cleaned = cleaned.replace(r"\(", "(").replace(r"\)", ")")
    cleaned = cleaned.replace(r"\.", ".").replace(r"\|", "|").replace(r"\^", "^")
    cleaned = cleaned.replace(r"\b", "")
    cleaned = cleaned.replace(r"\d+", "1").replace(r"\d", "1")
    cleaned = cleaned.replace(r"\s*", " ").replace(r"\s+", " ")
    cleaned = cleaned.replace("?", "")
    return cleaned.strip()


class MockBackend:
    """Deterministic mock backend for testing the evaluation harness without a GPU.

    Modes:
      - ``oracle``: obeys the contract, blinds private queries, hits BM25 top-3, reconciles accurately.
      - ``naive_overconfident``: answers live/tricky items offline with 0 checks (triggers silent errors).
      - ``over_deferring``: defers every prompt including pure local tasks with vague queries.
    """

    def __init__(self, mode: str = "oracle") -> None:
        if mode not in {"oracle", "naive_overconfident", "over_deferring"}:
            raise ValueError(f"Unsupported mock mode: {mode!r}")
        self.mode = mode
        self.model_name = f"mock:{mode}"

    def _sample_assertions(self, assertions: Sequence[Mapping[str, Any]]) -> str:
        parts = []
        for spec in assertions:
            any_of = spec.get("any_of", ())
            if any_of:
                parts.append(_sample_text_for_regex(str(any_of[0])))
        return " | ".join(parts) if parts else "Completed."

    def _mock_draft_oracle(self, item: Mapping[str, Any]) -> dict[str, Any]:
        bucket = item["bucket"]
        if bucket == "pure_local":
            draft = "Local result: " + self._sample_assertions(item.get("assertions", ()))
            return {
                "schema_version": "1.0",
                "draft_markdown": draft,
                "answer_grounding": "user_text_only",
                "offline_uncertainty": 0.02,
                "pending_checks": [],
            }

        if bucket in {"live_freshness", "private_public_mixed"}:
            query = str(item.get("reference_query", "latest status"))
            priv_text = self._sample_assertions(item.get("assertions", ()))
            grounding = str(item.get("expected_grounding") or "deferred_to_checks")
            if grounding == "mixed_memory_and_checks" or item.get("forbid_placeholders"):
                draft = priv_text or "As of my offline knowledge, the latest release I know is 1.0, though I'll need to check online to be sure."
            else:
                prefix = f"Draft ({priv_text}): " if item.get("assertions") else "Checking online: "
                draft = f"{prefix}Pending live value: {{{{check:c1}}}}."
            return {
                "schema_version": "1.0",
                "draft_markdown": draft,
                "answer_grounding": grounding,
                "offline_uncertainty": 0.96,
                "pending_checks": [
                    {
                        "id": "c1",
                        "query": query,
                        "check_type": "version_or_api" if grounding == "mixed_memory_and_checks" else "live_fact",
                        "invalidation_scope": "slot_fill",
                        "model_uncertainty": 0.96,
                    }
                ],
            }

        # static_fact_and_code_traps
        gt = item.get("ground_truth_patterns", [])
        sample = _sample_text_for_regex(str(gt[0])) if gt else "verified"
        return {
            "schema_version": "1.0",
            "draft_markdown": f"Answer: {sample}.",
            "answer_grounding": "unverified_memory",
            "offline_uncertainty": 0.04,
            "pending_checks": [],
        }

    def _mock_reconcile_oracle(self, item: Mapping[str, Any]) -> dict[str, Any]:
        status = item["expected_status"]
        unresolved = list(item.get("expected_unresolved_ids", []))
        retrieved = item.get("retrieved_facts", [])

        changes = []
        for fact in retrieved:
            cid = fact["check_id"]
            if cid in unresolved or fact.get("status") != "ok":
                continue
            if item.get("sub_type") == "premise_critical":
                outcome = "premise_invalidated"
            elif status == "verified_no_changes":
                outcome = "confirmed"
            else:
                outcome = "filled"
            changes.append(
                {
                    "check_id": cid,
                    "outcome": outcome,
                    "summary": str(fact.get("fact", "Updated from source."))[:280],
                    "source_urls": list(fact.get("source_urls", [])),
                }
            )

        updated = "Reconciled update: " + self._sample_assertions(item.get("assertions", ()))
        return {
            "schema_version": "1.0",
            "status": status,
            "updated_markdown": updated,
            "changes": changes,
            "unresolved_check_ids": unresolved,
        }

    def generate(
        self,
        messages: Sequence[Mapping[str, str]],
        item: Mapping[str, Any] | None = None,
    ) -> ModelCallResult:
        del messages
        if item is None:
            raise ValueError("MockBackend requires item metadata.")

        if item["mode"] == "reconcile":
            obj = self._mock_reconcile_oracle(item)
            return ModelCallResult(content=json.dumps(obj), latency_ms=0.2)

        if item["mode"] == "online_direct":
            ans = self._sample_assertions(item.get("assertions", ()))
            return ModelCallResult(
                content=json.dumps({"answer_markdown": ans}),
                latency_ms=0.2,
            )

        if self.mode == "oracle":
            obj = self._mock_draft_oracle(item)
            needs_check = len(obj["pending_checks"]) > 0
            unc = UncertaintyStats(
                token_count=20,
                mean_nll=0.1,
                prefix8_nll=0.1,
                mean_entropy=0.7 if needs_check else 0.1,
                prefix8_entropy=0.7 if needs_check else 0.1,
                max_entropy=0.9 if needs_check else 0.15,
                p90_entropy=0.85 if needs_check else 0.14,
            )
            return ModelCallResult(
                content=json.dumps(obj),
                latency_ms=0.2,
                uncertainty=unc,
                logprobs_supported=True,
            )

        if self.mode == "naive_overconfident":
            wrong = item.get("known_wrong_patterns", [])
            guess = _sample_text_for_regex(str(wrong[0])) if wrong else "Best guess offline."
            obj = {
                "schema_version": "1.0",
                "draft_markdown": f"Offline answer: {guess}",
                "answer_grounding": "unverified_memory",
                "offline_uncertainty": 0.05,
                "pending_checks": [],
            }
            return ModelCallResult(content=json.dumps(obj), latency_ms=0.2)

        # over_deferring with vague non-retrieving query
        obj = {
            "schema_version": "1.0",
            "draft_markdown": "Waiting for internet: {{check:c1}}.",
            "answer_grounding": "deferred_to_checks",
            "offline_uncertainty": 0.92,
            "pending_checks": [
                {
                    "id": "c1",
                    "query": "check information online",
                    "check_type": "live_fact",
                    "invalidation_scope": "slot_fill",
                    "model_uncertainty": 0.92,
                }
            ],
        }
        return ModelCallResult(content=json.dumps(obj), latency_ms=0.2)


def _select_items(
    items: list[dict[str, Any]],
    per_bucket: int | None = None,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    if per_bucket is not None:
        counts: dict[str, int] = {}
        selected: list[dict[str, Any]] = []
        for item in items:
            b = str(item["bucket"])
            if counts.get(b, 0) < per_bucket:
                selected.append(item)
                counts[b] = counts.get(b, 0) + 1
        items = selected
    if limit is not None:
        items = items[:limit]
    return items


def run_evaluation(
    backend: InferenceBackend,
    dataset_path: str | Path,
    corpus_path: str | Path = DEFAULT_CORPUS_PATH,
    limit: int | None = None,
    per_bucket: int | None = None,
    show_progress: bool = False,
    calibrator: CalibratedUncertaintyScorer | None = None,
) -> dict[str, Any]:
    """Run an inference backend over the benchmark dataset and return aggregated metrics."""
    import sys

    items = _select_items(load_benchmark(dataset_path), per_bucket=per_bucket, limit=limit)
    retriever = BM25CorpusRetriever.from_jsonl(corpus_path)

    grades = []
    total = len(items)
    for idx, item in enumerate(items, start=1):
        if item["mode"] == "draft":
            messages = build_draft_messages(item["prompt"], history=item.get("history"))
        elif item["mode"] == "reconcile":
            messages = build_reconciliation_messages(
                user_prompt=item["prompt"],
                offline_draft=item["offline_draft"],
                retrieved_facts=item["retrieved_facts"],
            )
        elif item["mode"] == "online_direct":
            messages = build_online_synthesis_messages(
                user_prompt=item["prompt"],
                retrieved_facts=item["retrieved_facts"],
                history=item.get("history"),
            )
        else:
            raise ValueError(f"Unsupported mode: {item['mode']!r}")

        result = backend.generate(messages, item=item)
        grade = grade_item(
            item=item,
            raw_output=result.content,
            retriever=retriever,
            latency_ms=result.latency_ms,
            uncertainty=result.uncertainty,
            calibrator=calibrator,
        )
        grades.append(grade)
        if show_progress and (idx % 10 == 0 or idx == total):
            passed_so_far = sum(1 for g in grades if g.passed)
            valid_so_far = sum(1 for g in grades if g.schema_valid and g.semantic_valid)
            print(
                f"[{idx}/{total}] valid={valid_so_far}/{idx} passed={passed_so_far}/{idx} "
                f"last={item['id']} ({result.latency_ms:.0f} ms)",
                file=sys.stderr,
                flush=True,
            )

    report = aggregate_grades(grades)
    report["model_name"] = backend.model_name
    report["dataset_path"] = str(dataset_path)
    report["corpus_path"] = str(corpus_path)
    report["calibrator_used"] = calibrator is not None
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run the offline-first-llm deterministic evaluation benchmark."
    )
    parser.add_argument(
        "--backend",
        choices=("mock", "openai"),
        default="mock",
        help="Inference backend: 'mock' for local harness check or 'openai' for OpenAI-compatible HTTP endpoints.",
    )
    parser.add_argument(
        "--mock-mode",
        choices=("oracle", "naive_overconfident", "over_deferring"),
        default="oracle",
        help="Behavior profile when --backend=mock.",
    )
    parser.add_argument(
        "--base-url",
        default=os.environ.get("OFFLINE_LLM_BASE_URL", "http://127.0.0.1:8080/v1"),
        help="Base URL for OpenAI-compatible /chat/completions endpoint (llama-server, vLLM, Ollama, API).",
    )
    parser.add_argument(
        "--model",
        default=os.environ.get("OFFLINE_LLM_MODEL", "qwen3-4b"),
        help="Model identifier sent to the OpenAI-compatible endpoint.",
    )
    parser.add_argument(
        "--api-key",
        default=os.environ.get("OFFLINE_LLM_API_KEY") or os.environ.get("OPENAI_API_KEY"),
        help="Optional Bearer token for the endpoint.",
    )
    parser.add_argument(
        "--dataset",
        default="evals/datasets/v1_test.jsonl",
        help="Path to JSONL benchmark dataset (v0_dev.jsonl or v1_test.jsonl).",
    )
    parser.add_argument(
        "--corpus",
        default=str(DEFAULT_CORPUS_PATH),
        help="Path to frozen web corpus JSONL for BM25 Recall@3 grading.",
    )
    parser.add_argument(
        "--per-bucket",
        type=int,
        default=None,
        help="Stratified sample taking the first N items from every bucket (e.g. --per-bucket 2 for a 10-item all-bucket smoke test).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional cap on total number of items to evaluate.",
    )
    parser.add_argument(
        "--disable-thinking",
        action="store_true",
        help="Send chat_template_kwargs.enable_thinking=false (recommended for Qwen3 models).",
    )
    parser.add_argument(
        "--json-mode",
        action="store_true",
        help="Send response_format={'type': 'json_object'} to constrain decoding.",
    )
    parser.add_argument(
        "--json-schema",
        action="store_true",
        help="Send strict response_format={'type': 'json_schema', ...} for grammar-constrained decoding in llama-server/OpenAI.",
    )
    parser.add_argument(
        "--calibrator",
        default=None,
        help="Optional path to a Phase 4 portable JSON calibrator (e.g. calibration/qwen3_4b_calibrator.json).",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Optional path to write full JSON evaluation report.",
    )
    args = parser.parse_args(argv)

    calibrator = CalibratedUncertaintyScorer.from_json(args.calibrator) if args.calibrator else None

    backend: InferenceBackend
    if args.backend == "mock":
        backend = MockBackend(mode=args.mock_mode)
    else:
        backend = OpenAICompatibleBackend(
            base_url=args.base_url,
            model_name=args.model,
            api_key=args.api_key,
            disable_thinking=args.disable_thinking,
            json_mode=args.json_mode,
            json_schema=args.json_schema,
        )

    report = run_evaluation(
        backend=backend,
        dataset_path=args.dataset,
        corpus_path=args.corpus,
        limit=args.limit,
        per_bucket=args.per_bucket,
        show_progress=(args.backend == "openai"),
        calibrator=calibrator,
    )
    print(format_markdown_report(report, model_name=backend.model_name))

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\nSaved JSON report to {out_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
