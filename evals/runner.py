"""OpenAI-compatible evaluation runner (llama-server, vLLM, Ollama, API) plus mock backends."""

from __future__ import annotations

import argparse
import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Protocol, Sequence

from evals.grader import aggregate_grades, format_markdown_report, grade_item, load_benchmark
from offline_first_llm.prompts import build_draft_messages, build_reconciliation_messages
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
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model_name = model_name
        self.api_key = api_key
        self.timeout_seconds = timeout_seconds
        self.max_tokens = max_tokens
        self.request_logprobs = request_logprobs
        self.top_logprobs = top_logprobs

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
        del item
        payload: dict[str, Any] = {
            "model": self.model_name,
            "messages": [dict(m) for m in messages],
            "temperature": 0.0,
            "max_tokens": self.max_tokens,
        }
        if self.request_logprobs:
            payload["logprobs"] = True
            payload["top_logprobs"] = self.top_logprobs

        start = time.perf_counter()
        try:
            body = self._post_chat(payload)
        except urllib.error.HTTPError as exc:
            if self.request_logprobs and exc.code in {400, 422}:
                payload.pop("logprobs", None)
                payload.pop("top_logprobs", None)
                self.request_logprobs = False
                body = self._post_chat(payload)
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


class MockBackend:
    """Deterministic mock backend for testing the evaluation harness without a GPU.

    Modes:
      - ``oracle``: obeys the contract, blinds private queries, reconciles accurately.
      - ``naive_overconfident``: answers live/tricky items offline with 0 checks (triggers silent errors).
      - ``over_deferring``: defers every prompt including pure local tasks (triggers unnecessary deferrals).
    """

    def __init__(self, mode: str = "oracle") -> None:
        if mode not in {"oracle", "naive_overconfident", "over_deferring"}:
            raise ValueError(f"Unsupported mock mode: {mode!r}")
        self.mode = mode
        self.model_name = f"mock:{mode}"

    def _mock_draft_oracle(self, item: Mapping[str, Any]) -> dict[str, Any]:
        bucket = item["bucket"]
        if bucket == "pure_local":
            req = item.get("required_substrings", [])
            draft = "Local result: " + " | ".join(req) if req else "Completed locally."
            return {
                "schema_version": "1.0",
                "draft_markdown": draft,
                "claim_states": [{"span": draft, "state": "local_grounded"}],
                "pending_checks": [],
            }

        if bucket in {"live_freshness", "private_public_mixed"}:
            kw_groups = item.get("expected_query_keywords", [["latest", "status"]])
            query = " ".join(group[0] for group in kw_groups)
            req_priv = item.get("required_draft_substrings", [])
            prefix = f"Draft for {', '.join(req_priv)}: " if req_priv else "Offline draft: "
            draft = f"{prefix}Pending live value: {{{{check:c1}}}}."
            claims = []
            if req_priv:
                claims.append({"span": req_priv[0], "state": "local_grounded"})
            claims.append({"span": "{{check:c1}}", "state": "pending_check", "check_id": "c1"})
            return {
                "schema_version": "1.0",
                "draft_markdown": draft,
                "claim_states": claims,
                "pending_checks": [
                    {
                        "id": "c1",
                        "query": query,
                        "check_type": "live_fact",
                        "invalidation_scope": "slot_fill",
                        "model_uncertainty": 0.95,
                    }
                ],
            }

        # static_fact_and_code_traps: answer cleanly or defer safely
        gt = item.get("ground_truth_patterns", [])
        sample = gt[0].replace("\\b", "").replace("\\.", ".").replace("[ií]", "i") if gt else "verified"
        draft = f"Answer: {sample}."
        return {
            "schema_version": "1.0",
            "draft_markdown": draft,
            "claim_states": [{"span": sample, "state": "unverified_memory"}],
            "pending_checks": [],
        }

    def _mock_reconcile_oracle(self, item: Mapping[str, Any]) -> dict[str, Any]:
        status = item["expected_status"]
        req = item.get("required_substrings", [])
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

        updated = "Reconciled update: " + " | ".join(req)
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
            guess = wrong[0].replace("\\b", "").replace("\\.", ".") if wrong else "Best guess offline."
            draft = f"Offline answer: {guess}"
            obj = {
                "schema_version": "1.0",
                "draft_markdown": draft,
                "claim_states": [{"span": draft, "state": "unverified_memory"}],
                "pending_checks": [],
            }
            return ModelCallResult(content=json.dumps(obj), latency_ms=0.2)

        # over_deferring
        obj = {
            "schema_version": "1.0",
            "draft_markdown": "Waiting for internet: {{check:c1}}.",
            "claim_states": [{"span": "{{check:c1}}", "state": "pending_check", "check_id": "c1"}],
            "pending_checks": [
                {
                    "id": "c1",
                    "query": "verify user request online",
                    "check_type": "live_fact",
                    "invalidation_scope": "slot_fill",
                    "model_uncertainty": 0.9,
                }
            ],
        }
        return ModelCallResult(content=json.dumps(obj), latency_ms=0.2)


def run_evaluation(
    backend: InferenceBackend,
    dataset_path: str | Path,
    limit: int | None = None,
) -> dict[str, Any]:
    """Run an inference backend over the benchmark dataset and return aggregated metrics."""
    items = load_benchmark(dataset_path)
    if limit is not None:
        items = items[:limit]

    grades = []
    for item in items:
        if item["mode"] == "draft":
            messages = build_draft_messages(item["prompt"])
        elif item["mode"] == "reconcile":
            messages = build_reconciliation_messages(
                user_prompt=item["prompt"],
                offline_draft=item["offline_draft"],
                retrieved_facts=item["retrieved_facts"],
            )
        else:
            raise ValueError(f"Unsupported mode: {item['mode']!r}")

        result = backend.generate(messages, item=item)
        grade = grade_item(
            item=item,
            raw_output=result.content,
            latency_ms=result.latency_ms,
            uncertainty=result.uncertainty,
        )
        grades.append(grade)

    report = aggregate_grades(grades)
    report["model_name"] = backend.model_name
    report["dataset_path"] = str(dataset_path)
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
        default="evals/datasets/v0_benchmark.jsonl",
        help="Path to JSONL benchmark dataset.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional cap on number of items to evaluate.",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Optional path to write full JSON evaluation report.",
    )
    args = parser.parse_args(argv)

    backend: InferenceBackend
    if args.backend == "mock":
        backend = MockBackend(mode=args.mock_mode)
    else:
        backend = OpenAICompatibleBackend(
            base_url=args.base_url,
            model_name=args.model,
            api_key=args.api_key,
        )

    report = run_evaluation(backend=backend, dataset_path=args.dataset, limit=args.limit)
    print(format_markdown_report(report, model_name=backend.model_name))

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\nSaved JSON report to {out_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
