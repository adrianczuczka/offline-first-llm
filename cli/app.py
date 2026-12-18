"""Phase 5 reference CLI (`offline-llm`): local draft, privacy-gated sync, and reconciliation.

Usage:
    offline-llm draft "Draft an email to Alice (ORD-12345) with the current ECB deposit rate."
    offline-llm sync
    offline-llm reconcile
    offline-llm list
    offline-llm show <draft_id>
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

from cli.diff import render_draft_view, render_reconciliation_diff, render_status_table
from cli.search import (
    DuckDuckGoInstantAdapter,
    LocalCorpusSearchAdapter,
    ManualFactsAdapter,
    SearchAdapter,
)
from cli.store import OfflineQueueStore, StoredDraft
from evals.runner import OpenAICompatibleBackend
from offline_first_llm.calibration import CalibratedUncertaintyScorer
from offline_first_llm.contracts import (
    OfflineDraftResponse,
    ReconciliationResult,
    validate_offline_draft,
    validate_reconciliation,
)
from offline_first_llm.privacy import gate_pending_checks
from offline_first_llm.prompts import build_draft_messages, build_reconciliation_messages

DEFAULT_DB_PATH = Path.home() / ".offline-first-llm" / "queue.db"


class MockLocalCLIModel:
    """Deterministic zero-network mock model for CLI dry-runs and unit tests."""

    def generate(
        self,
        messages: Sequence[Mapping[str, str]],
        item: Mapping[str, Any] | None = None,
    ) -> Any:
        from evals.runner import ModelCallResult

        mode = (item or {}).get("mode", "draft")
        user_msg = str(messages[-1]["content"])
        if mode == "reconcile":
            payload = json.loads(user_msg)
            draft_md = str(payload["offline_draft"]["draft_markdown"])
            facts = payload["retrieved_facts"]
            updated = draft_md
            changes = []
            unresolved = []
            premise_invalidated = False
            for f in facts:
                cid = f["check_id"]
                if f.get("status") != "ok":
                    unresolved.append(cid)
                    continue
                fact_text = str(f.get("fact", ""))
                urls = list(f.get("source_urls", []))
                is_contra = any(
                    kw in fact_text.lower()
                    for kw in ("closed", "cancelled", "suspended", "retired", "yanked", "prohibited")
                )
                if is_contra:
                    premise_invalidated = True
                    updated = f"Plan updated due to retrieved fact: {fact_text}"
                    changes.append(
                        {
                            "check_id": cid,
                            "outcome": "premise_invalidated",
                            "summary": fact_text[:200],
                            "source_urls": urls,
                        }
                    )
                else:
                    updated = updated.replace(f"{{{{check:{cid}}}}}", fact_text)
                    changes.append(
                        {
                            "check_id": cid,
                            "outcome": "filled",
                            "summary": fact_text[:200],
                            "source_urls": urls,
                        }
                    )
            if unresolved:
                status = "partially_resolved"
            elif premise_invalidated:
                status = "rewritten_premise_changed"
            else:
                status = "updated_slots"
            obj = {
                "schema_version": "1.0",
                "status": status,
                "updated_markdown": updated,
                "changes": changes,
                "unresolved_check_ids": unresolved,
            }
            return ModelCallResult(content=json.dumps(obj, ensure_ascii=False), latency_ms=0.5)

        # Draft mode heuristic for dry-run mock
        low = user_msg.lower()
        needs_live = any(
            kw in low
            for kw in (
                "current",
                "latest",
                "today",
                "rate",
                "price",
                "weather",
                "status",
                "outage",
                "open",
                "release",
                "version",
            )
        )
        if needs_live:
            obj = {
                "schema_version": "1.0",
                "draft_markdown": (
                    "Offline draft prepared locally. Waiting for internet verification: {{check:c1}}."
                ),
                "answer_grounding": "deferred_to_checks",
                "offline_uncertainty": 0.92,
                "pending_checks": [
                    {
                        "id": "c1",
                        "query": "current public status or latest value",
                        "check_type": "live_fact",
                        "invalidation_scope": "slot_fill",
                        "model_uncertainty": 0.92,
                    }
                ],
            }
        else:
            obj = {
                "schema_version": "1.0",
                "draft_markdown": f"Completed locally offline:\n\n{user_msg}",
                "answer_grounding": "user_text_only",
                "offline_uncertainty": 0.04,
                "pending_checks": [],
            }
        return ModelCallResult(content=json.dumps(obj, ensure_ascii=False), latency_ms=0.5)


def _build_model_backend(args: argparse.Namespace) -> Any:
    if args.backend == "mock":
        return MockLocalCLIModel()
    return OpenAICompatibleBackend(
        base_url=args.base_url,
        model=args.model,
        api_key=args.api_key,
        max_tokens=args.max_tokens,
        timeout_s=args.timeout,
        disable_thinking=args.disable_thinking,
        use_json_schema=args.json_schema,
    )


def _build_search_adapter(args: argparse.Namespace) -> SearchAdapter:
    if args.search_backend == "corpus":
        if not args.corpus:
            raise SystemExit("--corpus is required when --search-backend=corpus.")
        return LocalCorpusSearchAdapter(args.corpus)
    if args.search_backend == "file":
        if not args.facts_file:
            raise SystemExit("--facts-file is required when --search-backend=file.")
        return ManualFactsAdapter.from_json_file(args.facts_file)
    return DuckDuckGoInstantAdapter(timeout_s=args.timeout)


def run_draft_command(
    store: OfflineQueueStore,
    model: Any,
    prompt: str,
    calibrator: CalibratedUncertaintyScorer | None = None,
) -> StoredDraft:
    """Generate a validated offline draft, score uncertainty, privacy-gate checks, and save to SQLite."""
    messages = build_draft_messages(prompt)
    result = model.generate(messages, item={"mode": "draft"})
    val = validate_offline_draft(result.content)
    if not val.is_valid or not isinstance(val.parsed, OfflineDraftResponse):
        errors = "; ".join((*val.schema_errors, *val.semantic_errors))
        raise RuntimeError(f"Model returned invalid OfflineDraftResponseV1 JSON: {errors}")

    draft = val.parsed
    cal_prob: float | None = None
    cal_action: str | None = None
    if calibrator is not None:
        decision = calibrator.score_draft(
            draft,
            user_prompt=prompt,
            uncertainty=getattr(result, "uncertainty", None),
        )
        cal_prob = decision.calibrated_probability
        cal_action = decision.action

    privacy_outcome = gate_pending_checks(draft.pending_checks, user_prompt=prompt)
    return store.create_draft(
        user_prompt=prompt,
        draft=draft,
        privacy_outcome=privacy_outcome,
        calibrated_uncertainty=cal_prob,
        calibration_action=cal_action,
    )


def run_sync_command(
    store: OfflineQueueStore,
    search_adapter: SearchAdapter,
    draft_id: str | None = None,
) -> dict[str, Any]:
    """Re-screen every queued check through the fail-closed privacy gate and fetch public facts."""
    targets = [store.get_draft(draft_id)] if draft_id else store.list_drafts(status="pending_sync")
    drafts = [d for d in targets if d is not None]

    synced = 0
    failed = 0
    blocked = 0
    processed_drafts: list[str] = []

    for d in drafts:
        queued = [c for c in d.checks if c.sync_status == "queued"]
        if not queued:
            continue
        processed_drafts.append(d.id)

        # Defense-in-depth: re-run fail-closed privacy gate right before network dispatch
        pending_objs = store.to_pending_checks(queued)
        gate = gate_pending_checks(pending_objs, user_prompt=d.user_prompt)
        blocked_ids = {c.id for c in gate.blocked_checks}
        reason_by_id: dict[str, list[str]] = {}
        for v in gate.report.violations:
            reason_by_id.setdefault(v.check_id, []).append(f"{v.rule}: {v.detail}")

        for check in queued:
            if check.check_id in blocked_ids or check.privacy_status != "allowed":
                blocked += 1
                store.record_check_result(
                    draft_id=d.id,
                    check_id=check.check_id,
                    sync_status="blocked",
                    retrieved_fact=None,
                    source_urls=(),
                    privacy_status="blocked_pii",
                    privacy_reason="; ".join(reason_by_id.get(check.check_id, ()))
                    or check.privacy_reason,
                )
                continue

            outcome = search_adapter.search(check.query, check_type=check.check_type)
            if outcome.status == "ok" and outcome.fact:
                synced += 1
                store.record_check_result(
                    draft_id=d.id,
                    check_id=check.check_id,
                    sync_status="ok",
                    retrieved_fact=outcome.fact,
                    source_urls=outcome.source_urls,
                )
            else:
                failed += 1
                store.record_check_result(
                    draft_id=d.id,
                    check_id=check.check_id,
                    sync_status="failed",
                    retrieved_fact=outcome.error,
                    source_urls=(),
                )

    return {
        "drafts_processed": processed_drafts,
        "checks_synced": synced,
        "checks_failed": failed,
        "checks_blocked_pii": blocked,
    }


def run_reconcile_command(
    store: OfflineQueueStore,
    model: Any,
    draft_id: str | None = None,
) -> list[StoredDraft]:
    """Reconcile synced drafts using the local model and persist validated ReconciliationResultV1."""
    targets = [store.get_draft(draft_id)] if draft_id else store.list_drafts(status="synced")
    drafts = [d for d in targets if d is not None and d.checks]
    reconciled: list[StoredDraft] = []

    for d in drafts:
        retrieved_facts = []
        for ch in d.checks:
            if ch.sync_status == "ok" and ch.retrieved_fact:
                retrieved_facts.append(
                    {
                        "check_id": ch.check_id,
                        "status": "ok",
                        "fact": ch.retrieved_fact,
                        "source_urls": list(ch.source_urls),
                    }
                )
            else:
                reason = (
                    "Blocked by fail-closed privacy gate."
                    if ch.sync_status == "blocked"
                    else (ch.retrieved_fact or "Lookup failed.")
                )
                retrieved_facts.append(
                    {
                        "check_id": ch.check_id,
                        "status": "failed",
                        "error": reason,
                        "source_urls": [],
                    }
                )

        messages = build_reconciliation_messages(
            user_prompt=d.user_prompt,
            offline_draft=d.draft_json,
            retrieved_facts=retrieved_facts,
        )
        result = model.generate(messages, item={"mode": "reconcile"})
        expected_ids = {ch.check_id for ch in d.checks}
        val = validate_reconciliation(result.content, expected_check_ids=expected_ids)
        if not val.is_valid or not isinstance(val.parsed, ReconciliationResult):
            errors = "; ".join((*val.schema_errors, *val.semantic_errors))
            raise RuntimeError(
                f"Model returned invalid ReconciliationResultV1 JSON for {d.id}: {errors}"
            )
        reconciled.append(store.save_reconciliation(d.id, val.parsed))

    return reconciled


def _add_model_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--backend",
        choices=("openai", "mock"),
        default="openai",
        help="Model backend: 'openai' for local llama-server or 'mock' for deterministic dry-runs.",
    )
    parser.add_argument("--base-url", default="http://127.0.0.1:8080/v1")
    parser.add_argument("--model", default="offline-first-qwen3-4b")
    parser.add_argument("--api-key", default="not-needed")
    parser.add_argument("--max-tokens", type=int, default=768)
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument(
        "--disable-thinking",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Disable Qwen3 reasoning/thinking mode (default: True).",
    )
    parser.add_argument(
        "--json-schema",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Send JSON Schema response_format for GBNF constrained decoding (default: True).",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="offline-llm",
        description="Offline-first LLM CLI: draft offline, sync privacy-gated checks, and reconcile.",
    )
    parser.add_argument(
        "--db",
        default=str(DEFAULT_DB_PATH),
        help="Path to local SQLite queue database.",
    )
    parser.add_argument(
        "--no-color",
        action="store_true",
        help="Disable ANSI terminal colors.",
    )
    parser.add_argument(
        "--json",
        dest="as_json",
        action="store_true",
        help="Emit machine-readable JSON output.",
    )

    sub = parser.add_subparsers(dest="command", required=True)

    p_draft = sub.add_parser("draft", help="Generate an offline draft and queue privacy-safe checks.")
    p_draft.add_argument("prompt", help="User prompt to answer offline.")
    p_draft.add_argument(
        "--calibrator",
        default=None,
        help="Optional path to fitted Phase 4 calibrator JSON weights.",
    )
    _add_model_args(p_draft)

    p_sync = sub.add_parser("sync", help="Run fail-closed privacy gate and fetch queued checks online.")
    p_sync.add_argument("--draft-id", default=None, help="Sync a specific draft ID (default: all pending).")
    p_sync.add_argument(
        "--search-backend",
        choices=("ddg", "corpus", "file"),
        default="ddg",
        help="Public search backend: live DuckDuckGo/Wikipedia ('ddg'), local BM25 ('corpus'), or JSON ('file').",
    )
    p_sync.add_argument("--corpus", default=None, help="Path to JSONL corpus for --search-backend=corpus.")
    p_sync.add_argument("--facts-file", default=None, help="Path to JSON map for --search-backend=file.")
    p_sync.add_argument("--timeout", type=float, default=12.0)

    p_rec = sub.add_parser("reconcile", help="Reconcile synced drafts with retrieved facts.")
    p_rec.add_argument("--draft-id", default=None, help="Reconcile a specific draft ID (default: all synced).")
    _add_model_args(p_rec)

    p_list = sub.add_parser("list", help="List drafts in the local SQLite queue.")
    p_list.add_argument("--status", default=None, help="Optional status filter.")
    p_list.add_argument("--limit", type=int, default=25)

    p_show = sub.add_parser("show", help="Show a draft and its reconciliation diff if available.")
    p_show.add_argument("draft_id", help="Draft ID to display.")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    store = OfflineQueueStore(args.db)
    use_color = (not args.no_color) and sys.stdout.isatty()

    if args.command == "draft":
        model = _build_model_backend(args)
        calibrator = (
            CalibratedUncertaintyScorer.from_json(args.calibrator) if args.calibrator else None
        )
        stored = run_draft_command(store, model, args.prompt, calibrator=calibrator)
        if args.as_json:
            print(
                json.dumps(
                    {
                        "draft_id": stored.id,
                        "status": stored.status,
                        "raw_uncertainty": stored.raw_uncertainty,
                        "calibrated_uncertainty": stored.calibrated_uncertainty,
                        "calibration_action": stored.calibration_action,
                        "draft": stored.draft_json,
                        "checks": [c.__dict__ for c in stored.checks],
                    },
                    indent=2,
                    ensure_ascii=False,
                )
            )
        else:
            print(render_draft_view(stored, use_color=use_color))
        return 0

    if args.command == "sync":
        adapter = _build_search_adapter(args)
        summary = run_sync_command(store, adapter, draft_id=args.draft_id)
        if args.as_json:
            print(json.dumps(summary, indent=2, ensure_ascii=False))
        else:
            print(
                f"Synced {summary['checks_synced']} check(s) across {len(summary['drafts_processed'])} draft(s) "
                f"(failed={summary['checks_failed']}, blocked_pii={summary['checks_blocked_pii']})."
            )
        return 0

    if args.command == "reconcile":
        model = _build_model_backend(args)
        reconciled = run_reconcile_command(store, model, draft_id=args.draft_id)
        if args.as_json:
            print(
                json.dumps(
                    [
                        {
                            "draft_id": d.id,
                            "status": d.status,
                            "reconciliation": d.reconciliation_json,
                        }
                        for d in reconciled
                    ],
                    indent=2,
                    ensure_ascii=False,
                )
            )
        elif not reconciled:
            print("No synced drafts waiting for reconciliation.")
        else:
            for idx, d in enumerate(reconciled):
                if idx > 0:
                    print("\n" + "=" * 60 + "\n")
                print(render_reconciliation_diff(d, use_color=use_color))
        return 0

    if args.command == "list":
        drafts = store.list_drafts(status=args.status, limit=args.limit)
        if args.as_json:
            print(
                json.dumps(
                    [
                        {
                            "draft_id": d.id,
                            "status": d.status,
                            "checks": len(d.checks),
                            "raw_uncertainty": d.raw_uncertainty,
                            "calibrated_uncertainty": d.calibrated_uncertainty,
                            "prompt": d.user_prompt,
                        }
                        for d in drafts
                    ],
                    indent=2,
                    ensure_ascii=False,
                )
            )
        else:
            print(render_status_table(drafts))
        return 0

    if args.command == "show":
        stored = store.get_draft(args.draft_id)
        if stored is None:
            print(f"Draft not found: {args.draft_id}", file=sys.stderr)
            return 1
        if args.as_json:
            print(
                json.dumps(
                    {
                        "draft_id": stored.id,
                        "status": stored.status,
                        "draft": stored.draft_json,
                        "reconciliation": stored.reconciliation_json,
                        "checks": [c.__dict__ for c in stored.checks],
                    },
                    indent=2,
                    ensure_ascii=False,
                )
            )
        else:
            print(render_draft_view(stored, use_color=use_color))
            if stored.reconciliation_json:
                print("\n" + "-" * 60 + "\n")
                print(render_reconciliation_diff(stored, use_color=use_color))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
