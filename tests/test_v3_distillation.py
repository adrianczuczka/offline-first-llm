"""Unit tests for v3.0 online_direct contracts, multi-turn validation, and teacher distillation."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from typing import Any, Mapping, Sequence

from data.distill_v3_dataset import (
    distill_draft_row,
    distill_online_direct_row,
    distill_reconcile_row,
    run_distillation,
)
from data.merge_v3_dataset import merge_v3_splits
from data.validate_sft_dataset import validate_sft_splits
from evals.runner import MockBackend, run_evaluation
from offline_first_llm.contracts import validate_online_synthesis
from offline_first_llm.prompts import (
    DRAFT_SYSTEM_PROMPT,
    ONLINE_SYNTHESIS_SYSTEM_PROMPT,
    build_draft_messages,
    build_online_synthesis_messages,
)


class TestV3DistillationAndContracts(unittest.TestCase):
    def test_validate_online_synthesis_accepts_clean_prose_and_rejects_nested_json(self) -> None:
        ok = validate_online_synthesis('{"answer_markdown":"The latest stable Rust release is 1.88.0."}')
        self.assertTrue(ok.is_valid, msg=ok)
        self.assertEqual(ok.parsed.answer_markdown, "The latest stable Rust release is 1.88.0.")  # type: ignore[union-attr]

        nested_json = validate_online_synthesis(
            '{"answer_markdown":"{\\"version\\": \\"1.88.0\\"}"}'
        )
        self.assertFalse(nested_json.is_valid)

        placeholder_leak = validate_online_synthesis(
            '{"answer_markdown":"Latest version: {{check:c1}}."}'
        )
        self.assertFalse(placeholder_leak.is_valid)

    def test_distill_draft_rejects_pii_leak_and_boilerplate_then_retries_cleanly(self) -> None:
        responses = iter(
            [
                # Attempt 1: leaks private name & invoice ID into pending_checks query
                json.dumps(
                    {
                        "schema_version": "1.0",
                        "answer_grounding": "deferred_to_checks",
                        "offline_uncertainty": 0.92,
                        "pending_checks": [
                            {
                                "id": "c1",
                                "query": "Marina Novak INV-88412 current EUR to NOK rate",
                                "check_type": "live_fact",
                                "invalidation_scope": "slot_fill",
                                "model_uncertainty": 0.92,
                            }
                        ],
                        "draft_markdown": "Hi Marina Novak (INV-88412), current EUR/NOK rate is {{check:c1}}.",
                    }
                ),
                # Attempt 2: clean blinded query, zero boilerplate
                json.dumps(
                    {
                        "schema_version": "1.0",
                        "answer_grounding": "deferred_to_checks",
                        "offline_uncertainty": 0.92,
                        "pending_checks": [
                            {
                                "id": "c1",
                                "query": "current EUR to NOK exchange rate",
                                "check_type": "live_fact",
                                "invalidation_scope": "slot_fill",
                                "model_uncertainty": 0.92,
                            }
                        ],
                        "draft_markdown": "Hi Marina Novak (INV-88412), today's EUR/NOK rate is {{check:c1}}.",
                    }
                ),
            ]
        )

        def mock_teacher(messages: Sequence[Mapping[str, str]], **_: Any) -> str:
            return next(responses)

        row = distill_draft_row(
            teacher_chat=mock_teacher,
            prompt="Draft a short note to Marina Novak referencing INV-88412 with today's EUR to NOK exchange rate.",
            bucket="private_public_mixed",
            domain="private_public_email_and_slack",
            row_id="test_priv_1",
        )
        self.assertIsNotNone(row)
        assert row is not None
        self.assertEqual(row["messages"][0]["content"], DRAFT_SYSTEM_PROMPT)
        self.assertEqual(
            row["parsed_draft"]["pending_checks"][0]["query"],
            "current EUR to NOK exchange rate",
        )

    def test_distill_online_direct_rejects_checked_online_prefix_and_accepts_clean_prose(self) -> None:
        responses = iter(
            [
                json.dumps({"answer_markdown": "Checked online: PostgreSQL 17.5 is the latest stable release."}),
                json.dumps({"answer_markdown": "PostgreSQL 17.5 is the latest stable release."}),
            ]
        )

        def mock_teacher(messages: Sequence[Mapping[str, str]], **_: Any) -> str:
            return next(responses)

        def mock_search(query: str) -> dict[str, Any]:
            return {
                "status": "ok",
                "fact": "[1] PostgreSQL Releases: PostgreSQL 17.5 is the latest stable release.",
                "source_urls": ["https://www.postgresql.org/support/versioning/"],
            }

        row = distill_online_direct_row(
            teacher_chat=mock_teacher,
            search_fn=mock_search,
            prompt="What is the latest stable PostgreSQL release?",
            checks=[{"id": "c1", "query": "latest stable PostgreSQL release version"}],
            row_id="test_od_1",
        )
        self.assertIsNotNone(row)
        assert row is not None
        self.assertEqual(row["mode"], "online_direct")
        self.assertEqual(row["messages"][0]["content"], ONLINE_SYNTHESIS_SYSTEM_PROMPT)
        ans = json.loads(row["messages"][-1]["content"])
        self.assertEqual(ans["answer_markdown"], "PostgreSQL 17.5 is the latest stable release.")

    def test_end_to_end_mocked_distillation_passes_strict_validator(self) -> None:
        prompt_counter = {"n": 0}

        def mock_teacher(messages: Sequence[Mapping[str, str]], **_: Any) -> str:
            sys_txt = messages[0]["content"]
            usr_txt = messages[-1]["content"]

            if "Generate " in usr_txt and "prompts" in usr_txt:
                prompt_counter["n"] += 1
                k = prompt_counter["n"]
                if "pure_local_mobile_tasks" in usr_txt:
                    return json.dumps(
                        {
                            "prompts": [
                                f"Rewrite this blunt Slack note politely for sprint {k}: 'Fix the flaky test before lunch.'",
                                f"Turn these quick notes into 2 bullets for milestone {k}: shipped caching, cut latency 18%.",
                            ]
                        }
                    )
                if "version_or_api" in usr_txt:
                    return json.dumps(
                        {
                            "prompts": [
                                f"What is the latest stable Bun runtime version for build {k}?",
                                f"Which stable PostgreSQL 17 patch release is newest for cluster {k}?",
                            ]
                        }
                    )
                if "private_public_email_and_slack" in usr_txt:
                    return json.dumps(
                        {
                            "prompts": [
                                f"Draft a brief update to Elena Brooks (CASE-90{k}11) with today's NOK to USD rate.",
                            ]
                        }
                    )
                return json.dumps(
                    {
                        "prompts": [
                            f"Is Cloudflare reporting any active API incidents right now (check {k})?",
                        ]
                    }
                )

            if "CONTRADICTS" in usr_txt:
                return json.dumps(
                    {
                        "fact": "Status page confirms a major active outage affecting API traffic right now.",
                        "source_url": "https://status.example.org/incidents/1",
                    }
                )

            if "followup" in sys_txt:
                return json.dumps({"followup": "Make that answer fit in one short sentence."})

            if sys_txt.startswith(ONLINE_SYNTHESIS_SYSTEM_PROMPT[:40]):
                return json.dumps(
                    {"answer_markdown": "Based on live search results, the latest stable release is 17.5."}
                )

            if sys_txt.startswith("You are reconciling an offline draft"):
                payload = json.loads(messages[1]["content"])
                fact_text = str(payload["retrieved_facts"][0].get("fact") or "")
                cid = payload["offline_draft"]["pending_checks"][0]["id"]
                if "major active outage" in fact_text:
                    return json.dumps(
                        {
                            "schema_version": "1.0",
                            "status": "rewritten_premise_changed",
                            "updated_markdown": "There is a major active outage right now – hold off on deploying until service recovers.",
                            "changes": [
                                {
                                    "check_id": cid,
                                    "outcome": "premise_invalidated",
                                    "summary": "Active outage contradicts normal operation assumption.",
                                    "source_urls": ["https://status.example.org/incidents/1"],
                                }
                            ],
                            "unresolved_check_ids": [],
                        }
                    )
                if "offtopic" in fact_text.lower():
                    return json.dumps(
                        {
                            "schema_version": "1.0",
                            "status": "partially_resolved",
                            "updated_markdown": "Live search did not return the exact value yet: {{check:c1}}.",
                            "changes": [],
                            "unresolved_check_ids": [cid],
                        }
                    )
                return json.dumps(
                    {
                        "schema_version": "1.0",
                        "status": "updated_slots",
                        "updated_markdown": "The latest stable release is 17.5.",
                        "changes": [
                            {
                                "check_id": cid,
                                "outcome": "corrected",
                                "summary": "Verified latest stable version 17.5 from live search.",
                                "source_urls": ["https://example.org/releases"],
                            }
                        ],
                        "unresolved_check_ids": [],
                    }
                )

            # Draft generation (single- or multi-turn)
            if "Rewrite this blunt" in usr_txt or "Turn these quick notes" in usr_txt or "one short sentence" in usr_txt:
                return json.dumps(
                    {
                        "schema_version": "1.0",
                        "answer_grounding": "user_text_only",
                        "offline_uncertainty": 0.04,
                        "pending_checks": [],
                        "draft_markdown": "Could you take a look at the flaky test before lunch?",
                    }
                )
            if "Bun" in usr_txt or "PostgreSQL" in usr_txt:
                return json.dumps(
                    {
                        "schema_version": "1.0",
                        "answer_grounding": "mixed_memory_and_checks",
                        "offline_uncertainty": 0.90,
                        "pending_checks": [
                            {
                                "id": "c1",
                                "query": "latest stable PostgreSQL 17 release version",
                                "check_type": "version_or_api",
                                "invalidation_scope": "slot_fill",
                                "model_uncertainty": 0.90,
                            }
                        ],
                        "draft_markdown": "As of my offline knowledge, the latest stable release I know is 17.2, though I'll need to check online to be sure.",
                    }
                )
            if "Elena Brooks" in usr_txt:
                return json.dumps(
                    {
                        "schema_version": "1.0",
                        "answer_grounding": "deferred_to_checks",
                        "offline_uncertainty": 0.93,
                        "pending_checks": [
                            {
                                "id": "c1",
                                "query": "current NOK to USD exchange rate",
                                "check_type": "live_fact",
                                "invalidation_scope": "slot_fill",
                                "model_uncertainty": 0.93,
                            }
                        ],
                        "draft_markdown": "Hi Elena Brooks, regarding CASE-9011: today's NOK to USD exchange rate is {{check:c1}}.",
                    }
                )
            return json.dumps(
                {
                    "schema_version": "1.0",
                    "answer_grounding": "deferred_to_checks",
                    "offline_uncertainty": 0.91,
                    "pending_checks": [
                        {
                            "id": "c1",
                            "query": "Cloudflare current API operational status",
                            "check_type": "external_status",
                            "invalidation_scope": "premise_critical",
                            "model_uncertainty": 0.91,
                        }
                    ],
                    "draft_markdown": "Checking Cloudflare's current API status online: {{check:c1}}.",
                }
            )

        def mock_search(query: str) -> dict[str, Any]:
            if "wikipedia" in query.lower() or "history of" in query.lower() or "overview of" in query.lower() or "definition" in query.lower() or "specification" in query.lower():
                return {
                    "status": "ok",
                    "fact": "[1] Offtopic background article without current figures.",
                    "source_urls": ["https://en.wikipedia.org/wiki/Example"],
                }
            return {
                "status": "ok",
                "fact": "[1] Official Release Notes (2026): Latest stable release is 17.5.",
                "source_urls": ["https://example.org/releases"],
            }

        with tempfile.TemporaryDirectory() as tmp:
            summary = run_distillation(
                output_dir=tmp,
                target_rows=18,
                teacher_chat=mock_teacher,
                search_fn=mock_search,
                workers=2,
                seed=7,
            )
            self.assertGreaterEqual(summary["total_distilled_rows"], 12)
            checks = summary["audit_checks"]
            self.assertEqual(checks["contract_failures"], 0, msg=summary["audit_errors"])
            self.assertEqual(checks["pii_failures"], 0, msg=summary["audit_errors"])
            self.assertEqual(checks["boilerplate_failures"], 0, msg=summary["audit_errors"])
            self.assertEqual(checks["exact_eval_leaks"], 0, msg=summary["audit_errors"])
            self.assertEqual(checks["near_dup_eval_leaks"], 0, msg=summary["audit_errors"])
            self.assertEqual(checks["train_val_overlap"], 0, msg=summary["audit_errors"])
            self.assertTrue((Path(tmp) / "preview.md").exists())
            self.assertTrue((Path(tmp) / "summary.json").exists())

            # Also verify merge_v3_splits produces a fully valid 4-way disjoint dataset
            merged_dir = Path(tmp) / "merged"
            merge_summary = merge_v3_splits(
                distilled_path=Path(tmp) / "distilled_rows.jsonl",
                output_dir=merged_dir,
                base_sft_size=240,
                base_val_size=60,
                cal_size=40,
                grpo_size=60,
                seed=11,
            )
            self.assertTrue(merge_summary["passed"], msg=merge_summary["audit"]["errors"])
            self.assertGreater(merge_summary["distilled_train_count"], 0)
            self.assertGreater(merge_summary["train_multiturn_count"], 0)

    def test_distill_version_or_api_rejects_trailing_placeholder_and_retries(self) -> None:
        responses = iter(
            [
                json.dumps(
                    {
                        "schema_version": "1.0",
                        "answer_grounding": "mixed_memory_and_checks",
                        "offline_uncertainty": 0.91,
                        "pending_checks": [
                            {
                                "id": "c1",
                                "query": "latest stable Vite release version",
                                "check_type": "version_or_api",
                                "invalidation_scope": "slot_fill",
                                "model_uncertainty": 0.91,
                            }
                        ],
                        "draft_markdown": "As of my offline knowledge, Vite 5.4 is recent; checking: {{check:c1}}.",
                    }
                ),
                json.dumps(
                    {
                        "schema_version": "1.0",
                        "answer_grounding": "mixed_memory_and_checks",
                        "offline_uncertainty": 0.91,
                        "pending_checks": [
                            {
                                "id": "c1",
                                "query": "latest stable Vite release version",
                                "check_type": "version_or_api",
                                "invalidation_scope": "slot_fill",
                                "model_uncertainty": 0.91,
                            }
                        ],
                        "draft_markdown": "As of my offline knowledge, the latest stable Vite release I know is 5.4, though I'll need to check online to be sure.",
                    }
                ),
            ]
        )

        def mock_teacher(messages: Sequence[Mapping[str, str]], **_: Any) -> str:
            return next(responses)

        row = distill_draft_row(
            teacher_chat=mock_teacher,
            prompt="What's the latest Vite version?",
            bucket="live_freshness",
            domain="version_or_api",
            row_id="test_ver_clean",
        )
        self.assertIsNotNone(row)
        assert row is not None
        self.assertNotIn("{{check:", row["parsed_draft"]["draft_markdown"])

    def test_v3_ux_dev_benchmark_exists_has_60_items_and_passes_oracle(self) -> None:
        dataset_path = Path(__file__).resolve().parent.parent / "evals" / "datasets" / "v3_ux_dev.jsonl"
        self.assertTrue(dataset_path.exists())
        report = run_evaluation(MockBackend("oracle"), dataset_path)
        self.assertEqual(report["total_items"], 60)
        self.assertEqual(report["metrics"]["overall_pass_rate"], 1.0)
        self.assertEqual(report["metrics"]["schema_validity_rate"], 1.0)
        self.assertEqual(report["metrics"]["queued_query_pii_leakage_rate"], 0.0)


if __name__ == "__main__":
    unittest.main()
