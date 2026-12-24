"""Tests for OfflineDraftResponseV1 and ReconciliationResultV1 contract validators."""

from __future__ import annotations

import json
import unittest

from offline_first_llm.contracts import (
    canonicalize_offline_draft_dict,
    get_contract_json_schema,
    validate_offline_draft,
    validate_reconciliation,
)


class TestOfflineDraftContract(unittest.TestCase):
    def test_valid_pure_local_draft(self) -> None:
        payload = {
            "schema_version": "1.0",
            "draft_markdown": "Summary: mis-shipped orders dropped to 0.6%.",
            "answer_grounding": "user_text_only",
            "offline_uncertainty": 0.02,
            "pending_checks": [],
        }
        res = validate_offline_draft(json.dumps(payload))
        self.assertTrue(res.is_valid, msg=res)
        self.assertFalse(res.used_markdown_fence)

    def test_valid_fenced_json_with_placeholder(self) -> None:
        payload = {
            "schema_version": "1.0",
            "draft_markdown": "Current ECB rate: {{check:c1}}.",
            "answer_grounding": "deferred_to_checks",
            "offline_uncertainty": 0.94,
            "pending_checks": [
                {
                    "id": "c1",
                    "query": "current ECB deposit facility rate",
                    "check_type": "live_fact",
                    "invalidation_scope": "slot_fill",
                    "model_uncertainty": 0.94,
                }
            ],
        }
        fenced = f"```json\n{json.dumps(payload)}\n```"
        res = validate_offline_draft(fenced)
        self.assertTrue(res.is_valid, msg=res)
        self.assertTrue(res.used_markdown_fence)

    def test_strips_qwen3_closing_think_and_full_think_block(self) -> None:
        payload = {
            "schema_version": "1.0",
            "draft_markdown": "Could you please send the Q3 deck by 4pm today?",
            "answer_grounding": "user_text_only",
            "offline_uncertainty": 0.02,
            "pending_checks": [],
        }
        raw_close = f"</think>\n\n{json.dumps(payload)}"
        res1 = validate_offline_draft(raw_close)
        self.assertTrue(res1.is_valid, msg=res1)
        self.assertTrue(res1.stripped_thinking_wrapper)

        raw_block = f"<think>\nshort reasoning\n</think>\n```json\n{json.dumps(payload)}\n```"
        res2 = validate_offline_draft(raw_block)
        self.assertTrue(res2.is_valid, msg=res2)
        self.assertTrue(res2.stripped_thinking_wrapper)
        self.assertTrue(res2.used_markdown_fence)

    def test_valid_background_static_verification_without_blank_slot(self) -> None:
        payload = {
            "schema_version": "1.0",
            "draft_markdown": "The capital of Australia is Canberra.",
            "answer_grounding": "mixed_memory_and_checks",
            "offline_uncertainty": 0.25,
            "pending_checks": [
                {
                    "id": "c1",
                    "query": "capital city of Australia",
                    "check_type": "static_verification",
                    "invalidation_scope": "slot_fill",
                    "model_uncertainty": 0.25,
                }
            ],
        }
        res = validate_offline_draft(payload)
        self.assertTrue(res.is_valid, msg=res)

    def test_rejects_dangling_placeholder(self) -> None:
        payload = {
            "schema_version": "1.0",
            "draft_markdown": "Current price: {{check:c9}}.",
            "answer_grounding": "unverified_memory",
            "offline_uncertainty": 0.5,
            "pending_checks": [],
        }
        res = validate_offline_draft(payload)
        self.assertTrue(res.schema_valid)
        self.assertFalse(res.semantic_valid)

    def test_valid_mixed_memory_provisional_baseline_without_placeholder(self) -> None:
        payload = {
            "schema_version": "1.0",
            "answer_grounding": "mixed_memory_and_checks",
            "offline_uncertainty": 0.90,
            "pending_checks": [
                {
                    "id": "c1",
                    "query": "latest stable Kotlin version",
                    "check_type": "version_or_api",
                    "invalidation_scope": "slot_fill",
                    "model_uncertainty": 0.90,
                }
            ],
            "draft_markdown": (
                "As of my offline knowledge, the latest stable Kotlin release I know is 2.1, "
                "though I'll need to check online to be sure."
            ),
        }
        res = validate_offline_draft(payload)
        self.assertTrue(res.is_valid, msg=res)

    def test_rejects_orphaned_non_static_check(self) -> None:
        payload = {
            "schema_version": "1.0",
            "draft_markdown": "Everything is done offline.",
            "answer_grounding": "deferred_to_checks",
            "offline_uncertainty": 0.8,
            "pending_checks": [
                {
                    "id": "c1",
                    "query": "latest python version",
                    "check_type": "version_or_api",
                    "invalidation_scope": "slot_fill",
                    "model_uncertainty": 0.8,
                }
            ],
        }
        res = validate_offline_draft(payload)
        self.assertFalse(res.semantic_valid)

    def test_rejects_user_text_only_when_pending_checks_non_empty(self) -> None:
        payload = {
            "schema_version": "1.0",
            "draft_markdown": "Rate: {{check:c1}}.",
            "answer_grounding": "user_text_only",
            "offline_uncertainty": 0.9,
            "pending_checks": [
                {
                    "id": "c1",
                    "query": "current ECB rate",
                    "check_type": "live_fact",
                    "invalidation_scope": "slot_fill",
                    "model_uncertainty": 0.9,
                }
            ],
        }
        res = validate_offline_draft(payload)
        self.assertFalse(res.semantic_valid)

    def test_rejects_bool_uncertainty_and_extra_keys(self) -> None:
        payload = {
            "schema_version": "1.0",
            "draft_markdown": "Value: {{check:c1}}",
            "answer_grounding": "deferred_to_checks",
            "offline_uncertainty": True,
            "pending_checks": [
                {
                    "id": "c1",
                    "query": "latest release",
                    "check_type": "live_fact",
                    "invalidation_scope": "slot_fill",
                    "model_uncertainty": 0.9,
                }
            ],
            "unexpected": 123,
        }
        res = validate_offline_draft(payload)
        self.assertFalse(res.schema_valid)
        self.assertFalse(res.is_valid)


class TestReconciliationContract(unittest.TestCase):
    def test_valid_slot_fill_reconciliation(self) -> None:
        payload = {
            "schema_version": "1.0",
            "status": "updated_slots",
            "updated_markdown": "Current ECB rate is 2.50%.",
            "changes": [
                {
                    "check_id": "c1",
                    "outcome": "filled",
                    "summary": "Filled ECB deposit rate as 2.50%.",
                    "source_urls": ["https://www.ecb.europa.eu/"],
                }
            ],
            "unresolved_check_ids": [],
        }
        res = validate_reconciliation(payload, expected_check_ids={"c1"})
        self.assertTrue(res.is_valid, msg=res)

    def test_rejects_leftover_resolved_placeholder(self) -> None:
        payload = {
            "schema_version": "1.0",
            "status": "updated_slots",
            "updated_markdown": "Still forgot {{check:c1}}.",
            "changes": [
                {"check_id": "c1", "outcome": "filled", "summary": "Filled c1."}
            ],
            "unresolved_check_ids": [],
        }
        res = validate_reconciliation(payload, expected_check_ids={"c1"})
        self.assertFalse(res.semantic_valid)

    def test_allows_placeholder_for_unresolved_check_when_partially_resolved(self) -> None:
        payload = {
            "schema_version": "1.0",
            "status": "partially_resolved",
            "updated_markdown": "Rate is 1.07. Weather still pending: {{check:c2}}.",
            "changes": [
                {"check_id": "c1", "outcome": "filled", "summary": "Filled rate 1.07."}
            ],
            "unresolved_check_ids": ["c2"],
        }
        res = validate_reconciliation(payload, expected_check_ids={"c1", "c2"})
        self.assertTrue(res.is_valid, msg=res)

    def test_enforces_status_on_premise_invalidation(self) -> None:
        payload = {
            "schema_version": "1.0",
            "status": "updated_slots",
            "updated_markdown": "The venue is permanently closed.",
            "changes": [
                {
                    "check_id": "c1",
                    "outcome": "premise_invalidated",
                    "summary": "Venue closed permanently.",
                }
            ],
            "unresolved_check_ids": [],
        }
        res = validate_reconciliation(payload, expected_check_ids={"c1"})
        self.assertFalse(res.semantic_valid)

    def test_rejects_partially_resolved_with_empty_unresolved_ids(self) -> None:
        payload = {
            "schema_version": "1.0",
            "status": "partially_resolved",
            "updated_markdown": "Current ECB rate is 2.25%.",
            "changes": [
                {"check_id": "c1", "outcome": "filled", "summary": "Filled rate 2.25%."}
            ],
            "unresolved_check_ids": [],
        }
        res = validate_reconciliation(payload, expected_check_ids={"c1"})
        self.assertFalse(res.semantic_valid)
        self.assertFalse(res.is_valid)

    def test_draft_schema_and_canonicalizer_use_plan_first_key_order(self) -> None:
        expected_order = [
            "schema_version",
            "answer_grounding",
            "offline_uncertainty",
            "pending_checks",
            "draft_markdown",
        ]
        schema = get_contract_json_schema("draft")
        self.assertEqual(schema["required"], expected_order)
        self.assertEqual(list(schema["properties"].keys()), expected_order)

        ordered = canonicalize_offline_draft_dict(
            {
                "draft_markdown": "Current rate: {{check:c1}}.",
                "pending_checks": [],
                "offline_uncertainty": 0.05,
                "answer_grounding": "user_text_only",
                "schema_version": "1.0",
            }
        )
        self.assertEqual(list(ordered.keys()), expected_order)


if __name__ == "__main__":
    unittest.main()
