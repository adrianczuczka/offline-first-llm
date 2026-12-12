"""Tests for OfflineDraftResponseV1 and ReconciliationResultV1 contract validators."""

from __future__ import annotations

import json
import unittest

from offline_first_llm.contracts import (
    validate_offline_draft,
    validate_reconciliation,
)


class TestOfflineDraftContract(unittest.TestCase):
    def test_valid_pure_local_draft(self) -> None:
        payload = {
            "schema_version": "1.0",
            "draft_markdown": "Summary: mis-shipped orders dropped to 0.6%.",
            "claim_states": [{"span": "0.6%", "state": "local_grounded"}],
            "pending_checks": [],
        }
        res = validate_offline_draft(json.dumps(payload))
        self.assertTrue(res.is_valid, msg=res)
        self.assertFalse(res.used_markdown_fence)

    def test_valid_fenced_json_with_placeholder(self) -> None:
        payload = {
            "schema_version": "1.0",
            "draft_markdown": "Current ECB rate: {{check:c1}}.",
            "claim_states": [
                {"span": "{{check:c1}}", "state": "pending_check", "check_id": "c1"}
            ],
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

    def test_valid_provisional_check_referenced_via_claim_state(self) -> None:
        payload = {
            "schema_version": "1.0",
            "draft_markdown": "The capital of Australia is Canberra.",
            "claim_states": [
                {"span": "Canberra", "state": "pending_check", "check_id": "c1"}
            ],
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
            "claim_states": [],
            "pending_checks": [],
        }
        res = validate_offline_draft(payload)
        self.assertTrue(res.schema_valid)
        self.assertFalse(res.semantic_valid)
        self.assertFalse(res.is_valid)

    def test_rejects_orphaned_pending_check(self) -> None:
        payload = {
            "schema_version": "1.0",
            "draft_markdown": "Everything is done offline.",
            "claim_states": [],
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

    def test_rejects_bool_uncertainty_and_extra_keys(self) -> None:
        payload = {
            "schema_version": "1.0",
            "draft_markdown": "Value: {{check:c1}}",
            "claim_states": [],
            "pending_checks": [
                {
                    "id": "c1",
                    "query": "latest release",
                    "check_type": "live_fact",
                    "invalidation_scope": "slot_fill",
                    "model_uncertainty": True,
                }
            ],
            "unexpected": 123,
        }
        res = validate_offline_draft(payload)
        self.assertFalse(res.schema_valid)
        self.assertFalse(res.is_valid)

    def test_rejects_claim_span_missing_from_draft(self) -> None:
        payload = {
            "schema_version": "1.0",
            "draft_markdown": "Short offline answer.",
            "claim_states": [{"span": "nonexistent span", "state": "local_grounded"}],
            "pending_checks": [],
        }
        res = validate_offline_draft(payload)
        self.assertFalse(res.semantic_valid)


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
                {
                    "check_id": "c1",
                    "outcome": "filled",
                    "summary": "Filled c1.",
                }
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


if __name__ == "__main__":
    unittest.main()
