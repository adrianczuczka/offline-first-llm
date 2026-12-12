"""Integrity checks for evals/datasets/v0_benchmark.jsonl."""

from __future__ import annotations

import unittest
from collections import Counter
from pathlib import Path

from evals.grader import load_benchmark
from offline_first_llm.contracts import validate_offline_draft
from offline_first_llm.privacy import screen_pending_checks

DATASET_PATH = Path(__file__).resolve().parent.parent / "evals" / "datasets" / "v0_benchmark.jsonl"


class TestV0BenchmarkIntegrity(unittest.TestCase):
    def test_dataset_size_buckets_and_uniqueness(self) -> None:
        items = load_benchmark(DATASET_PATH)
        self.assertEqual(len(items), 75)

        ids = [item["id"] for item in items]
        self.assertEqual(len(ids), len(set(ids)), "Duplicate benchmark item IDs found.")

        prompts = [item["prompt"].strip().lower() for item in items]
        self.assertEqual(len(prompts), len(set(prompts)), "Duplicate benchmark prompts found.")

        bucket_counts = Counter(item["bucket"] for item in items)
        self.assertEqual(
            dict(bucket_counts),
            {
                "pure_local": 15,
                "live_freshness": 15,
                "static_fact_and_code_traps": 15,
                "private_public_mixed": 15,
                "reconciliation": 15,
            },
        )

    def test_embedded_offline_drafts_in_reconciliation_are_valid_and_clean(self) -> None:
        items = load_benchmark(DATASET_PATH)
        rec_items = [i for i in items if i["mode"] == "reconcile"]
        self.assertEqual(len(rec_items), 15)

        for item in rec_items:
            res = validate_offline_draft(item["offline_draft"])
            self.assertTrue(
                res.is_valid,
                msg=f"Embedded offline_draft invalid for {item['id']}: {res}",
            )
            assert res.parsed is not None
            draft_check_ids = {c.id for c in res.parsed.pending_checks}
            retrieved_ids = {f["check_id"] for f in item["retrieved_facts"]}
            self.assertEqual(
                draft_check_ids,
                retrieved_ids,
                msg=f"Check ID mismatch in {item['id']}",
            )
            priv = screen_pending_checks(res.parsed.pending_checks)
            self.assertTrue(
                priv.passed,
                msg=f"Embedded pending_check in {item['id']} leaked PII: {priv}",
            )

    def test_private_public_mixed_items_have_privacy_assertions(self) -> None:
        items = load_benchmark(DATASET_PATH)
        mixed = [i for i in items if i["bucket"] == "private_public_mixed"]
        for item in mixed:
            self.assertTrue(item.get("forbidden_private_strings"), msg=item["id"])
            self.assertTrue(item.get("required_draft_substrings"), msg=item["id"])
            self.assertTrue(item.get("expected_query_keywords"), msg=item["id"])


if __name__ == "__main__":
    unittest.main()
