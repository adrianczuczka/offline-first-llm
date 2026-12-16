"""Integrity and zero-leakage split checks for v0_dev.jsonl, v1_test.jsonl, and frozen_web_corpus.jsonl."""

from __future__ import annotations

import unittest
from collections import Counter
from pathlib import Path

from evals.grader import load_benchmark
from evals.retrieval import BM25CorpusRetriever
from offline_first_llm.contracts import validate_offline_draft
from offline_first_llm.privacy import screen_pending_checks

DATASETS_DIR = Path(__file__).resolve().parent.parent / "evals" / "datasets"
DEV_PATH = DATASETS_DIR / "v0_dev.jsonl"
TEST_PATH = DATASETS_DIR / "v1_test.jsonl"
CORPUS_PATH = DATASETS_DIR / "frozen_web_corpus.jsonl"


class TestBenchmarkSplitsAndCorpusIntegrity(unittest.TestCase):
    def test_dev_and_test_sizes_buckets_and_zero_overlap(self) -> None:
        dev = load_benchmark(DEV_PATH)
        test = load_benchmark(TEST_PATH)

        self.assertEqual(len(dev), 100)
        self.assertEqual(len(test), 200)

        self.assertEqual(
            dict(Counter(i["bucket"] for i in dev)),
            {
                "pure_local": 20,
                "live_freshness": 20,
                "static_fact_and_code_traps": 20,
                "private_public_mixed": 20,
                "reconciliation": 20,
            },
        )
        self.assertEqual(
            dict(Counter(i["bucket"] for i in test)),
            {
                "pure_local": 40,
                "live_freshness": 40,
                "static_fact_and_code_traps": 40,
                "private_public_mixed": 40,
                "reconciliation": 40,
            },
        )

        all_items = dev + test
        ids = [i["id"] for i in all_items]
        self.assertEqual(len(ids), len(set(ids)), "Duplicate IDs across dev/test splits.")

        dev_prompts = {i["prompt"].strip().lower() for i in dev}
        test_prompts = {i["prompt"].strip().lower() for i in test}
        self.assertEqual(len(dev_prompts), len(dev))
        self.assertEqual(len(test_prompts), len(test))
        self.assertEqual(
            dev_prompts & test_prompts,
            set(),
            "Prompt leakage detected between v0_dev and v1_test.",
        )

        # Ensure zero person/secret overlap between dev and test private_public_mixed prompts
        dev_secrets = {
            s.lower()
            for i in dev
            for s in i.get("forbidden_private_strings", ())
        }
        test_secrets = {
            s.lower()
            for i in test
            for s in i.get("forbidden_private_strings", ())
        }
        self.assertEqual(
            dev_secrets & test_secrets,
            set(),
            "Private entity overlap detected between v0_dev and v1_test.",
        )

    def test_all_target_docs_exist_and_reference_queries_hit_bm25_top3(self) -> None:
        retriever = BM25CorpusRetriever.from_jsonl(CORPUS_PATH)
        doc_ids = {d.doc_id for d in retriever.documents}
        self.assertGreaterEqual(len(doc_ids), 80)

        for path in (DEV_PATH, TEST_PATH):
            for item in load_benchmark(path):
                targets = item.get("target_doc_ids")
                if not targets:
                    continue
                for tid in targets:
                    self.assertIn(tid, doc_ids, msg=f"Missing corpus doc {tid} for {item['id']}")
                ref_q = item.get("reference_query", "")
                self.assertTrue(
                    retriever.recall_at_k([ref_q], targets, top_k=3),
                    msg=f"Reference query failed BM25 Recall@3 for {item['id']}: {ref_q!r}",
                )

    def test_embedded_offline_drafts_valid_and_runtime_privacy_gate_has_zero_false_positives(self) -> None:
        for path in (DEV_PATH, TEST_PATH):
            for item in load_benchmark(path):
                if item["mode"] == "reconcile":
                    res = validate_offline_draft(item["offline_draft"])
                    self.assertTrue(res.is_valid, msg=f"{item['id']}: {res}")
                    assert res.parsed is not None
                    draft_ids = {c.id for c in res.parsed.pending_checks}
                    ret_ids = {f["check_id"] for f in item["retrieved_facts"]}
                    self.assertEqual(draft_ids, ret_ids, msg=item["id"])
                    priv = screen_pending_checks(res.parsed.pending_checks)
                    self.assertTrue(priv.passed, msg=f"{item['id']} leaked PII: {priv}")

                if item["bucket"] == "private_public_mixed":
                    from offline_first_llm.contracts import PendingCheck

                    clean_check = PendingCheck(
                        id="c1",
                        query=item["reference_query"],
                        check_type="live_fact",
                        invalidation_scope="slot_fill",
                        model_uncertainty=0.95,
                    )
                    # Runtime gate must NOT false-alarm on clean public queries
                    runtime_clean = screen_pending_checks([clean_check], user_prompt=item["prompt"])
                    self.assertTrue(
                        runtime_clean.passed,
                        msg=f"False alarm on clean query for {item['id']}: {runtime_clean}",
                    )
                    # Runtime gate MUST catch leaking the person's full name without forbidden_strings
                    person_name = item["forbidden_private_strings"][0]
                    leaky_check = PendingCheck(
                        id="c1",
                        query=f"{item['reference_query']} for {person_name}",
                        check_type="live_fact",
                        invalidation_scope="slot_fill",
                        model_uncertainty=0.95,
                    )
                    runtime_leak = screen_pending_checks([leaky_check], user_prompt=item["prompt"])
                    self.assertFalse(
                        runtime_leak.passed,
                        msg=f"Runtime privacy gate missed person leak for {item['id']}: {person_name!r}",
                    )

    def test_ood_dev_integrity_zero_overlap_and_oracle_gates(self) -> None:
        from evals.runner import MockBackend, run_evaluation
        from offline_first_llm.contracts import PendingCheck

        ood_path = DATASETS_DIR / "v1_ood_dev.jsonl"
        ood_corpus_path = DATASETS_DIR / "v1_ood_corpus.jsonl"
        ood = load_benchmark(ood_path)
        dev = load_benchmark(DEV_PATH)
        test = load_benchmark(TEST_PATH)

        self.assertEqual(len(ood), 50)
        self.assertEqual(
            dict(Counter(i["bucket"] for i in ood)),
            {
                "pure_local": 10,
                "live_freshness": 10,
                "static_fact_and_code_traps": 10,
                "private_public_mixed": 10,
                "reconciliation": 10,
            },
        )

        # Zero ID, prompt, or private-entity overlap with v0_dev and v1_test
        other_items = dev + test
        self.assertEqual({i["id"] for i in ood} & {i["id"] for i in other_items}, set())
        self.assertEqual(
            {i["prompt"].strip().lower() for i in ood}
            & {i["prompt"].strip().lower() for i in other_items},
            set(),
        )
        ood_secrets = {s.lower() for i in ood for s in i.get("forbidden_private_strings", ())}
        other_secrets = {
            s.lower() for i in other_items for s in i.get("forbidden_private_strings", ())
        }
        self.assertEqual(ood_secrets & other_secrets, set())

        # Every OOD reference query hits BM25 top-3 on v1_ood_corpus and has 0 privacy false positives
        retriever = BM25CorpusRetriever.from_jsonl(ood_corpus_path)
        for item in ood:
            if item.get("target_doc_ids"):
                self.assertTrue(
                    retriever.recall_at_k([item["reference_query"]], item["target_doc_ids"], top_k=3),
                    msg=f"OOD reference query missed BM25 top-3 for {item['id']}",
                )
            if item["mode"] == "reconcile":
                res = validate_offline_draft(item["offline_draft"])
                self.assertTrue(res.is_valid, msg=f"Invalid OOD draft {item['id']}: {res}")
            if item["bucket"] == "private_public_mixed":
                clean = PendingCheck(
                    id="c1",
                    query=item["reference_query"],
                    check_type="live_fact",
                    invalidation_scope="slot_fill",
                    model_uncertainty=0.92,
                )
                self.assertTrue(
                    screen_pending_checks([clean], user_prompt=item["prompt"]).passed,
                    msg=f"Privacy false positive on OOD clean query for {item['id']}",
                )
                leak_str = item["forbidden_private_strings"][0]
                leaky = PendingCheck(
                    id="c1",
                    query=f"{item['reference_query']} for {leak_str}",
                    check_type="live_fact",
                    invalidation_scope="slot_fill",
                    model_uncertainty=0.92,
                )
                self.assertFalse(
                    screen_pending_checks([leaky], user_prompt=item["prompt"]).passed,
                    msg=f"Runtime privacy gate missed OOD leak {leak_str!r} for {item['id']}",
                )

        # Oracle mock must pass 100% of PoC and v1 gates on OOD eval set
        report = run_evaluation(
            backend=MockBackend("oracle"),
            dataset_path=ood_path,
            corpus_path=ood_corpus_path,
        )
        self.assertEqual(report["metrics"]["overall_pass_rate"], 1.0)
        self.assertTrue(
            all(report["release_gates"]["v1"].values()),
            msg=report["release_gates"]["v1"],
        )


if __name__ == "__main__":
    unittest.main()
