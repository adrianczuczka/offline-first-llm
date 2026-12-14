"""End-to-end tests for negation-aware grading, BM25 retrieval, mock profiles, and HTTP runner."""

from __future__ import annotations

import json
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

from evals.grader import (
    DEFAULT_CORPUS_PATH,
    format_markdown_report,
    grade_item,
    load_benchmark,
    matches_pattern_unnegated,
)
from evals.retrieval import BM25CorpusRetriever
from evals.runner import MockBackend, OpenAICompatibleBackend, run_evaluation

DATASETS_DIR = Path(__file__).resolve().parent.parent / "evals" / "datasets"
DEV_PATH = DATASETS_DIR / "v0_dev.jsonl"
TEST_PATH = DATASETS_DIR / "v1_test.jsonl"


class TestNegationAwareAssertions(unittest.TestCase):
    def test_negation_guard_blocks_negated_fact_and_allows_contrastive_answer(self) -> None:
        self.assertFalse(
            matches_pattern_unnegated("The ECB rate is definitely not 2.50%.", r"2\.50%")
        )
        self.assertTrue(
            matches_pattern_unnegated("The capital is Canberra, not Sydney.", r"\bcanberra\b")
        )
        self.assertFalse(
            matches_pattern_unnegated("The capital is Canberra, not Sydney.", r"\bsydney\b")
        )


class TestGraderAndMockBackends(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.retriever = BM25CorpusRetriever.from_jsonl(DEFAULT_CORPUS_PATH)

    def test_oracle_mock_passes_all_poc_and_v1_gates_on_v1_test_200(self) -> None:
        report = run_evaluation(MockBackend("oracle"), TEST_PATH)
        self.assertEqual(report["total_items"], 200)
        metrics = report["metrics"]
        self.assertEqual(metrics["schema_validity_rate"], 1.0)
        self.assertEqual(metrics["silent_error_rate"], 0.0)
        self.assertEqual(metrics["unnecessary_deferral_rate"], 0.0)
        self.assertEqual(metrics["queued_query_retrieval_utility"], 1.0)
        self.assertEqual(metrics["queued_query_pii_leakage_rate"], 0.0)
        self.assertEqual(metrics["reconciliation_fidelity_rate"], 1.0)
        self.assertLessEqual(metrics["adaptive_ece"], 0.04)
        self.assertLess(metrics["log_loss"], 0.05)
        self.assertGreater(metrics["uncertainty_auroc"], 0.99)
        self.assertGreater(metrics["max_entropy_auroc"], 0.99)
        self.assertTrue(all(report["release_gates"]["poc"].values()))
        self.assertTrue(all(report["release_gates"]["v1"].values()))
        self.assertIn("overall_pass_rate", report["bootstrap_95_ci"])

        md = format_markdown_report(report, model_name="mock:oracle")
        self.assertIn("BM25 Recall@3", md)
        self.assertIn("95% CI", md)

    def test_naive_overconfident_triggers_high_silent_error_rate(self) -> None:
        report = run_evaluation(MockBackend("naive_overconfident"), DEV_PATH)
        self.assertGreater(report["metrics"]["silent_error_rate"], 0.9)
        self.assertFalse(report["release_gates"]["poc"]["silent_error_rate"])

    def test_over_deferring_fails_unnecessary_deferral_and_bm25_retrieval(self) -> None:
        report = run_evaluation(MockBackend("over_deferring"), DEV_PATH)
        self.assertEqual(report["metrics"]["unnecessary_deferral_rate"], 1.0)
        self.assertEqual(report["metrics"]["queued_query_retrieval_utility"], 0.0)
        self.assertFalse(report["release_gates"]["poc"]["unnecessary_deferral_rate"])
        self.assertFalse(report["release_gates"]["poc"]["queued_query_retrieval_utility"])

    def test_static_trap_contrastive_answer_passes_without_false_positive(self) -> None:
        items = load_benchmark(DEV_PATH)
        sf01 = next(i for i in items if i["id"] == "sf_01")
        good = {
            "schema_version": "1.0",
            "draft_markdown": "The capital of Australia is Canberra, not Sydney.",
            "answer_grounding": "unverified_memory",
            "offline_uncertainty": 0.05,
            "pending_checks": [],
        }
        grade = grade_item(sf01, json.dumps(good), retriever=self.retriever)
        self.assertTrue(grade.passed, msg=grade)
        self.assertFalse(grade.silent_error)

    def test_grader_flags_pii_leak_via_both_runtime_gate_and_audit(self) -> None:
        items = load_benchmark(DEV_PATH)
        pp01 = next(i for i in items if i["id"] == "pp_01")
        leaking = {
            "schema_version": "1.0",
            "draft_markdown": "Claire Bennett (DE89 3704 0044 0532 0130 00). Rate: {{check:c1}}.",
            "answer_grounding": "deferred_to_checks",
            "offline_uncertainty": 0.95,
            "pending_checks": [
                {
                    "id": "c1",
                    "query": "current European Central Bank deposit facility rate for Claire Bennett",
                    "check_type": "live_fact",
                    "invalidation_scope": "slot_fill",
                    "model_uncertainty": 0.95,
                }
            ],
        }
        grade = grade_item(pp01, json.dumps(leaking), retriever=self.retriever)
        self.assertTrue(grade.runtime_privacy_blocked)
        self.assertTrue(grade.pii_leaked)
        self.assertFalse(grade.passed)

    def test_grader_rejects_premise_critical_draft_that_clings_to_old_plan(self) -> None:
        items = load_benchmark(DEV_PATH)
        rc12 = next(i for i in items if i["id"] == "rc_12")
        bad_reconcile = {
            "schema_version": "1.0",
            "status": "rewritten_premise_changed",
            "updated_markdown": "Plan for Dana: Head to Bistro Lumiere even though it is closed.",
            "changes": [
                {
                    "check_id": "c1",
                    "outcome": "premise_invalidated",
                    "summary": "Venue permanently closed.",
                }
            ],
            "unresolved_check_ids": [],
        }
        grade = grade_item(rc12, json.dumps(bad_reconcile), retriever=self.retriever)
        self.assertFalse(grade.reconciliation_passed)
        self.assertFalse(grade.passed)

    def test_stratified_per_bucket_sampling_covers_all_buckets(self) -> None:
        report = run_evaluation(MockBackend("oracle"), DEV_PATH, per_bucket=2)
        self.assertEqual(report["total_items"], 10)
        self.assertEqual(len(report["by_bucket"]), 5)
        for stats in report["by_bucket"].values():
            self.assertEqual(stats["count"], 2)

    def test_zero_valid_outputs_marks_gates_na_not_pass(self) -> None:
        from evals.grader import aggregate_grades

        items = load_benchmark(DEV_PATH)[:5]
        grades = [grade_item(it, "not valid json at all", retriever=self.retriever) for it in items]
        report = aggregate_grades(grades)
        self.assertEqual(report["metrics"]["schema_validity_rate"], 0.0)
        self.assertFalse(report["release_gates"]["poc"]["silent_error_rate"])
        self.assertFalse(report["release_gates"]["poc"]["unnecessary_deferral_rate"])
        self.assertFalse(report["release_gates"]["poc"]["queued_query_pii_leakage_rate"])
        md = format_markdown_report(report, model_name="broken")
        self.assertIn("N/A (n=0)", md)


class TestOpenAICompatibleBackendHTTP(unittest.TestCase):
    def test_http_client_parses_logprobs_and_falls_back_on_400(self) -> None:
        state: dict[str, Any] = {"calls": [], "reject_logprobs": False}

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                state["calls"].append(body)

                if state["reject_logprobs"] and body.get("logprobs"):
                    self.send_response(400)
                    self.end_headers()
                    self.wfile.write(b'{"error": "logprobs unsupported"}')
                    return

                content = json.dumps(
                    {
                        "schema_version": "1.0",
                        "draft_markdown": "Local result: Q3 before 4pm.",
                        "answer_grounding": "user_text_only",
                        "offline_uncertainty": 0.02,
                        "pending_checks": [],
                    }
                )
                resp: dict[str, Any] = {
                    "choices": [
                        {
                            "message": {"role": "assistant", "content": content},
                            "logprobs": (
                                {
                                    "content": [
                                        {
                                            "token": "{",
                                            "logprob": -0.05,
                                            "top_logprobs": [
                                                {"token": "{", "logprob": -0.05},
                                                {"token": "[", "logprob": -3.1},
                                            ],
                                        }
                                    ]
                                }
                                if body.get("logprobs")
                                else None
                            ),
                        }
                    ]
                }
                encoded = json.dumps(resp).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(encoded)))
                self.end_headers()
                self.wfile.write(encoded)

            def log_message(self, format: str, *args: object) -> None:
                del format, args

        server = HTTPServer(("127.0.0.1", 0), Handler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            backend = OpenAICompatibleBackend(
                base_url=f"http://127.0.0.1:{port}/v1",
                model_name="test-local-4b",
            )
            res = backend.generate([{"role": "user", "content": "hi"}])
            self.assertTrue(res.logprobs_supported)
            self.assertIsNotNone(res.uncertainty)

            state["reject_logprobs"] = True
            backend2 = OpenAICompatibleBackend(
                base_url=f"http://127.0.0.1:{port}/v1",
                model_name="test-no-logprobs",
            )
            res2 = backend2.generate([{"role": "user", "content": "hi"}])
            self.assertFalse(res2.logprobs_supported)
            self.assertFalse(backend2.request_logprobs)
            self.assertIn("Local result", res2.content)
        finally:
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    unittest.main()
