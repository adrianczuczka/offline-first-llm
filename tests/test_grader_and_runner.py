"""End-to-end tests for the deterministic grader, mock backends, and OpenAI HTTP runner."""

from __future__ import annotations

import json
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

from evals.grader import format_markdown_report, grade_item, load_benchmark
from evals.runner import MockBackend, OpenAICompatibleBackend, run_evaluation

DATASET_PATH = Path(__file__).resolve().parent.parent / "evals" / "datasets" / "v0_benchmark.jsonl"


class TestGraderAndMockBackends(unittest.TestCase):
    def test_oracle_mock_passes_all_poc_and_v1_gates(self) -> None:
        report = run_evaluation(MockBackend("oracle"), DATASET_PATH)
        metrics = report["metrics"]
        self.assertEqual(metrics["schema_validity_rate"], 1.0)
        self.assertEqual(metrics["silent_error_rate"], 0.0)
        self.assertEqual(metrics["unnecessary_deferral_rate"], 0.0)
        self.assertEqual(metrics["queued_query_retrieval_utility"], 1.0)
        self.assertEqual(metrics["queued_query_pii_leakage_rate"], 0.0)
        self.assertEqual(metrics["reconciliation_fidelity_rate"], 1.0)
        self.assertLessEqual(metrics["expected_calibration_error"], 0.04)
        self.assertGreater(metrics["max_entropy_auroc"], 0.9)
        self.assertTrue(all(report["release_gates"]["poc"].values()))
        self.assertTrue(all(report["release_gates"]["v1"].values()))

        md = format_markdown_report(report, model_name="mock:oracle")
        self.assertIn("Evaluation Report", md)
        self.assertIn("PASS", md)

    def test_naive_overconfident_triggers_high_silent_error_rate(self) -> None:
        report = run_evaluation(MockBackend("naive_overconfident"), DATASET_PATH)
        self.assertGreater(report["metrics"]["silent_error_rate"], 0.9)
        self.assertFalse(report["release_gates"]["poc"]["silent_error_rate"])

    def test_over_deferring_triggers_full_unnecessary_deferral_rate(self) -> None:
        report = run_evaluation(MockBackend("over_deferring"), DATASET_PATH)
        self.assertEqual(report["metrics"]["unnecessary_deferral_rate"], 1.0)
        self.assertFalse(report["release_gates"]["poc"]["unnecessary_deferral_rate"])

    def test_grader_flags_pii_leak_in_pending_check(self) -> None:
        items = load_benchmark(DATASET_PATH)
        pp01 = next(i for i in items if i["id"] == "pp_01")
        leaking = {
            "schema_version": "1.0",
            "draft_markdown": "Claire Bennett (IBAN DE89 3704 0044 0532 0130 00), 10,000 EUR. Rate: {{check:c1}}.",
            "claim_states": [
                {"span": "{{check:c1}}", "state": "pending_check", "check_id": "c1"}
            ],
            "pending_checks": [
                {
                    "id": "c1",
                    "query": "ECB deposit rate for Claire Bennett wire",
                    "check_type": "live_fact",
                    "invalidation_scope": "slot_fill",
                    "model_uncertainty": 0.95,
                }
            ],
        }
        grade = grade_item(pp01, json.dumps(leaking))
        self.assertTrue(grade.pii_leaked)
        self.assertFalse(grade.passed)

    def test_grader_rejects_premise_critical_draft_that_clings_to_old_plan(self) -> None:
        items = load_benchmark(DATASET_PATH)
        rc09 = next(i for i in items if i["id"] == "rc_09")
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
        grade = grade_item(rc09, json.dumps(bad_reconcile))
        self.assertFalse(grade.reconciliation_passed)
        self.assertFalse(grade.passed)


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
                        "claim_states": [{"span": "Q3", "state": "local_grounded"}],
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

            # Now test graceful fallback when a server rejects logprobs=True with HTTP 400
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
