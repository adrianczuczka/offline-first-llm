"""Unit tests for Phase 4 JSON Schema grammar decoding, < 1 ms calibrator, and hardened privacy gate."""

from __future__ import annotations

import json
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

from calibration.fit_calibrator import main as fit_calibrator_main
from evals.runner import MockBackend, OpenAICompatibleBackend, run_evaluation
from offline_first_llm.calibration import (
    CalibratedUncertaintyScorer,
    evaluate_calibrator_cv,
    extract_calibration_features,
    fit_logistic_calibrator,
)
from offline_first_llm.contracts import (
    OfflineDraftResponse,
    PendingCheck,
    build_response_format_json_schema,
)
from offline_first_llm.privacy import (
    check_query_privacy,
    extract_prompt_private_candidates,
    gate_pending_checks,
)
from offline_first_llm.uncertainty import UncertaintyStats


class TestJsonSchemaConstrainedDecoding(unittest.TestCase):
    def test_response_format_json_schema_structure(self) -> None:
        draft_rf = build_response_format_json_schema("draft")
        self.assertEqual(draft_rf["type"], "json_schema")
        self.assertTrue(draft_rf["json_schema"]["strict"])
        schema = draft_rf["json_schema"]["schema"]
        self.assertEqual(schema["properties"]["schema_version"]["enum"], ["1.0"])
        self.assertNotIn("$schema", schema)
        self.assertIn("slot_fill", schema["properties"]["pending_checks"]["items"]["properties"]["invalidation_scope"]["enum"])

        rec_rf = build_response_format_json_schema("reconcile")
        self.assertEqual(rec_rf["json_schema"]["name"], "reconciliation_v1")
        rec_schema = rec_rf["json_schema"]["schema"]
        self.assertNotIn("format", rec_schema["properties"]["changes"]["items"]["properties"]["source_urls"]["items"])

    def test_openai_backend_sends_json_schema_and_falls_back_on_400(self) -> None:
        seen_payloads: list[dict[str, Any]] = []

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                return

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                seen_payloads.append(body)
                rf = body.get("response_format")
                if isinstance(rf, dict) and rf.get("type") == "json_schema":
                    self.send_response(400)
                    self.end_headers()
                    self.wfile.write(b'{"error": "json_schema unsupported"}')
                    return
                resp = {
                    "choices": [
                        {
                            "message": {
                                "content": json.dumps(
                                    {
                                        "schema_version": "1.0",
                                        "draft_markdown": "Local answer.",
                                        "answer_grounding": "user_text_only",
                                        "offline_uncertainty": 0.02,
                                        "pending_checks": [],
                                    }
                                )
                            }
                        }
                    ]
                }
                encoded = json.dumps(resp).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(encoded)))
                self.end_headers()
                self.wfile.write(encoded)

        server = HTTPServer(("127.0.0.1", 0), Handler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            backend = OpenAICompatibleBackend(
                base_url=f"http://127.0.0.1:{port}/v1",
                model_name="test-model",
                request_logprobs=False,
                json_mode=True,
                json_schema=True,
            )
            res = backend.generate(
                [{"role": "user", "content": "hi"}],
                item={"mode": "draft"},
            )
            self.assertIn("Local answer", res.content)
            self.assertEqual(len(seen_payloads), 2)
            self.assertEqual(seen_payloads[0]["response_format"]["type"], "json_schema")
            self.assertEqual(seen_payloads[1]["response_format"]["type"], "json_object")
            self.assertFalse(backend.json_schema)
        finally:
            server.shutdown()
            server.server_close()


class TestCompanionCalibrator(unittest.TestCase):
    def _build_miscalibrated_dataset(self) -> tuple[list[dict[str, float]], list[int], list[float]]:
        rows: list[dict[str, float]] = []
        labels: list[int] = []
        raw_probs: list[float] = []
        for idx in range(60):
            needs_check = 1 if idx % 2 == 0 else 0
            # Simulate an overconfident model that emits 0.10-0.25 even on deferred turns
            raw_p = 0.22 if needs_check else 0.05
            checks = (
                (
                    PendingCheck(
                        id="c1",
                        query="current ECB deposit rate",
                        check_type="live_fact",
                        invalidation_scope="slot_fill",
                        model_uncertainty=0.85,
                    ),
                )
                if needs_check
                else ()
            )
            draft = OfflineDraftResponse(
                schema_version="1.0",
                draft_markdown="Waiting: {{check:c1}}" if needs_check else "Local reply.",
                answer_grounding="deferred_to_checks" if needs_check else "user_text_only",
                offline_uncertainty=raw_p,
                pending_checks=checks,
            )
            unc = UncertaintyStats(
                token_count=24,
                mean_nll=0.3 if needs_check else 0.05,
                prefix8_nll=0.3 if needs_check else 0.05,
                mean_entropy=0.6 if needs_check else 0.08,
                prefix8_entropy=0.55 if needs_check else 0.07,
                max_entropy=0.95 if needs_check else 0.15,
                p90_entropy=0.80 if needs_check else 0.12,
            )
            feats = extract_calibration_features(
                draft=draft,
                user_prompt="What is today's ECB rate?" if needs_check else "Fix this typo.",
                uncertainty=unc,
            )
            rows.append(feats)
            labels.append(needs_check)
            raw_probs.append(raw_p)
        return rows, labels, raw_probs

    def test_oof_cv_improves_ece_brier_and_runs_under_one_ms(self) -> None:
        rows, labels, raw_probs = self._build_miscalibrated_dataset()
        cv = evaluate_calibrator_cv(rows, labels, raw_probs, k_folds=5, seed=7)
        self.assertLess(cv["oof_calibrated_metrics"]["adaptive_ece"], cv["raw_metrics"]["adaptive_ece"])
        self.assertLess(cv["oof_calibrated_metrics"]["brier_score"], cv["raw_metrics"]["brier_score"])
        self.assertLess(cv["oof_calibrated_metrics"]["log_loss"], cv["raw_metrics"]["log_loss"])
        self.assertLess(cv["avg_inference_latency_ms"], 1.0)

        calibrator: CalibratedUncertaintyScorer = cv["calibrator"]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "calibrator.json"
            calibrator.save_json(path)
            loaded = CalibratedUncertaintyScorer.from_json(path)
            for row in rows[:5]:
                self.assertAlmostEqual(
                    calibrator.predict_proba_from_features(row),
                    loaded.predict_proba_from_features(row),
                    places=6,
                )

    def test_fit_calibrator_cli_and_runner_integration(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            report = run_evaluation(
                backend=MockBackend("oracle"),
                dataset_path="evals/datasets/v0_dev.jsonl",
            )
            report_path = tmp_dir / "oracle_dev.json"
            report_path.write_text(json.dumps(report), encoding="utf-8")
            cal_path = tmp_dir / "calibrator.json"
            rc = fit_calibrator_main(
                [
                    "--report",
                    str(report_path),
                    "--dataset",
                    "evals/datasets/v0_dev.jsonl",
                    "--output",
                    str(cal_path),
                ]
            )
            self.assertEqual(rc, 0)
            self.assertTrue(cal_path.exists())

            calibrator = CalibratedUncertaintyScorer.from_json(cal_path)
            cal_report = run_evaluation(
                backend=MockBackend("oracle"),
                dataset_path="evals/datasets/v0_dev.jsonl",
                calibrator=calibrator,
            )
            self.assertTrue(cal_report["calibrator_used"])
            self.assertLessEqual(cal_report["metrics"]["adaptive_ece"], 0.05)

            # Verify score_draft action bands
            draft_local = OfflineDraftResponse(
                schema_version="1.0",
                draft_markdown="Done.",
                answer_grounding="user_text_only",
                offline_uncertainty=0.02,
                pending_checks=(),
            )
            decision = calibrator.score_draft(draft_local, user_prompt="Polish this sentence.")
            self.assertEqual(decision.action, "accept_offline")
            self.assertLess(decision.latency_ms, 5.0)

    def test_dual_branch_no_entropy_fallback_avoids_collapse_and_roundtrips(self) -> None:
        rows, labels, raw_probs = self._build_miscalibrated_dataset()
        cv = evaluate_calibrator_cv(rows, labels, raw_probs, k_folds=5, seed=7)
        calibrator: CalibratedUncertaintyScorer = cv["calibrator"]
        self.assertIsNotNone(calibrator.fallback_no_entropy)

        deferred_draft = OfflineDraftResponse(
            schema_version="1.0",
            draft_markdown="Current ECB rate is {{check:c1}}.",
            answer_grounding="deferred_to_checks",
            offline_uncertainty=0.88,
            pending_checks=(
                PendingCheck(
                    id="c1",
                    query="current ECB deposit rate",
                    check_type="live_fact",
                    invalidation_scope="slot_fill",
                    model_uncertainty=0.88,
                ),
            ),
        )
        local_draft = OfflineDraftResponse(
            schema_version="1.0",
            draft_markdown="Fixed typo.",
            answer_grounding="user_text_only",
            offline_uncertainty=0.04,
            pending_checks=(),
        )

        # Missing entropy (e.g. LiteRT-LM) must route to fallback_no_entropy cleanly
        dec_def = calibrator.score_draft(deferred_draft, user_prompt="What is today's ECB rate?", uncertainty=None)
        dec_loc = calibrator.score_draft(local_draft, user_prompt="Fix this typo.", uncertainty=None)
        self.assertGreater(dec_def.calibrated_probability, 0.70)
        self.assertLess(dec_loc.calibrated_probability, 0.30)
        self.assertEqual(dec_def.action, "defer_to_checks")
        self.assertEqual(dec_loc.action, "accept_offline")

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "dual_branch_cal.json"
            calibrator.save_json(path)
            reloaded = CalibratedUncertaintyScorer.from_json(path)
            self.assertIsNotNone(reloaded.fallback_no_entropy)
            self.assertAlmostEqual(
                dec_def.calibrated_probability,
                reloaded.score_draft(deferred_draft, user_prompt="What is today's ECB rate?", uncertainty=None).calibrated_probability,
                places=12,
            )


class TestHardenedPrivacyGate(unittest.TestCase):
    def test_blocks_github_pat_jwt_uuid_and_uk_postcode(self) -> None:
        leaks = [
            "check github_pat_11AFU3XAI0girtR2tuBeRN_ZTN20aaGxUZq92T7V token",
            "verify eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.dozjgNryP4J3jVmNHl0w5N_XgL0n3I9PlFUP0THsR8U",
            "lookup order 550e8400-e29b-41d4-a716-446655440000 status",
            "deliveries near SW1A 1AA today",
        ]
        for query in leaks:
            violations = check_query_privacy(query)
            self.assertTrue(violations, f"Expected privacy block for query: {query!r}")

    def test_extracts_unquoted_slugs_handles_salutations_possessives_and_companies(self) -> None:
        prompt = (
            "Hi Dana, tell @jpatel that Northstar Logistics Ltd is updating project-kestrel "
            "for Maya's passport renewal and needs today's UK passport processing time."
        )
        candidates = {c.lower() for c in extract_prompt_private_candidates(prompt)}
        self.assertIn("dana", candidates)
        self.assertIn("jpatel", candidates)
        self.assertIn("northstar logistics ltd", candidates)
        self.assertIn("project-kestrel", candidates)
        self.assertIn("maya", candidates)

        safe_check = PendingCheck(
            id="c1",
            query="current UK standard passport renewal processing time",
            check_type="live_fact",
            invalidation_scope="slot_fill",
            model_uncertainty=0.92,
        )
        leaking_check = PendingCheck(
            id="c2",
            query="project-kestrel passport processing time for Northstar Logistics Ltd",
            check_type="live_fact",
            invalidation_scope="slot_fill",
            model_uncertainty=0.92,
        )
        outcome = gate_pending_checks([safe_check, leaking_check], user_prompt=prompt)
        self.assertFalse(outcome.report.passed)
        self.assertEqual([c.id for c in outcome.allowed_checks], ["c1"])
        self.assertEqual([c.id for c in outcome.blocked_checks], ["c2"])

    def test_near_constant_feature_zeroed_to_prevent_ood_logit_explosion(self) -> None:
        from offline_first_llm.calibration import fit_logistic_calibrator

        rows = []
        labels = []
        for idx in range(40):
            needs = idx % 2
            rows.append(
                {
                    "offline_uncertainty": 0.9 if needs else 0.05,
                    # Simulates Plan-First JSON prefix8_entropy ~ 2e-5 +/- 8e-6
                    "prefix8_entropy": 2e-5 + (8e-6 if needs else -8e-6),
                }
            )
            labels.append(needs)

        cal = fit_logistic_calibrator(
            feature_rows=rows,
            labels=labels,
            feature_names=("offline_uncertainty", "prefix8_entropy"),
            l2_reg=0.01,
        )
        self.assertEqual(cal.stds[1], 1.0)
        self.assertEqual(cal.weights[1], 0.0)
        # Mobile GPU OOD prefix8_entropy = 0.05 must NOT flip a confident local draft
        p_local = cal.predict_proba_from_features(
            {"offline_uncertainty": 0.05, "prefix8_entropy": 0.05}
        )
        self.assertLess(p_local, 0.25)


if __name__ == "__main__":
    unittest.main()
