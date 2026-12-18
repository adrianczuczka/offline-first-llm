"""Unit tests for Phase 5 offline-first CLI (SQLite queue, privacy gate, search adapters, reconciliation diffs)."""

from __future__ import annotations

import io
import json
import sqlite3
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from typing import Any, Mapping, Sequence

from cli.app import (
    MockLocalCLIModel,
    main as cli_main,
    run_draft_command,
    run_reconcile_command,
    run_sync_command,
)
from cli.diff import render_draft_view, render_reconciliation_diff
from cli.search import LocalCorpusSearchAdapter, ManualFactsAdapter, SearchOutcome
from cli.store import OfflineQueueStore
from evals.runner import ModelCallResult
from offline_first_llm.calibration import CalibratedUncertaintyScorer


class _SpySearchAdapter:
    """Records every outbound query so tests can verify PII never reaches the network layer."""

    def __init__(self, reply: SearchOutcome) -> None:
        self.reply = reply
        self.queries_seen: list[str] = []

    def search(self, query: str, check_type: str = "live_fact") -> SearchOutcome:
        del check_type
        self.queries_seen.append(query)
        return self.reply


class _LeakyModelStub:
    """Deliberately leaks private entities into pending_checks to verify fail-closed CLI blocking."""

    def generate(
        self,
        messages: Sequence[Mapping[str, str]],
        item: Mapping[str, Any] | None = None,
    ) -> ModelCallResult:
        del messages, item
        payload = {
            "schema_version": "1.0",
            "draft_markdown": "Draft for Claire Bennett (ORD-88421): {{check:c1}} and {{check:c2}}.",
            "answer_grounding": "deferred_to_checks",
            "offline_uncertainty": 0.94,
            "pending_checks": [
                {
                    "id": "c1",
                    "query": "Claire Bennett ORD-88421 ECB deposit rate",
                    "check_type": "live_fact",
                    "invalidation_scope": "slot_fill",
                    "model_uncertainty": 0.94,
                },
                {
                    "id": "c2",
                    "query": "current ECB deposit facility interest rate",
                    "check_type": "live_fact",
                    "invalidation_scope": "slot_fill",
                    "model_uncertainty": 0.94,
                },
            ],
        }
        return ModelCallResult(content=json.dumps(payload), latency_ms=0.5)


class TestPhase5CLI(unittest.TestCase):
    def test_end_to_end_draft_sync_reconcile_slot_fill_and_premise_flip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "queue.db"
            store = OfflineQueueStore(db_path)
            model = MockLocalCLIModel()

            # 1. Pure local prompt completes immediately with zero queued checks
            local = run_draft_command(store, model, "Rewrite this sentence cleanly: 'We could of shipped.'")
            self.assertEqual(local.status, "final_offline")
            self.assertEqual(len(local.checks), 0)

            # 2. Live prompt queues a check, syncs via ManualFactsAdapter, and reconciles
            live = run_draft_command(store, model, "What is the current ECB deposit rate?")
            self.assertEqual(live.status, "pending_sync")
            self.assertEqual(len(live.checks), 1)

            adapter = ManualFactsAdapter(
                {
                    live.checks[0].query: {
                        "status": "ok",
                        "fact": "ECB deposit facility rate is 2.50%.",
                        "source_urls": ["https://www.ecb.europa.eu/stats/policy_and_exchange_rates/"],
                    }
                }
            )
            sync_summary = run_sync_command(store, adapter, draft_id=live.id)
            self.assertEqual(sync_summary["checks_synced"], 1)
            self.assertEqual(sync_summary["checks_blocked_pii"], 0)

            reconciled = run_reconcile_command(store, model, draft_id=live.id)
            self.assertEqual(len(reconciled), 1)
            rec = reconciled[0]
            self.assertEqual(rec.status, "reconciled")
            assert rec.reconciliation_json is not None
            self.assertEqual(rec.reconciliation_json["status"], "updated_slots")
            self.assertIn("2.50%", rec.reconciliation_json["updated_markdown"])

            diff_text = render_reconciliation_diff(rec, use_color=True)
            self.assertIn("Updated Answer:", diff_text)
            self.assertIn("Diff (offline -> reconciled):", diff_text)
            self.assertIn("https://www.ecb.europa.eu/", diff_text)

            # 3. Premise-critical contradiction triggers full rewrite status
            premise = run_draft_command(store, model, "Check if Trattoria Verde is open tonight.")
            contra_adapter = ManualFactsAdapter(
                {
                    premise.checks[0].query: {
                        "status": "ok",
                        "fact": "Trattoria Verde permanently closed last month.",
                        "source_urls": ["https://example.org/trattoria-closed"],
                    }
                }
            )
            run_sync_command(store, contra_adapter, draft_id=premise.id)
            rec_premise = run_reconcile_command(store, model, draft_id=premise.id)[0]
            assert rec_premise.reconciliation_json is not None
            self.assertEqual(rec_premise.reconciliation_json["status"], "rewritten_premise_changed")

    def test_fail_closed_privacy_gate_blocks_pii_at_draft_and_sync_defense_in_depth(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "queue.db"
            store = OfflineQueueStore(db_path)
            prompt = (
                "Draft an email to Claire Bennett (ORD-88421, claire@northstar.example) "
                "including the current ECB deposit rate."
            )
            stored = run_draft_command(store, _LeakyModelStub(), prompt)
            checks_by_id = {c.check_id: c for c in stored.checks}
            self.assertEqual(checks_by_id["c1"].privacy_status, "blocked_pii")
            self.assertEqual(checks_by_id["c1"].sync_status, "blocked")
            self.assertEqual(checks_by_id["c2"].privacy_status, "allowed")
            self.assertEqual(checks_by_id["c2"].sync_status, "queued")

            # Tamper with SQLite row to simulate a check sneaking into queued state with PII
            with sqlite3.connect(str(db_path)) as conn:
                conn.execute(
                    "UPDATE pending_checks SET privacy_status = 'allowed', sync_status = 'queued' "
                    "WHERE draft_id = ? AND check_id = 'c1'",
                    (stored.id,),
                )

            spy = _SpySearchAdapter(
                SearchOutcome(
                    status="ok",
                    fact="ECB deposit facility rate is 2.50%.",
                    source_urls=("https://www.ecb.europa.eu/",),
                )
            )
            summary = run_sync_command(store, spy, draft_id=stored.id)
            self.assertEqual(summary["checks_blocked_pii"], 1)
            self.assertEqual(summary["checks_synced"], 1)
            # Leaky query MUST NEVER reach the outbound search adapter
            self.assertEqual(spy.queries_seen, ["current ECB deposit facility interest rate"])

            draft_view = render_draft_view(store.get_draft(stored.id))  # type: ignore[arg-type]
            self.assertIn("BLOCKED (PII)", draft_view)

    def test_cli_entrypoint_json_and_corpus_adapter_with_calibrator(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            db_path = tmp_dir / "cli.db"
            corpus_path = Path("evals/datasets/frozen_web_corpus.jsonl")
            cal_path = tmp_dir / "cal.json"
            scorer = CalibratedUncertaintyScorer(
                feature_names=("offline_uncertainty",),
                means=(0.5,),
                stds=(0.4,),
                weights=(2.0,),
                bias=0.0,
            )
            scorer.save_json(cal_path)

            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli_main(
                    [
                        "--db",
                        str(db_path),
                        "--json",
                        "draft",
                        "--backend",
                        "mock",
                        "--calibrator",
                        str(cal_path),
                        "What is the latest stable Python release version?",
                    ]
                )
            self.assertEqual(rc, 0)
            draft_out = json.loads(buf.getvalue())
            self.assertIsNotNone(draft_out["calibrated_uncertainty"])
            self.assertEqual(draft_out["calibration_action"], "defer_to_checks")
            draft_id = draft_out["draft_id"]

            # Sync against local BM25 corpus adapter
            adapter = LocalCorpusSearchAdapter(corpus_path)
            hit = adapter.search("python latest stable release version")
            self.assertEqual(hit.status, "ok")
            self.assertTrue(hit.fact)

            buf2 = io.StringIO()
            with redirect_stdout(buf2):
                rc2 = cli_main(
                    [
                        "--db",
                        str(db_path),
                        "--json",
                        "sync",
                        "--draft-id",
                        draft_id,
                        "--search-backend",
                        "corpus",
                        "--corpus",
                        str(corpus_path),
                    ]
                )
            self.assertEqual(rc2, 0)

            buf3 = io.StringIO()
            with redirect_stdout(buf3):
                rc3 = cli_main(["--db", str(db_path), "list"])
            self.assertEqual(rc3, 0)
            self.assertIn(draft_id, buf3.getvalue())

            buf4 = io.StringIO()
            with redirect_stdout(buf4):
                rc4 = cli_main(["--db", str(db_path), "show", draft_id])
            self.assertEqual(rc4, 0)
            self.assertIn(draft_id, buf4.getvalue())


if __name__ == "__main__":
    unittest.main()
