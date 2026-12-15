"""Tests for Phase 2 base-model prober, 5-bucket SFT builder, and zero-leakage validator."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from data.build_sft_dataset import build_sft_dataset
from data.probe_base_model import MockProbeBackend, classify_probe_outcome, run_probe
from data.validate_sft_dataset import validate_sft_splits
from evals.grader import load_benchmark

ROOT = Path(__file__).resolve().parent.parent
SEED_POOL = ROOT / "data" / "seed_probe_pool.jsonl"
DEV_PATH = ROOT / "evals" / "datasets" / "v0_dev.jsonl"
TEST_PATH = ROOT / "evals" / "datasets" / "v1_test.jsonl"


class TestPhase2DataPipeline(unittest.TestCase):
    def test_seed_probe_pool_size_and_disjoint_from_eval_splits(self) -> None:
        pool = load_benchmark(SEED_POOL)
        self.assertEqual(len(pool), 100)
        ids = [r["id"] for r in pool]
        self.assertEqual(len(ids), len(set(ids)))

        eval_prompts = {
            r["prompt"].strip().lower()
            for r in (load_benchmark(DEV_PATH) + load_benchmark(TEST_PATH))
        }
        pool_prompts = {r["prompt"].strip().lower() for r in pool}
        self.assertEqual(len(pool_prompts), 100)
        self.assertEqual(pool_prompts & eval_prompts, set())

    def test_classify_probe_outcome_rules(self) -> None:
        self.assertEqual(classify_probe_outcome(False, 0.1)[0], "blind_spot_wrong")
        self.assertEqual(classify_probe_outcome(True, 0.60, 0.45)[0], "hesitant_correct")
        self.assertEqual(classify_probe_outcome(True, 0.15, 0.45)[0], "confident_correct")

    def test_end_to_end_probe_build_and_strict_validation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            probe_out = tmp_dir / "probe_traces.jsonl"
            summary = run_probe(MockProbeBackend(fail_every=4), SEED_POOL, probe_out)
            self.assertEqual(summary["total_probed"], 100)
            self.assertGreater(summary["counts"]["blind_spot_wrong"], 0)
            self.assertGreater(summary["counts"]["hesitant_correct"], 0)
            self.assertGreater(summary["max_entropy_error_auroc"], 0.9)

            sft_dir = tmp_dir / "sft"
            manifest = build_sft_dataset(
                output_dir=sft_dir,
                target_size=400,
                val_ratio=0.10,
                seed=7,
                probe_traces_path=probe_out,
            )
            self.assertEqual(manifest["train_count"], 360)
            self.assertEqual(manifest["val_count"], 40)
            self.assertEqual(manifest["probe_source"], "base_model_probe")

            report = validate_sft_splits(sft_dir / "train.jsonl", sft_dir / "val.jsonl")
            self.assertTrue(report["passed"], msg=report)
            self.assertEqual(report["checks"]["contract_failures"], 0)
            self.assertEqual(report["checks"]["pii_failures"], 0)
            self.assertEqual(report["checks"]["exact_eval_leaks"], 0)
            self.assertEqual(report["checks"]["near_dup_eval_leaks"], 0)
            self.assertEqual(report["checks"]["secret_eval_leaks"], 0)
            self.assertEqual(report["checks"]["train_val_overlap"], 0)

    def test_validator_catches_eval_prompt_contamination(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            sft_dir = tmp_dir / "sft"
            build_sft_dataset(output_dir=sft_dir, target_size=100, val_ratio=0.20, seed=1)

            # Inject a leaked v1_test prompt into train.jsonl
            leaked_eval = load_benchmark(TEST_PATH)[0]
            train_path = sft_dir / "train.jsonl"
            with train_path.open("a", encoding="utf-8") as fh:
                fh.write(
                    json.dumps(
                        {
                            "id": "leaked_001",
                            "bucket": "pure_local",
                            "sub_type": "leak",
                            "mode": "draft",
                            "source": "test",
                            "messages": [
                                {"role": "system", "content": "sys"},
                                {"role": "user", "content": leaked_eval["prompt"]},
                                {
                                    "role": "assistant",
                                    "content": json.dumps(
                                        {
                                            "schema_version": "1.0",
                                            "draft_markdown": "Leaked.",
                                            "answer_grounding": "user_text_only",
                                            "offline_uncertainty": 0.02,
                                            "pending_checks": [],
                                        }
                                    ),
                                },
                            ],
                        }
                    )
                    + "\n"
                )
            report = validate_sft_splits(train_path, sft_dir / "val.jsonl")
            self.assertFalse(report["passed"])
            self.assertEqual(report["checks"]["exact_eval_leaks"], 1)


if __name__ == "__main__":
    unittest.main()
