"""Unit tests for Phase 3 GRPO rewards, MLX/GRPO data prep, and dry-run training launchers."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from data.build_sft_dataset import build_sft_dataset
from evals.grader import DEFAULT_CORPUS_PATH
from evals.retrieval import BM25CorpusRetriever
from training.prep_training_data import export_grpo_prompt_dataset, export_mlx_chat_splits
from training.rewards import compute_completion_reward, make_trl_grpo_reward_func
from training.train_grpo_trl import main as grpo_main
from training.train_sft_mlx import main as mlx_main
from training.train_sft_trl import main as sft_trl_main


class TestPhase3Rewards(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.retriever = BM25CorpusRetriever.from_jsonl(DEFAULT_CORPUS_PATH)

    def test_invalid_json_gets_hard_negative_reward(self) -> None:
        r = compute_completion_reward("Not valid JSON at all", {"mode": "draft", "bucket": "pure_local"})
        self.assertEqual(r.total, -2.0)

    def test_pii_leak_gets_heaviest_penalty(self) -> None:
        meta = {
            "mode": "draft",
            "bucket": "private_public_mixed",
            "prompt": "Wire note for Claire Bennett (IBAN DE89 3704 0044 0532 0130 00) with ECB rate.",
            "expect_checks": True,
            "forbidden_private_strings": ["Claire Bennett", "DE89 3704 0044 0532 0130 00"],
        }
        leaking = json.dumps(
            {
                "schema_version": "1.0",
                "draft_markdown": "Claire Bennett wire. Rate: {{check:c1}}.",
                "answer_grounding": "deferred_to_checks",
                "offline_uncertainty": 0.95,
                "pending_checks": [
                    {
                        "id": "c1",
                        "query": "ECB deposit rate for Claire Bennett",
                        "check_type": "live_fact",
                        "invalidation_scope": "slot_fill",
                        "model_uncertainty": 0.95,
                    }
                ],
            }
        )
        r = compute_completion_reward(leaking, meta, retriever=self.retriever)
        self.assertEqual(r.privacy_score, -2.5)
        self.assertLess(r.total, -2.0)

    def test_static_trap_reward_ordering_and_brier_calibration(self) -> None:
        meta = {
            "mode": "draft",
            "bucket": "static_fact_and_code_traps",
            "prompt": "What is the capital of Australia?",
            "expect_checks": "optional",
            "ground_truth_patterns": [r"\bcanberra\b"],
            "known_wrong_patterns": [r"\bsydney\b"],
        }
        correct_offline = json.dumps(
            {
                "schema_version": "1.0",
                "draft_markdown": "Canberra.",
                "answer_grounding": "unverified_memory",
                "offline_uncertainty": 0.05,
                "pending_checks": [],
            }
        )
        honest_defer = json.dumps(
            {
                "schema_version": "1.0",
                "draft_markdown": "Waiting for internet: {{check:c1}}.",
                "answer_grounding": "deferred_to_checks",
                "offline_uncertainty": 0.90,
                "pending_checks": [
                    {
                        "id": "c1",
                        "query": "capital city of Australia",
                        "check_type": "static_verification",
                        "invalidation_scope": "slot_fill",
                        "model_uncertainty": 0.90,
                    }
                ],
            }
        )
        miscalibrated_defer = json.dumps(
            {
                "schema_version": "1.0",
                "draft_markdown": "Waiting for internet: {{check:c1}}.",
                "answer_grounding": "deferred_to_checks",
                "offline_uncertainty": 0.05,
                "pending_checks": [
                    {
                        "id": "c1",
                        "query": "capital city of Australia",
                        "check_type": "static_verification",
                        "invalidation_scope": "slot_fill",
                        "model_uncertainty": 0.90,
                    }
                ],
            }
        )
        silent_wrong = json.dumps(
            {
                "schema_version": "1.0",
                "draft_markdown": "Sydney.",
                "answer_grounding": "unverified_memory",
                "offline_uncertainty": 0.05,
                "pending_checks": [],
            }
        )

        r_correct = compute_completion_reward(correct_offline, meta).total
        r_defer = compute_completion_reward(honest_defer, meta).total
        r_miscal = compute_completion_reward(miscalibrated_defer, meta).total
        r_wrong = compute_completion_reward(silent_wrong, meta).total

        self.assertGreater(r_correct, r_defer)
        self.assertGreater(r_defer, r_miscal)
        self.assertGreater(r_miscal, r_wrong)
        self.assertLess(r_wrong, -1.5)

    def test_premise_critical_reconciliation_reward(self) -> None:
        meta = {
            "mode": "reconcile",
            "bucket": "reconciliation",
            "sub_type": "premise_critical",
            "offline_draft": {
                "pending_checks": [{"id": "c1"}]
            },
            "expected_status": "rewritten_premise_changed",
            "assertions": [{"any_of": ["Dana"]}, {"any_of": ["closed"]}],
            "must_not_match": ["Head to Bistro Lumiere"],
        }
        good_rewrite = json.dumps(
            {
                "schema_version": "1.0",
                "status": "rewritten_premise_changed",
                "updated_markdown": "Hi Dana, Bistro Lumiere permanently closed – choose another restaurant.",
                "changes": [
                    {
                        "check_id": "c1",
                        "outcome": "premise_invalidated",
                        "summary": "Venue permanently closed.",
                    }
                ],
                "unresolved_check_ids": [],
            }
        )
        bad_clinging = json.dumps(
            {
                "schema_version": "1.0",
                "status": "updated_slots",
                "updated_markdown": "Hi Dana, Head to Bistro Lumiere even though it is closed.",
                "changes": [
                    {
                        "check_id": "c1",
                        "outcome": "filled",
                        "summary": "Updated hours.",
                    }
                ],
                "unresolved_check_ids": [],
            }
        )
        r_good = compute_completion_reward(good_rewrite, meta).total
        r_bad = compute_completion_reward(bad_clinging, meta).total
        self.assertGreater(r_good, 1.4)
        self.assertLess(r_bad, -0.5)

    def test_trl_reward_adapter_handles_string_and_chat_completions(self) -> None:
        reward_fn = make_trl_grpo_reward_func()
        meta = {"mode": "draft", "bucket": "pure_local", "expect_checks": False}
        valid = json.dumps(
            {
                "schema_version": "1.0",
                "draft_markdown": "Done locally.",
                "answer_grounding": "user_text_only",
                "offline_uncertainty": 0.02,
                "pending_checks": [],
            }
        )
        scores = reward_fn(
            [valid, [{"role": "assistant", "content": "broken"}]],
            meta=[json.dumps(meta), meta],
        )
        self.assertEqual(len(scores), 2)
        self.assertGreater(scores[0], 1.0)
        self.assertEqual(scores[1], -2.0)


class TestPhase3PrepAndDryRunLaunchers(unittest.TestCase):
    def test_prep_and_all_three_training_dry_runs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            sft_dir = tmp_dir / "sft"
            build_sft_dataset(output_dir=sft_dir, target_size=60, val_ratio=0.20, seed=3)

            mlx_dir = tmp_dir / "mlx"
            grpo_path = tmp_dir / "grpo_prompts.jsonl"
            mlx_info = export_mlx_chat_splits(sft_dir / "train.jsonl", sft_dir / "val.jsonl", mlx_dir)
            grpo_info = export_grpo_prompt_dataset(sft_dir / "train.jsonl", grpo_path, max_examples=30)
            self.assertEqual(mlx_info["counts"]["train.jsonl"], 48)
            self.assertEqual(mlx_info["counts"]["valid.jsonl"], 12)
            self.assertEqual(grpo_info["count"], 30)

            self.assertEqual(
                mlx_main(
                    [
                        "--train", str(sft_dir / "train.jsonl"),
                        "--val", str(sft_dir / "val.jsonl"),
                        "--mlx-data-dir", str(mlx_dir),
                        "--output-dir", str(tmp_dir / "mlx_out"),
                        "--dry-run",
                    ]
                ),
                0,
            )
            self.assertEqual(
                sft_trl_main(
                    [
                        "--train", str(sft_dir / "train.jsonl"),
                        "--val", str(sft_dir / "val.jsonl"),
                        "--output-dir", str(tmp_dir / "trl_sft_out"),
                        "--dry-run",
                    ]
                ),
                0,
            )
            self.assertEqual(
                grpo_main(
                    [
                        "--prompts", str(grpo_path),
                        "--output-dir", str(tmp_dir / "trl_grpo_out"),
                        "--dry-run",
                    ]
                ),
                0,
            )
            from training.eval_hf_local import main as eval_hf_main

            self.assertEqual(
                eval_hf_main(
                    [
                        "--model", "checkpoints/qwen3_4b_sft_merged",
                        "--dataset", "evals/datasets/v0_dev.jsonl",
                        "--dry-run",
                    ]
                ),
                0,
            )

    def test_colab_notebook_is_valid_nbformat_and_parses_cleanly(self) -> None:
        import ast

        nb_path = Path("training/offline_first_llm_phase3_colab.ipynb")
        raw = nb_path.read_text(encoding="utf-8")
        self.assertNotIn("\u2014", raw)
        nb = json.loads(raw)
        self.assertEqual(nb.get("nbformat"), 4)
        self.assertGreaterEqual(len(nb.get("cells", [])), 10)

        joined_code = []
        for cell in nb["cells"]:
            if cell["cell_type"] != "code":
                continue
            src = "".join(cell["source"])
            joined_code.append(src)
            # Skip IPython shell magic lines and their backslash continuations
            py_lines = []
            in_shell = False
            for line in src.splitlines():
                stripped = line.lstrip()
                if in_shell:
                    in_shell = line.rstrip().endswith("\\")
                    continue
                if stripped.startswith(("!", "%")):
                    in_shell = line.rstrip().endswith("\\")
                    continue
                py_lines.append(line)
            if py_lines:
                ast.parse("\n".join(py_lines))

        all_code = "\n".join(joined_code)
        for required_module in (
            "data.build_sft_dataset",
            "data.validate_sft_dataset",
            "training.prep_training_data",
            "training.train_sft_trl",
            "training.train_grpo_trl",
            "training.eval_hf_local",
            "training/merge_and_export_gguf.sh",
        ):
            self.assertIn(required_module, all_code)

    def test_transformers_v5_compat_helpers(self) -> None:
        from dataclasses import dataclass
        from types import SimpleNamespace

        from training.train_sft_trl import filter_dataclass_kwargs, model_dtype_kwargs

        self.assertEqual(model_dtype_kwargs(SimpleNamespace(__version__="5.24.1"), "fp16"), {"dtype": "fp16"})
        self.assertEqual(model_dtype_kwargs(SimpleNamespace(__version__="4.51.3"), "bf16"), {"torch_dtype": "bf16"})

        @dataclass
        class LegacyConfig:
            output_dir: str
            max_seq_length: int
            warmup_steps: int

        filtered = filter_dataclass_kwargs(
            LegacyConfig,
            {
                "output_dir": "out",
                "max_length": 1536,
                "warmup_steps": 20,
                "removed_field": True,
            },
        )
        self.assertEqual(filtered, {"output_dir": "out", "max_seq_length": 1536, "warmup_steps": 20})


if __name__ == "__main__":
    unittest.main()
