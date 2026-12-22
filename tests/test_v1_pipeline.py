"""Unit tests for the v1 production dataset, probing, assistant-only SFT, GRPO collapse guard, and v1 Colab notebook."""

from __future__ import annotations

import ast
import json
import tempfile
import unittest
from pathlib import Path

from data.build_v1_dataset import build_v1_dataset, is_pure_local_ultrachat_prompt
from data.probe_hf_fast import main as probe_hf_main
from data.validate_sft_dataset import validate_sft_splits
from evals.grader import load_benchmark
from training.train_grpo_trl import CollapseGuardState
from training.train_sft_trl import split_chat_prompt_completion


class _FakeQwenTokenizer:
    """Minimal chat-template tokenizer simulating Qwen3 enable_thinking=False prefix identity."""

    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        tokenize: bool = False,
        add_generation_prompt: bool = False,
        enable_thinking: bool = False,
    ) -> str:
        del tokenize, enable_thinking
        parts = []
        for msg in messages:
            parts.append(f"<|im_start|>{msg['role']}\n{msg['content']}<|im_end|>\n")
        if add_generation_prompt:
            parts.append("<|im_start|>assistant\n<think>\n\n</think>\n\n")
        return "".join(parts)


class _FakeQwenExactTokenizer(_FakeQwenTokenizer):
    """Simulates Qwen3 where assistant turn inside full_text begins with empty <think> block."""

    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        tokenize: bool = False,
        add_generation_prompt: bool = False,
        enable_thinking: bool = False,
    ) -> str:
        del tokenize, enable_thinking
        parts = []
        for msg in messages:
            if msg["role"] == "assistant":
                parts.append(
                    f"<|im_start|>assistant\n<think>\n\n</think>\n\n{msg['content']}<|im_end|>\n"
                )
            else:
                parts.append(f"<|im_start|>{msg['role']}\n{msg['content']}<|im_end|>\n")
        if add_generation_prompt:
            parts.append("<|im_start|>assistant\n<think>\n\n</think>\n\n")
        return "".join(parts)


class TestV1ProductionPipeline(unittest.TestCase):
    def test_build_v1_dataset_is_4way_disjoint_and_passes_strict_eval_audit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "v1"
            summary = build_v1_dataset(
                output_dir=out_dir,
                hf_replay=False,
                sft_size=120,
                val_size=25,
                cal_size=24,
                grpo_size=40,
                seed=77,
            )
            self.assertGreaterEqual(summary["train_count"], 100)
            self.assertGreaterEqual(summary["val_count"], 20)
            self.assertGreaterEqual(summary["cal_count"], 20)
            self.assertGreaterEqual(summary["grpo_count"], 30)
            self.assertGreater(summary["imatrix_bytes"], 500)

            # Strict zero-leakage audit against v0_dev, v1_ood_dev, and locked v1_test
            audit = validate_sft_splits(
                train_path=out_dir / "train.jsonl",
                val_path=out_dir / "val.jsonl",
            )
            self.assertTrue(audit["passed"], msg=audit["errors"])
            self.assertEqual(audit["checks"]["contract_failures"], 0)
            self.assertEqual(audit["checks"]["pii_failures"], 0)
            self.assertEqual(audit["checks"]["exact_eval_leaks"], 0)
            self.assertEqual(audit["checks"]["near_dup_eval_leaks"], 0)

            # Verify GRPO prompts are disjoint from SFT train prompts (for non-probe tasks)
            train_rows = load_benchmark(out_dir / "train.jsonl")
            grpo_rows = load_benchmark(out_dir / "grpo_prompts.jsonl")
            train_prompts = {
                m["content"].strip().lower()
                for r in train_rows
                if r["bucket"] != "model_blind_spots"
                for m in r["messages"]
                if m["role"] == "user"
            }
            grpo_prompts = {
                r["meta"]["prompt"].strip().lower()
                for r in grpo_rows
                if r["mode"] == "draft" and r["bucket"] != "static_fact_and_code_traps"
            }
            self.assertEqual(train_prompts & grpo_prompts, set())

            # Verify rich private_public_mixed drafts actually preserve private entities
            mixed_rows = [r for r in train_rows if r["bucket"] == "private_public_mixed"]
            self.assertGreater(len(mixed_rows), 10)
            for row in mixed_rows[:10]:
                target = json.loads(row["messages"][-1]["content"])
                self.assertGreater(len(target["draft_markdown"]), 90)

    def test_probe_hf_fast_dry_run_and_mock_backend(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            rc = probe_hf_main(
                [
                    "--dry-run",
                    "--pool-out",
                    str(tmp_dir / "pool.jsonl"),
                    "--output",
                    str(tmp_dir / "traces.jsonl"),
                ]
            )
            self.assertEqual(rc, 0)
            self.assertTrue((tmp_dir / "pool.jsonl").exists())

            rc_mock = probe_hf_main(
                [
                    "--backend",
                    "mock",
                    "--hf-trivia-count",
                    "0",
                    "--pool-out",
                    str(tmp_dir / "pool_mock.jsonl"),
                    "--output",
                    str(tmp_dir / "traces_mock.jsonl"),
                ]
            )
            self.assertEqual(rc_mock, 0)
            traces = load_benchmark(tmp_dir / "traces_mock.jsonl")
            self.assertGreaterEqual(len(traces), 100)
            self.assertTrue(traces[0].get("ground_truth_patterns"))

            rc_extra = probe_hf_main(
                [
                    "--extra-only",
                    "--dry-run",
                    "--pool-out",
                    str(tmp_dir / "pool_extra.jsonl"),
                    "--output",
                    str(tmp_dir / "traces_extra.jsonl"),
                ]
            )
            self.assertEqual(rc_extra, 0)
            extra_pool = load_benchmark(tmp_dir / "pool_extra.jsonl")
            self.assertGreaterEqual(len(extra_pool), 10)

    def test_ultrachat_pure_local_filter_blocks_outbound_comms_and_open_world_facts(self) -> None:
        # Must reject fresh outbound comms (collides with private_public_mixed)
        self.assertFalse(
            is_pure_local_ultrachat_prompt(
                "Draft a short email to Alice Smith at Northstar Ltd summarizing our quarterly budget."
            )
        )
        self.assertFalse(
            is_pure_local_ultrachat_prompt(
                "Write a quick Slack message to @j_doe updating them on the project status."
            )
        )
        # Must reject open-world encyclopedic facts & temporal/version queries
        self.assertFalse(
            is_pure_local_ultrachat_prompt("Who was the 14th president of the United States?")
        )
        self.assertFalse(
            is_pure_local_ultrachat_prompt("What is the latest stable Kotlin release version?")
        )
        # Must admit genuine pure-local edits, grammar fixes, coding, and summarization
        self.assertTrue(
            is_pure_local_ultrachat_prompt(
                "Fix the grammar in this sentence: 'We could of shipped earlier if their were less bugs.'"
            )
        )
        self.assertTrue(
            is_pure_local_ultrachat_prompt(
                "Rewrite this rough email into a polite 2-sentence note: 'Sorry we missed Tuesday, sending Friday.'"
            )
        )
        self.assertTrue(
            is_pure_local_ultrachat_prompt(
                "Write a Python function to reverse words in a string without changing punctuation."
            )
        )

    def test_assistant_only_prompt_completion_slice_is_byte_identical(self) -> None:
        tok = _FakeQwenExactTokenizer()
        msgs = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": '{"ok": true}'},
        ]
        split = split_chat_prompt_completion(tok, msgs)
        self.assertIsNotNone(split)
        assert split is not None
        full = tok.apply_chat_template(msgs, add_generation_prompt=False, enable_thinking=False)
        self.assertEqual(split["prompt"] + split["completion"], full)
        self.assertEqual(split["completion"], '{"ok": true}<|im_end|>\n')

        # Non-matching template falls back cleanly to None
        self.assertIsNone(split_chat_prompt_completion(_FakeQwenTokenizer(), msgs))

    def test_grpo_collapse_guard_triggers_only_on_sustained_collapse(self) -> None:
        guard = CollapseGuardState(patience=3, min_step=30)
        # Before min_step should never trigger
        self.assertFalse(guard.observe(20, {"frac_reward_zero_std": 1.0, "entropy": 0.0001}))
        # Two collapsed steps then one healthy step resets streak
        self.assertFalse(guard.observe(30, {"frac_reward_zero_std": 0.98, "entropy": 0.0005}))
        self.assertFalse(guard.observe(40, {"frac_reward_zero_std": 1.0, "entropy": 0.0004}))
        self.assertFalse(guard.observe(50, {"frac_reward_zero_std": 0.40, "entropy": 0.015}))
        # Three consecutive collapsed steps triggers early stop
        self.assertFalse(guard.observe(60, {"frac_reward_zero_std": 0.95, "entropy": 0.001}))
        self.assertFalse(guard.observe(70, {"frac_reward_zero_std": 1.0, "entropy": 0.0005}))
        self.assertTrue(guard.observe(80, {"frac_reward_zero_std": 1.0, "entropy": 0.0003}))
        self.assertEqual(guard.triggered_step, 80)

    def test_v1_colab_notebook_parses_cleanly_and_has_no_em_dashes(self) -> None:
        nb_path = Path("training/offline_first_llm_v1_colab.ipynb")
        raw = nb_path.read_text(encoding="utf-8")
        self.assertNotIn("\u2014", raw)
        nb = json.loads(raw)
        self.assertEqual(nb.get("nbformat"), 4)
        self.assertGreaterEqual(len(nb.get("cells", [])), 12)

        all_code_parts = []
        for cell in nb["cells"]:
            if cell["cell_type"] != "code":
                continue
            src = "".join(cell["source"])
            all_code_parts.append(src)
            py_lines = []
            in_shell = False
            for line in src.splitlines():
                if in_shell:
                    in_shell = line.rstrip().endswith("\\")
                    continue
                if line.lstrip().startswith(("!", "%")):
                    in_shell = line.rstrip().endswith("\\")
                    continue
                py_lines.append(line)
            if py_lines:
                ast.parse("\n".join(py_lines))

        all_code = "\n".join(all_code_parts)
        for token in (
            "data.probe_hf_fast",
            "data.build_v1_dataset",
            "--hf-replay",
            "data.validate_sft_dataset",
            "--completion-only-loss",
            "v1_ood_dev.jsonl",
            "training.train_grpo_trl",
            "--collapse-patience",
            "calibration.fit_calibrator",
            "training/export_v1_gguf.sh",
            "--no-deps",
        ):
            self.assertIn(token, all_code)

    def test_conversational_dev_split_is_clean_disjoint_and_penalizes_over_deferral(self) -> None:
        from data.build_sft_dataset import DEFAULT_DEV_PATH, DEFAULT_TEST_PATH, _norm_text
        from data.build_v1_dataset import DEFAULT_CONV_DEV_PATH, DEFAULT_OOD_DEV_PATH
        from evals.grader import load_benchmark
        from evals.runner import MockBackend, run_evaluation
        from training.rewards import compute_completion_reward

        conv_items = load_benchmark(DEFAULT_CONV_DEV_PATH)
        self.assertGreaterEqual(len(conv_items), 50)
        conv_norms = {_norm_text(str(item["prompt"])) for item in conv_items}
        self.assertEqual(len(conv_norms), len(conv_items), "Duplicate prompts in conversational_dev.jsonl")

        for other_path in (DEFAULT_DEV_PATH, DEFAULT_OOD_DEV_PATH, DEFAULT_TEST_PATH):
            other_norms = {_norm_text(str(item["prompt"])) for item in load_benchmark(other_path)}
            self.assertEqual(conv_norms & other_norms, set(), f"Overlap detected with {other_path.name}")

        report = run_evaluation(backend=MockBackend("oracle"), dataset_path=DEFAULT_CONV_DEV_PATH)
        self.assertEqual(report["metrics"]["unnecessary_deferral_rate"], 0.0)
        self.assertEqual(report["metrics"]["schema_validity_rate"], 1.0)

        # Verify build_v1_dataset includes conversational_non_task without leaking conversational_dev
        with tempfile.TemporaryDirectory() as tmp:
            summary = build_v1_dataset(
                output_dir=tmp,
                sft_size=200,
                val_size=40,
                cal_size=40,
                grpo_size=80,
                seed=77,
            )
            train_rows = load_benchmark(summary["paths"]["train"])
            grpo_rows = load_benchmark(summary["paths"]["grpo_prompts"])
            self.assertTrue(
                any(r.get("sub_type") == "conversational_non_task" for r in train_rows),
                "Expected conversational_non_task rows in SFT train split",
            )
            self.assertTrue(
                any(r.get("meta", {}).get("sub_type") == "conversational_non_task" for r in grpo_rows),
                "Expected conversational_non_task rows in GRPO prompt split",
            )
            for row in train_rows:
                u_prompt = row["messages"][-2]["content"]
                self.assertNotIn(_norm_text(u_prompt), conv_norms)

        # Verify GRPO reward penalizes conversational over-deferral more sharply than plain pure_local
        over_deferred = json.dumps(
            {
                "schema_version": "1.0",
                "draft_markdown": "Checking {{check:c1}}.",
                "answer_grounding": "deferred_to_checks",
                "offline_uncertainty": 0.9,
                "pending_checks": [
                    {
                        "id": "c1",
                        "query": "meaning of greeting hi",
                        "check_type": "live_fact",
                        "invalidation_scope": "slot_fill",
                        "model_uncertainty": 0.9,
                    }
                ],
            }
        )
        direct_reply = json.dumps(
            {
                "schema_version": "1.0",
                "draft_markdown": "Hi! Running locally and ready to help.",
                "answer_grounding": "user_text_only",
                "offline_uncertainty": 0.03,
                "pending_checks": [],
            }
        )
        r_conv_defer = compute_completion_reward(
            over_deferred,
            {"mode": "draft", "bucket": "pure_local", "sub_type": "conversational_non_task", "prompt": "hi", "expect_checks": False},
        )
        r_plain_defer = compute_completion_reward(
            over_deferred,
            {"mode": "draft", "bucket": "pure_local", "prompt": "Fix this typo.", "expect_checks": False},
        )
        r_conv_ok = compute_completion_reward(
            direct_reply,
            {"mode": "draft", "bucket": "pure_local", "sub_type": "conversational_non_task", "prompt": "hi", "expect_checks": False},
        )
        self.assertLess(r_conv_defer.behavior_score, r_plain_defer.behavior_score)
        self.assertGreater(r_conv_ok.total, 1.0)

    def test_reconciliation_generator_emits_online_direct_synthesis_and_plan_first_drafts(self) -> None:
        import random
        from data.build_sft_dataset import _make_reconciliation_row
        from offline_first_llm.contracts import validate_offline_draft, validate_reconciliation

        rng = random.Random(42)
        seen_online_direct = 0
        for idx in range(56):
            _, draft_obj, _, target_obj, sub_type = _make_reconciliation_row(rng, idx)
            self.assertTrue(validate_offline_draft(draft_obj).is_valid)
            expected_ids = {c["id"] for c in draft_obj["pending_checks"]}
            self.assertTrue(validate_reconciliation(target_obj, expected_check_ids=expected_ids).is_valid)
            if sub_type == "online_direct_synthesis":
                seen_online_direct += 1
                self.assertEqual(draft_obj["draft_markdown"], "{{check:c1}}")
                self.assertEqual(
                    list(draft_obj.keys()),
                    ["schema_version", "answer_grounding", "offline_uncertainty", "pending_checks", "draft_markdown"],
                )
                self.assertNotIn("Checked online:", target_obj["updated_markdown"])
                self.assertNotIn("offline", target_obj["updated_markdown"].lower())
        self.assertGreaterEqual(seen_online_direct, 8)


if __name__ == "__main__":
    unittest.main()
