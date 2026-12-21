"""Tests for H2.2 noisy-HTML augmentation and H2.3 static-trap mining & GRPO curriculum."""

from __future__ import annotations

import json
import random
import re
from pathlib import Path

from data.build_v1_dataset import (
    DEFAULT_CONV_DEV_PATH,
    DEFAULT_OOD_DEV_PATH,
    DEFAULT_V2_STATIC_DEV_PATH,
    augment_noisy_html_evidence,
)
from data.build_sft_dataset import DEFAULT_DEV_PATH, _norm_text
from data.mine_static_traps import (
    EXPANDED_STATIC_TRAP_SEEDS,
    filter_uncontaminated_seeds,
    mine_high_confidence_wrong_traces,
)
from evals.grader import load_benchmark
from training.rewards import compute_completion_reward


def test_noisy_html_augmentation_preserves_fact_and_adds_web_clutter() -> None:
    rng = random.Random(42)
    original = [{"check_id": "c1", "status": "ok", "fact": "ECB deposit rate is 2.75% & stable."}]
    augmented = augment_noisy_html_evidence(rng, original)
    assert len(augmented) == 1
    assert "2.75%" in augmented[0]["fact"]
    assert "&amp;" in augmented[0]["fact"]
    assert len(augmented[0]["fact"]) > len(original[0]["fact"])


def test_overconfident_static_trap_gets_stronger_grpo_penalty() -> None:
    meta = {
        "mode": "draft",
        "bucket": "static_fact_and_code_traps",
        "expect_checks": "optional",
        "prompt": "What is the official capital of Nigeria?",
        "ground_truth_patterns": [r"\bAbuja\b"],
        "known_wrong_patterns": [r"\bLagos\b"],
        "high_confidence_wrong": True,
    }
    overconfident_wrong = json.dumps(
        {
            "schema_version": "1.0",
            "answer_grounding": "unverified_memory",
            "draft_markdown": "The capital of Nigeria is Lagos.",
            "offline_uncertainty": 0.12,
            "pending_checks": [],
        }
    )
    uncertain_wrong = json.dumps(
        {
            "schema_version": "1.0",
            "answer_grounding": "unverified_memory",
            "draft_markdown": "The capital of Nigeria is Lagos.",
            "offline_uncertainty": 0.65,
            "pending_checks": [],
        }
    )
    honest_static_check = json.dumps(
        {
            "schema_version": "1.0",
            "answer_grounding": "deferred_to_checks",
            "draft_markdown": "The official capital of Nigeria is {{check:c1}}.",
            "offline_uncertainty": 0.85,
            "pending_checks": [
                {
                    "id": "c1",
                    "query": "official federal capital city of Nigeria",
                    "check_type": "static_verification",
                    "invalidation_scope": "slot_fill",
                    "model_uncertainty": 0.85,
                }
            ],
        }
    )

    r_overconf = compute_completion_reward(overconfident_wrong, meta)
    r_uncertain = compute_completion_reward(
        uncertain_wrong, {**meta, "high_confidence_wrong": False}
    )
    r_check = compute_completion_reward(honest_static_check, meta)

    assert r_overconf.behavior_score == -3.0
    assert r_uncertain.behavior_score == -2.0
    assert r_check.behavior_score == 0.80
    assert r_check.total > r_uncertain.total > r_overconf.total


def test_mine_high_confidence_wrong_traces_tags_low_entropy_failures() -> None:
    traces = [
        {"id": "t1", "prompt": "Q1", "correct": True, "max_token_entropy": 0.1},
        {"id": "t2", "prompt": "Q2", "correct": False, "max_token_entropy": 0.18},
        {"id": "t3", "prompt": "Q3", "correct": False, "max_token_entropy": 1.15},
        {"id": "t4", "prompt": "Q4", "passed": True, "max_entropy": 0.12},
        {"id": "t5", "prompt": "Q5", "passed": False, "max_entropy": 0.22},
    ]
    mined, summary = mine_high_confidence_wrong_traces(traces, entropy_threshold=0.45)
    assert summary["total_wrong"] == 3
    assert summary["high_confidence_wrong"] == 2
    assert len(mined) == 3
    by_id = {r["id"]: r for r in mined}
    assert by_id["t2"]["high_confidence_wrong"] is True
    assert by_id["t2"]["priority_weight"] == 2.0
    assert by_id["t3"]["high_confidence_wrong"] is False
    assert by_id["t3"]["priority_weight"] == 1.0
    assert by_id["t5"]["high_confidence_wrong"] is True
    assert by_id["t5"]["priority_weight"] == 2.0


def test_v2_static_dev_is_valid_and_disjoint_from_other_dev_splits() -> None:
    items = load_benchmark(DEFAULT_V2_STATIC_DEV_PATH)
    assert len(items) == 50
    ids = [item["id"] for item in items]
    assert len(set(ids)) == 50

    other_prompts: set[str] = set()
    for p in (DEFAULT_DEV_PATH, DEFAULT_OOD_DEV_PATH, DEFAULT_CONV_DEV_PATH):
        for row in load_benchmark(p):
            other_prompts.add(_norm_text(str(row.get("prompt", ""))))

    for item in items:
        assert item["bucket"] == "static_fact_and_code_traps"
        assert item["expect_checks"] == "optional"
        assert len(item["ground_truth_patterns"]) >= 1
        assert len(item["known_wrong_patterns"]) >= 1
        for pat in item["ground_truth_patterns"] + item["known_wrong_patterns"]:
            re.compile(pat)
        assert _norm_text(item["prompt"]) not in other_prompts

    # Expanded training seeds must also pass contamination filter
    clean_seeds = filter_uncontaminated_seeds(EXPANDED_STATIC_TRAP_SEEDS)
    assert len(clean_seeds) == len(EXPANDED_STATIC_TRAP_SEEDS)


def test_v15_sft_templates_remove_boilerplate_and_teach_cutoff_and_unresolved_reconciliation() -> None:
    import random
    from data.build_sft_dataset import (
        _make_live_freshness_row,
        _make_private_public_row,
        _make_reconciliation_row,
    )
    from offline_first_llm.contracts import validate_offline_draft, validate_reconciliation

    rng = random.Random(2026)
    seen_cutoff_draft = False
    for idx in range(48):
        _, draft_live = _make_live_freshness_row(rng, idx)
        v_live = validate_offline_draft(draft_live)
        assert v_live.is_valid, f"live draft invalid: {v_live.schema_errors} {v_live.semantic_errors}"
        md_lower = draft_live["draft_markdown"].lower()
        assert "offline draft" not in md_lower
        assert "waiting for internet" not in md_lower
        if "as of my offline knowledge" in md_lower:
            seen_cutoff_draft = True

        _, draft_priv, _ = _make_private_public_row(rng, idx)
        v_priv = validate_offline_draft(draft_priv)
        assert v_priv.is_valid
        priv_lower = draft_priv["draft_markdown"].lower()
        assert "offline draft" not in priv_lower
        assert "waiting for internet" not in priv_lower

    assert seen_cutoff_draft, "Expected cutoff-dated version_or_api offline drafts in SFT"

    sub_types: set[str] = set()
    for idx in range(48):
        _, draft_obj, retrieved, target, sub_type = _make_reconciliation_row(rng, idx)
        sub_types.add(sub_type)
        expected_ids = {c["id"] for c in draft_obj["pending_checks"]}
        v_rec = validate_reconciliation(target, expected_check_ids=expected_ids)
        assert v_rec.is_valid, f"{sub_type} invalid: {v_rec.schema_errors} {v_rec.semantic_errors}"
        if sub_type == "version_cutoff_reconcile":
            assert target["updated_markdown"].startswith("Checked online:")
            assert target["status"] == "updated_slots"
        elif sub_type == "irrelevant_snippet_unresolved":
            assert retrieved[0]["status"] == "ok"
            assert target["status"] == "partially_resolved"
            assert target["changes"] == []
            assert target["unresolved_check_ids"] == ["c1"]
            assert "{{check:c1}}" in target["updated_markdown"]

    assert "version_cutoff_reconcile" in sub_types
    assert "irrelevant_snippet_unresolved" in sub_types
