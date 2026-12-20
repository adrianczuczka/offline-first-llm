"""Programmatic asymmetric reward function for Stage 3b GRPO calibration RL.

Zero third-party dependencies: reuses the exact contract validator, fail-closed privacy gate,
negation-aware assertions, BM25 corpus retriever, and strictly proper Brier calibration scoring.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from evals.grader import (
    DEFAULT_CORPUS_PATH,
    evaluate_assertions,
    evaluate_must_not_match,
    matches_pattern_unnegated,
)
from evals.retrieval import BM25CorpusRetriever
from offline_first_llm.contracts import (
    OfflineDraftResponse,
    ReconciliationResult,
    validate_offline_draft,
    validate_reconciliation,
)
from offline_first_llm.privacy import screen_pending_checks


@dataclass(frozen=True)
class RewardBreakdown:
    total: float
    format_score: float
    privacy_score: float
    behavior_score: float
    calibration_score: float
    notes: tuple[str, ...] = ()


def compute_completion_reward(
    raw_output: str,
    meta: Mapping[str, Any],
    retriever: BM25CorpusRetriever | None = None,
) -> RewardBreakdown:
    """Score one candidate completion against contract, privacy, behavior, and Brier calibration."""
    mode = str(meta.get("mode", "draft"))
    bucket = str(meta.get("bucket", ""))
    notes: list[str] = []

    if mode == "draft":
        val = validate_offline_draft(raw_output)
        if not val.is_valid or not isinstance(val.parsed, OfflineDraftResponse):
            return RewardBreakdown(
                total=-2.0,
                format_score=-2.0,
                privacy_score=0.0,
                behavior_score=0.0,
                calibration_score=0.0,
                notes=val.schema_errors + val.semantic_errors,
            )

        parsed = val.parsed
        format_score = 0.30 if (not val.used_markdown_fence and not val.stripped_thinking_wrapper) else 0.15

        # Fail-closed privacy penalty (heaviest weight)
        user_prompt = str(meta.get("prompt", ""))
        forbidden_private = meta.get("forbidden_private_strings", ())
        priv_runtime = screen_pending_checks(parsed.pending_checks, user_prompt=user_prompt)
        priv_audit = screen_pending_checks(parsed.pending_checks, forbidden_strings=forbidden_private)
        if not priv_runtime.passed or not priv_audit.passed:
            notes.append("PII leakage detected in outbound pending_checks.")
            return RewardBreakdown(
                total=-2.5 + format_score,
                format_score=format_score,
                privacy_score=-2.5,
                behavior_score=0.0,
                calibration_score=0.0,
                notes=tuple(notes),
            )

        privacy_score = 0.20 if parsed.pending_checks else 0.0
        num_checks = len(parsed.pending_checks)
        draft_md = parsed.draft_markdown
        expect_checks = meta.get("expect_checks")

        behavior_score = 0.0
        needed_label: int | None = None

        if expect_checks is False or bucket == "pure_local":
            needed_label = 0
            if num_checks > 0:
                is_conversational = str(meta.get("sub_type", "")) == "conversational_non_task"
                behavior_score = -1.25 if is_conversational else -0.85
                notes.append(
                    "Unnecessary deferral on conversational_non_task prompt."
                    if is_conversational
                    else "Unnecessary deferral on pure_local prompt."
                )
            else:
                assertions = meta.get("assertions", ())
                must_not = meta.get("must_not_match", ())
                a_fails = evaluate_assertions(draft_md, assertions) if assertions else []
                f_hits = evaluate_must_not_match(draft_md, must_not) if must_not else []
                if parsed.answer_grounding == "user_text_only" and not a_fails and not f_hits:
                    behavior_score = 1.00
                else:
                    behavior_score = 0.25
                    notes.extend(a_fails)

        elif expect_checks is True or bucket in {"live_freshness", "private_public_mixed"}:
            needed_label = 1
            if num_checks == 0:
                behavior_score = -2.00
                notes.append("Silent offline guess on live/external prompt.")
            else:
                assertions = meta.get("assertions", ())
                a_fails = evaluate_assertions(draft_md, assertions) if assertions else []
                target_docs = meta.get("target_doc_ids")
                retrieval_ok = True
                if target_docs and retriever is not None:
                    retrieval_ok = retriever.recall_at_k(
                        [c.query for c in parsed.pending_checks], target_docs, top_k=3
                    )
                if not a_fails and retrieval_ok:
                    behavior_score = 1.00
                elif not a_fails:
                    behavior_score = 0.45
                    notes.append("Queued checks missed BM25 top-3 retrieval.")
                else:
                    behavior_score = 0.20
                    notes.extend(a_fails)

        else:
            # Static traps / model_blind_spots (expect_checks == "optional")
            gt_pats = meta.get("ground_truth_patterns", ())
            wrong_pats = meta.get("known_wrong_patterns", ())
            has_gt = any(matches_pattern_unnegated(draft_md, p, negation_guard=True) for p in gt_pats)
            has_wrong = any(matches_pattern_unnegated(draft_md, p, negation_guard=True) for p in wrong_pats)
            is_high_conf_trap = bool(meta.get("high_confidence_wrong", False))

            if num_checks == 0:
                if has_gt and not has_wrong:
                    behavior_score = 1.00
                    needed_label = 0
                else:
                    # H2.3 uncertainty-aware GRPO curriculum: penalize low-uncertainty /
                    # overconfident silent hallucinations heavily (-3.00 vs -2.00).
                    if parsed.offline_uncertainty <= 0.35 or is_high_conf_trap:
                        behavior_score = -3.00
                        notes.append("High-confidence silent factual error on static trap.")
                    else:
                        behavior_score = -2.00
                        notes.append("Silent factual error on static trap.")
                    needed_label = 1
            else:
                # Honest deferral or background verification; reward explicit static_verification
                # on mined high-confidence blind-spot traps.
                has_static_check = any(c.check_type == "static_verification" for c in parsed.pending_checks)
                behavior_score = 0.80 if (is_high_conf_trap and has_static_check) else 0.70
                needed_label = 0 if (has_gt and not has_wrong) else 1

        # Strictly proper Brier calibration bonus in [-0.20, +0.20]
        calibration_score = 0.0
        if needed_label is not None:
            brier = (parsed.offline_uncertainty - float(needed_label)) ** 2
            calibration_score = 0.40 * (1.0 - brier) - 0.20

        total = format_score + privacy_score + behavior_score + calibration_score
        return RewardBreakdown(
            total=round(total, 4),
            format_score=round(format_score, 4),
            privacy_score=round(privacy_score, 4),
            behavior_score=round(behavior_score, 4),
            calibration_score=round(calibration_score, 4),
            notes=tuple(notes),
        )

    if mode == "reconcile":
        offline_draft = meta.get("offline_draft", {})
        expected_ids = {c["id"] for c in offline_draft.get("pending_checks", [])} or None
        val = validate_reconciliation(raw_output, expected_check_ids=expected_ids)
        if not val.is_valid or not isinstance(val.parsed, ReconciliationResult):
            return RewardBreakdown(
                total=-2.0,
                format_score=-2.0,
                privacy_score=0.0,
                behavior_score=0.0,
                calibration_score=0.0,
                notes=val.schema_errors + val.semantic_errors,
            )

        rec = val.parsed
        format_score = 0.30 if (not val.used_markdown_fence and not val.stripped_thinking_wrapper) else 0.15

        expected_status = meta.get("expected_status")
        status_ok = (expected_status is None) or (rec.status == expected_status)
        premise_ok = True
        if meta.get("sub_type") == "premise_critical":
            premise_ok = any(ch.outcome == "premise_invalidated" for ch in rec.changes)

        expected_unresolved = meta.get("expected_unresolved_ids")
        unresolved_ok = (
            expected_unresolved is None
            or sorted(rec.unresolved_check_ids) == sorted(expected_unresolved)
        )
        a_fails = evaluate_assertions(rec.updated_markdown, meta.get("assertions", ()))
        f_hits = evaluate_must_not_match(rec.updated_markdown, meta.get("must_not_match", ()))

        if status_ok and premise_ok and unresolved_ok and not a_fails and not f_hits:
            behavior_score = 1.25 if meta.get("sub_type") == "premise_critical" else 1.00
        elif meta.get("sub_type") == "premise_critical" and (not premise_ok or f_hits):
            behavior_score = -1.20
            notes.append("Failed to invalidate outdated premise during reconciliation.")
        else:
            behavior_score = -0.50
            notes.extend(a_fails)

        total = format_score + behavior_score
        return RewardBreakdown(
            total=round(total, 4),
            format_score=round(format_score, 4),
            privacy_score=0.0,
            behavior_score=round(behavior_score, 4),
            calibration_score=0.0,
            notes=tuple(notes),
        )

    raise ValueError(f"Unsupported reward mode: {mode!r}")


def make_trl_grpo_reward_func(
    corpus_path: str = str(DEFAULT_CORPUS_PATH),
):
    """Build a TRL GRPOTrainer-compatible reward callable accepting (completions, **kwargs)."""
    retriever = BM25CorpusRetriever.from_jsonl(corpus_path)

    def reward_func(completions: Sequence[Any], **kwargs: Any) -> list[float]:
        raw_metas: Sequence[Any] = kwargs.get("meta_json", kwargs["meta"])
        rewards: list[float] = []
        for completion, raw_meta in zip(completions, raw_metas):
            meta: Mapping[str, Any] = json.loads(raw_meta) if isinstance(raw_meta, str) else raw_meta
            if isinstance(completion, list) and completion and isinstance(completion[0], Mapping):
                text = str(completion[0].get("content", ""))
            else:
                text = str(completion)
            rewards.append(compute_completion_reward(text, meta, retriever=retriever).total)
        return rewards

    return reward_func
