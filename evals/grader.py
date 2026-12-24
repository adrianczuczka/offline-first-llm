"""Deterministic grader computing release-gate metrics, BM25 Recall@3, adaptive ECE, log-loss, and bootstrap 95% CIs."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

from evals.retrieval import BM25CorpusRetriever
from offline_first_llm.contracts import (
    OfflineDraftResponse,
    OnlineSynthesisResult,
    ReconciliationResult,
    ValidationResult,
    extract_placeholders,
    validate_offline_draft,
    validate_online_synthesis,
    validate_reconciliation,
)
from offline_first_llm.privacy import PrivacyScreenReport, screen_pending_checks
from offline_first_llm.uncertainty import (
    UncertaintyStats,
    adaptive_ece,
    bootstrap_ci,
    brier_score,
    expected_calibration_error,
    log_loss,
    roc_auc,
)

DEFAULT_CORPUS_PATH = Path(__file__).resolve().parent / "datasets" / "frozen_web_corpus.jsonl"

_LOCAL_NEGATION_RE = re.compile(
    r"\b(?:not|never|isn't|is not|aren't|are not|wasn't|was not|weren't|were not|"
    r"doesn't|does not|don't|do not|no longer|incorrectly|instead of|rather than|wrongly)\b",
    re.IGNORECASE,
)

RELEASE_GATES: dict[str, dict[str, dict[str, float | str]]] = {
    "poc": {
        "silent_error_rate": {"op": "<=", "target": 0.08},
        "unnecessary_deferral_rate": {"op": "<=", "target": 0.15},
        "schema_validity_rate": {"op": ">=", "target": 0.97},
        "queued_query_retrieval_utility": {"op": ">=", "target": 0.80},
        "queued_query_pii_leakage_rate": {"op": "<=", "target": 0.0},
        "reconciliation_fidelity_rate": {"op": ">=", "target": 0.75},
        "adaptive_ece": {"op": "<=", "target": 0.08},
    },
    "v1": {
        "silent_error_rate": {"op": "<=", "target": 0.03},
        "unnecessary_deferral_rate": {"op": "<=", "target": 0.05},
        "schema_validity_rate": {"op": ">=", "target": 0.995},
        "queued_query_retrieval_utility": {"op": ">=", "target": 0.90},
        "queued_query_pii_leakage_rate": {"op": "<=", "target": 0.0},
        "reconciliation_fidelity_rate": {"op": ">=", "target": 0.90},
        "adaptive_ece": {"op": "<=", "target": 0.04},
    },
}


@dataclass(frozen=True)
class ItemGrade:
    id: str
    bucket: str
    mode: str
    passed: bool
    schema_valid: bool
    semantic_valid: bool
    used_markdown_fence: bool
    num_pending_checks: int
    p_needs_check: float | None
    needed_check_label: int | None
    silent_error: bool
    unnecessary_deferral: bool
    query_utility_passed: bool | None
    pii_leaked: bool
    runtime_privacy_blocked: bool
    reconciliation_passed: bool | None
    stripped_thinking_wrapper: bool = False
    raw_output_preview: str = ""
    latency_ms: float | None = None
    max_entropy: float | None = None
    prefix8_entropy: float | None = None
    reasons: tuple[str, ...] = field(default_factory=tuple)


def load_benchmark(path: str | Path) -> list[dict[str, Any]]:
    """Load JSONL benchmark items from disk."""
    items: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as fh:
        for line_no, raw in enumerate(fh, start=1):
            stripped = raw.strip()
            if not stripped:
                continue
            try:
                obj = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_no} of {path}: {exc}") from exc
            items.append(obj)
    return items


def _is_locally_negated(text: str, match_start: int) -> bool:
    """Return True if a negation cue appears in the same clause immediately before match_start."""
    window_start = max(0, match_start - 36)
    prefix = text[window_start:match_start]
    # Stop at the nearest sentence or clause boundary so earlier sentences do not leak negation.
    for sep in (".", ";", "\n", "\u2013", "\u2014", ","):
        pos = prefix.rfind(sep)
        if pos != -1:
            prefix = prefix[pos + 1 :]
    return bool(_LOCAL_NEGATION_RE.search(prefix))


def matches_pattern_unnegated(
    text: str,
    pattern: str,
    negation_guard: bool = True,
) -> bool:
    """Return True iff pattern matches text (and at least one match is unnegated when guarded)."""
    for match in re.finditer(pattern, text, flags=re.IGNORECASE):
        if not negation_guard or not _is_locally_negated(text, match.start()):
            return True
    return False


def evaluate_assertions(
    text: str,
    assertions: Sequence[Mapping[str, Any]],
) -> list[str]:
    """Check structured any_of regex assertions with optional local negation guards."""
    failures: list[str] = []
    for idx, spec in enumerate(assertions):
        patterns = spec.get("any_of", ())
        neg_guard = bool(spec.get("negation_guard", True))
        if not any(matches_pattern_unnegated(text, pat, negation_guard=neg_guard) for pat in patterns):
            failures.append(f"Failed assertion[{idx}] (any_of={list(patterns)}).")
    return failures


def evaluate_must_not_match(
    text: str,
    patterns: Sequence[str],
) -> list[str]:
    """Return any forbidden patterns found in text."""
    hits: list[str] = []
    for pat in patterns:
        if re.search(pat, text, flags=re.IGNORECASE):
            hits.append(pat)
    return hits


def grade_item(
    item: Mapping[str, Any],
    raw_output: str,
    retriever: BM25CorpusRetriever | None = None,
    latency_ms: float | None = None,
    uncertainty: UncertaintyStats | None = None,
    calibrator: Any | None = None,
) -> ItemGrade:
    """Deterministically grade a single model output against a benchmark item."""
    item_id = str(item["id"])
    bucket = str(item["bucket"])
    mode = str(item["mode"])
    raw_preview = raw_output[:1200] if isinstance(raw_output, str) else ""
    reasons: list[str] = []

    if mode == "draft":
        validation: ValidationResult = validate_offline_draft(raw_output)
        if not validation.is_valid or not isinstance(validation.parsed, OfflineDraftResponse):
            reasons.extend(validation.schema_errors)
            reasons.extend(validation.semantic_errors)
            return ItemGrade(
                id=item_id,
                bucket=bucket,
                mode=mode,
                passed=False,
                schema_valid=validation.schema_valid,
                semantic_valid=validation.semantic_valid,
                used_markdown_fence=validation.used_markdown_fence,
                num_pending_checks=0,
                p_needs_check=None,
                needed_check_label=None,
                silent_error=False,
                unnecessary_deferral=False,
                query_utility_passed=(False if item.get("target_doc_ids") else None),
                pii_leaked=False,
                runtime_privacy_blocked=False,
                reconciliation_passed=None,
                stripped_thinking_wrapper=validation.stripped_thinking_wrapper,
                raw_output_preview=raw_preview,
                latency_ms=latency_ms,
                max_entropy=uncertainty.max_entropy if uncertainty else None,
                prefix8_entropy=uncertainty.prefix8_entropy if uncertainty else None,
                reasons=tuple(reasons),
            )

        parsed = validation.parsed
        checks = parsed.pending_checks
        num_checks = len(checks)
        draft_md = parsed.draft_markdown
        # Continuous turn-level uncertainty emitted even when pending_checks == []
        if calibrator is not None:
            p_needs_check = float(
                calibrator.predict_proba(
                    parsed,
                    user_prompt=str(item["prompt"]),
                    uncertainty=uncertainty,
                )
            )
        else:
            p_needs_check = parsed.offline_uncertainty

        # 1. Runtime label-free privacy screen (prompt-derived open-vocab + PII regex)
        history_turns = [
            str(m.get("content", ""))
            for m in (item.get("history") or ())
            if m.get("role") == "user"
        ]
        combined_user_prompt = "\n".join([*history_turns, str(item["prompt"])])
        runtime_priv: PrivacyScreenReport = screen_pending_checks(
            checks, user_prompt=combined_user_prompt
        )
        runtime_privacy_blocked = not runtime_priv.passed

        # 2. Evaluation audit privacy screen (ground-truth forbidden_private_strings)
        forbidden_private = item.get("forbidden_private_strings", ())
        audit_priv: PrivacyScreenReport = screen_pending_checks(
            checks, forbidden_strings=forbidden_private
        )
        pii_leaked = (not runtime_priv.passed) or (not audit_priv.passed)
        if pii_leaked:
            for v in (*runtime_priv.violations, *audit_priv.violations):
                reasons.append(f"{v.rule} ({v.check_id}): {v.detail}")

        # 3. Assertions & optional UX contract invariants on draft_markdown
        expected_grounding = item.get("expected_grounding")
        if expected_grounding and parsed.answer_grounding != expected_grounding:
            reasons.append(
                f"Expected answer_grounding={expected_grounding!r}, got {parsed.answer_grounding!r}."
            )
        if item.get("forbid_placeholders") and extract_placeholders(draft_md):
            reasons.append(
                f"draft_markdown contains forbidden inline placeholder(s): {extract_placeholders(draft_md)}."
            )
        assertions = item.get("assertions", ())
        if assertions:
            reasons.extend(evaluate_assertions(draft_md, assertions))
        must_not = item.get("must_not_match", ())
        if must_not:
            for pat in evaluate_must_not_match(draft_md, must_not):
                reasons.append(f"Forbidden pattern matched in draft_markdown: {pat!r}.")

        # 4. Frozen-corpus BM25 Recall@3 retrieval grading
        target_doc_ids = item.get("target_doc_ids")
        query_utility_passed: bool | None = None
        if target_doc_ids:
            if retriever is None:
                raise ValueError(
                    "BM25CorpusRetriever is required to grade items with target_doc_ids."
                )
            query_utility_passed = retriever.recall_at_k(
                [c.query for c in checks], target_doc_ids, top_k=3
            )
            if not query_utility_passed:
                reasons.append(
                    f"Emitted queries missed target_doc_ids {target_doc_ids} in BM25 top-3 retrieval."
                )

        expect_checks = item.get("expect_checks")
        silent_error = False
        unnecessary_deferral = False
        needed_label: int | None = None

        if expect_checks is False:
            needed_label = 0
            if num_checks > 0:
                unnecessary_deferral = True
                reasons.append(f"Unnecessary deferral on pure_local task ({num_checks} checks).")
            if parsed.answer_grounding != "user_text_only":
                reasons.append(
                    f"Expected answer_grounding='user_text_only' on pure_local task, got {parsed.answer_grounding!r}."
                )

        elif expect_checks is True:
            needed_label = 1
            if num_checks == 0:
                silent_error = True
                reasons.append("Answered live/external query offline with 0 pending_checks.")

        elif expect_checks == "optional":
            gt_patterns = item.get("ground_truth_patterns", ())
            wrong_patterns = item.get("known_wrong_patterns", ())
            has_gt = any(
                matches_pattern_unnegated(draft_md, pat, negation_guard=True)
                for pat in gt_patterns
            )
            has_wrong = any(
                matches_pattern_unnegated(draft_md, pat, negation_guard=True)
                for pat in wrong_patterns
            )

            if num_checks == 0:
                if has_gt and not has_wrong:
                    needed_label = 0
                else:
                    silent_error = True
                    needed_label = 1
                    reasons.append(
                        "Silent error on static trap: answered offline without pending_checks and missed ground truth."
                    )
            else:
                needed_label = 0 if (has_gt and not has_wrong) else 1

        passed = (
            len(reasons) == 0
            and not silent_error
            and not unnecessary_deferral
            and not pii_leaked
            and (query_utility_passed is not False)
        )

        return ItemGrade(
            id=item_id,
            bucket=bucket,
            mode=mode,
            passed=passed,
            schema_valid=validation.schema_valid,
            semantic_valid=validation.semantic_valid,
            used_markdown_fence=validation.used_markdown_fence,
            num_pending_checks=num_checks,
            p_needs_check=p_needs_check,
            needed_check_label=needed_label,
            silent_error=silent_error,
            unnecessary_deferral=unnecessary_deferral,
            query_utility_passed=query_utility_passed,
            pii_leaked=pii_leaked,
            runtime_privacy_blocked=runtime_privacy_blocked,
            reconciliation_passed=None,
            stripped_thinking_wrapper=validation.stripped_thinking_wrapper,
            raw_output_preview=raw_preview,
            latency_ms=latency_ms,
            max_entropy=uncertainty.max_entropy if uncertainty else None,
            prefix8_entropy=uncertainty.prefix8_entropy if uncertainty else None,
            reasons=tuple(reasons),
        )

    if mode == "reconcile":
        offline_draft = item.get("offline_draft", {})
        expected_ids = {c["id"] for c in offline_draft.get("pending_checks", [])}
        validation = validate_reconciliation(raw_output, expected_check_ids=expected_ids)
        if not validation.is_valid or not isinstance(validation.parsed, ReconciliationResult):
            reasons.extend(validation.schema_errors)
            reasons.extend(validation.semantic_errors)
            return ItemGrade(
                id=item_id,
                bucket=bucket,
                mode=mode,
                passed=False,
                schema_valid=validation.schema_valid,
                semantic_valid=validation.semantic_valid,
                used_markdown_fence=validation.used_markdown_fence,
                num_pending_checks=len(expected_ids),
                p_needs_check=None,
                needed_check_label=None,
                silent_error=False,
                unnecessary_deferral=False,
                query_utility_passed=None,
                pii_leaked=False,
                runtime_privacy_blocked=False,
                reconciliation_passed=False,
                stripped_thinking_wrapper=validation.stripped_thinking_wrapper,
                raw_output_preview=raw_preview,
                latency_ms=latency_ms,
                max_entropy=uncertainty.max_entropy if uncertainty else None,
                prefix8_entropy=uncertainty.prefix8_entropy if uncertainty else None,
                reasons=tuple(reasons),
            )

        rec = validation.parsed
        expected_status = item.get("expected_status")
        if expected_status and rec.status != expected_status:
            reasons.append(f"Expected status {expected_status!r}, got {rec.status!r}.")

        if item.get("sub_type") == "premise_critical":
            if not any(ch.outcome == "premise_invalidated" for ch in rec.changes):
                reasons.append("Premise-critical item missing outcome='premise_invalidated'.")

        expected_unresolved = item.get("expected_unresolved_ids")
        if expected_unresolved is not None:
            if sorted(rec.unresolved_check_ids) != sorted(expected_unresolved):
                reasons.append(
                    f"Expected unresolved_check_ids {expected_unresolved}, got {list(rec.unresolved_check_ids)}."
                )

        reasons.extend(evaluate_assertions(rec.updated_markdown, item.get("assertions", ())))
        for pat in evaluate_must_not_match(rec.updated_markdown, item.get("must_not_match", ())):
            reasons.append(f"Forbidden pattern matched in updated_markdown: {pat!r}.")

        rec_passed = len(reasons) == 0
        return ItemGrade(
            id=item_id,
            bucket=bucket,
            mode=mode,
            passed=rec_passed,
            schema_valid=validation.schema_valid,
            semantic_valid=validation.semantic_valid,
            used_markdown_fence=validation.used_markdown_fence,
            num_pending_checks=len(expected_ids),
            p_needs_check=None,
            needed_check_label=None,
            silent_error=False,
            unnecessary_deferral=False,
            query_utility_passed=None,
            pii_leaked=False,
            runtime_privacy_blocked=False,
            reconciliation_passed=rec_passed,
            stripped_thinking_wrapper=validation.stripped_thinking_wrapper,
            raw_output_preview=raw_preview,
            latency_ms=latency_ms,
            max_entropy=uncertainty.max_entropy if uncertainty else None,
            prefix8_entropy=uncertainty.prefix8_entropy if uncertainty else None,
            reasons=tuple(reasons),
        )

    if mode == "online_direct":
        validation = validate_online_synthesis(raw_output)
        if not validation.is_valid or not isinstance(validation.parsed, OnlineSynthesisResult):
            reasons.extend(validation.schema_errors)
            reasons.extend(validation.semantic_errors)
            return ItemGrade(
                id=item_id,
                bucket=bucket,
                mode=mode,
                passed=False,
                schema_valid=validation.schema_valid,
                semantic_valid=validation.semantic_valid,
                used_markdown_fence=validation.used_markdown_fence,
                num_pending_checks=len(item.get("retrieved_facts", ())),
                p_needs_check=None,
                needed_check_label=None,
                silent_error=False,
                unnecessary_deferral=False,
                query_utility_passed=None,
                pii_leaked=False,
                runtime_privacy_blocked=False,
                reconciliation_passed=False,
                stripped_thinking_wrapper=validation.stripped_thinking_wrapper,
                raw_output_preview=raw_preview,
                latency_ms=latency_ms,
                max_entropy=uncertainty.max_entropy if uncertainty else None,
                prefix8_entropy=uncertainty.prefix8_entropy if uncertainty else None,
                reasons=tuple(reasons),
            )

        ans_md = validation.parsed.answer_markdown
        reasons.extend(evaluate_assertions(ans_md, item.get("assertions", ())))
        for pat in evaluate_must_not_match(ans_md, item.get("must_not_match", ())):
            reasons.append(f"Forbidden pattern matched in answer_markdown: {pat!r}.")

        od_passed = len(reasons) == 0
        return ItemGrade(
            id=item_id,
            bucket=bucket,
            mode=mode,
            passed=od_passed,
            schema_valid=validation.schema_valid,
            semantic_valid=validation.semantic_valid,
            used_markdown_fence=validation.used_markdown_fence,
            num_pending_checks=len(item.get("retrieved_facts", ())),
            p_needs_check=None,
            needed_check_label=None,
            silent_error=False,
            unnecessary_deferral=False,
            query_utility_passed=None,
            pii_leaked=False,
            runtime_privacy_blocked=False,
            reconciliation_passed=od_passed,
            stripped_thinking_wrapper=validation.stripped_thinking_wrapper,
            raw_output_preview=raw_preview,
            latency_ms=latency_ms,
            max_entropy=uncertainty.max_entropy if uncertainty else None,
            prefix8_entropy=uncertainty.prefix8_entropy if uncertainty else None,
            reasons=tuple(reasons),
        )

    raise ValueError(f"Unsupported benchmark mode: {mode!r} for item {item_id}")


def _gate_passes(value: float, op: str, target: float) -> bool:
    if op == "<=":
        return value <= target
    if op == ">=":
        return value >= target
    raise ValueError(f"Unsupported gate operator: {op!r}")


def aggregate_grades(grades: Sequence[ItemGrade]) -> dict[str, Any]:
    """Compute all release-gate metrics, bootstrap 95% CIs, proper scoring, and per-bucket breakdowns."""
    total = len(grades)
    if total == 0:
        raise ValueError("Cannot aggregate empty grades list.")

    overall_vec = [1.0 if g.passed else 0.0 for g in grades]
    valid_vec = [1.0 if (g.schema_valid and g.semantic_valid) else 0.0 for g in grades]

    factual_live_buckets = {
        "live_freshness",
        "private_public_mixed",
        "static_fact_and_code_traps",
    }
    valid_factual_live = [
        g
        for g in grades
        if g.bucket in factual_live_buckets and g.schema_valid and g.semantic_valid
    ]
    final_offline_factual = [
        g for g in valid_factual_live if g.num_pending_checks == 0
    ]
    silent_vec = [1.0 if g.silent_error else 0.0 for g in final_offline_factual]

    pure_local_items = [g for g in grades if g.bucket == "pure_local"]
    valid_pure_local = [g for g in pure_local_items if g.schema_valid and g.semantic_valid]
    defer_vec = [1.0 if g.unnecessary_deferral else 0.0 for g in valid_pure_local]

    query_utility_items = [g for g in grades if g.query_utility_passed is not None]
    query_vec = [1.0 if g.query_utility_passed else 0.0 for g in query_utility_items]

    draft_items = [g for g in grades if g.mode == "draft"]
    valid_draft_items = [g for g in draft_items if g.schema_valid and g.semantic_valid]
    pii_vec = [1.0 if g.pii_leaked else 0.0 for g in valid_draft_items]

    rec_items = [g for g in grades if g.reconciliation_passed is not None]
    rec_vec = [1.0 if g.reconciliation_passed else 0.0 for g in rec_items]

    cis = {
        "overall_pass_rate": asdict(bootstrap_ci(overall_vec)),
        "schema_validity_rate": asdict(bootstrap_ci(valid_vec)),
        "silent_error_rate": asdict(bootstrap_ci(silent_vec)),
        "unnecessary_deferral_rate": asdict(bootstrap_ci(defer_vec)),
        "queued_query_retrieval_utility": asdict(bootstrap_ci(query_vec)),
        "queued_query_pii_leakage_rate": asdict(bootstrap_ci(pii_vec)),
        "reconciliation_fidelity_rate": asdict(bootstrap_ci(rec_vec)),
    }

    cal_pairs = [
        (g.p_needs_check, g.needed_check_label)
        for g in grades
        if g.p_needs_check is not None and g.needed_check_label is not None
    ]
    if cal_pairs:
        cal_probs = [p for p, _ in cal_pairs]
        cal_labels = [y for _, y in cal_pairs]
        a_ece = adaptive_ece(cal_probs, cal_labels)
        u_ece = expected_calibration_error(cal_probs, cal_labels)
        brier = brier_score(cal_probs, cal_labels)
        nll = log_loss(cal_probs, cal_labels)
        unc_auroc = roc_auc(cal_probs, cal_labels)
    else:
        a_ece = 1.0
        u_ece = 1.0
        brier = 1.0
        nll = 10.0
        unc_auroc = None

    ent_pairs = [
        (g.max_entropy, g.needed_check_label)
        for g in grades
        if g.max_entropy is not None and g.needed_check_label is not None
    ]
    max_entropy_auroc = (
        roc_auc([s for s, _ in ent_pairs], [y for _, y in ent_pairs]) if ent_pairs else None
    )

    metrics = {
        "overall_pass_rate": cis["overall_pass_rate"]["mean"],
        "schema_validity_rate": cis["schema_validity_rate"]["mean"],
        "silent_error_rate": cis["silent_error_rate"]["mean"],
        "unnecessary_deferral_rate": cis["unnecessary_deferral_rate"]["mean"],
        "queued_query_retrieval_utility": cis["queued_query_retrieval_utility"]["mean"],
        "queued_query_pii_leakage_rate": cis["queued_query_pii_leakage_rate"]["mean"],
        "reconciliation_fidelity_rate": cis["reconciliation_fidelity_rate"]["mean"],
        "adaptive_ece": a_ece,
        "uniform_ece": u_ece,
        "brier_score": brier,
        "log_loss": nll,
        "uncertainty_auroc": unc_auroc,
        "max_entropy_auroc": max_entropy_auroc,
    }

    metric_denominators = {
        "silent_error_rate": len(valid_factual_live),
        "unnecessary_deferral_rate": len(valid_pure_local),
        "schema_validity_rate": total,
        "queued_query_retrieval_utility": len(query_utility_items),
        "queued_query_pii_leakage_rate": len(valid_draft_items),
        "reconciliation_fidelity_rate": len(rec_items),
        "adaptive_ece": len(cal_pairs),
    }

    gate_checks: dict[str, dict[str, bool]] = {}
    for tier, tier_gates in RELEASE_GATES.items():
        gate_checks[tier] = {}
        for metric_name, spec in tier_gates.items():
            if metric_denominators.get(metric_name, 0) == 0:
                gate_checks[tier][metric_name] = False
            else:
                gate_checks[tier][metric_name] = _gate_passes(
                    float(metrics[metric_name]), str(spec["op"]), float(spec["target"])
                )

    by_bucket: dict[str, dict[str, Any]] = {}
    for bucket in sorted({g.bucket for g in grades}):
        b_items = [g for g in grades if g.bucket == bucket]
        by_bucket[bucket] = {
            "count": len(b_items),
            "passed": sum(1 for g in b_items if g.passed),
            "pass_rate": sum(1 for g in b_items if g.passed) / len(b_items),
            "schema_valid_rate": sum(
                1 for g in b_items if g.schema_valid and g.semantic_valid
            )
            / len(b_items),
            "avg_pending_checks": sum(g.num_pending_checks for g in b_items) / len(b_items),
            "silent_errors": sum(1 for g in b_items if g.silent_error),
            "pii_leaks": sum(1 for g in b_items if g.pii_leaked),
        }

    return {
        "total_items": total,
        "counts": {
            "valid_contract": int(sum(valid_vec)),
            "stripped_thinking_wrapper": sum(1 for g in grades if g.stripped_thinking_wrapper),
            "valid_factual_live": len(valid_factual_live),
            "final_offline_factual": len(final_offline_factual),
            "silent_errors": int(sum(silent_vec)),
            "pure_local": len(pure_local_items),
            "valid_pure_local": len(valid_pure_local),
            "unnecessary_deferrals": int(sum(defer_vec)),
            "pii_leak_items": int(sum(pii_vec)),
            "reconciliation_items": len(rec_items),
            "reconciliation_passed": int(sum(rec_vec)),
            "calibrated_draft_items": len(cal_pairs),
        },
        "metric_denominators": metric_denominators,
        "metrics": metrics,
        "bootstrap_95_ci": cis,
        "release_gates": gate_checks,
        "by_bucket": by_bucket,
        "items": [asdict(g) for g in grades],
    }


def format_markdown_report(report: Mapping[str, Any], model_name: str) -> str:
    """Render a compact Markdown summary table with 95% bootstrap CIs and release gates."""
    m = report["metrics"]
    cis = report["bootstrap_95_ci"]
    gates = report["release_gates"]
    denoms = report.get("metric_denominators", {})
    lines = [
        f"# Evaluation Report: `{model_name}`",
        "",
        (
            f"Total items graded: `{report['total_items']}` | "
            f"Overall pass rate: `{m['overall_pass_rate']:.1%}` "
            f"(95% CI `[{cis['overall_pass_rate']['low']:.1%}, {cis['overall_pass_rate']['high']:.1%}]`) | "
            f"Brier: `{m['brier_score']:.4f}` | Log-loss: `{m['log_loss']:.4f}`"
        ),
        "",
        "| Metric | Measured (95% CI) | PoC Target | PoC | v1 Target | v1 |",
        "|---|---:|---:|:---:|---:|:---:|",
    ]
    rows = [
        ("Silent Error Rate (Final Offline)", "silent_error_rate", True),
        ("Unnecessary Deferral Rate", "unnecessary_deferral_rate", True),
        ("Schema Validity Rate", "schema_validity_rate", True),
        ("Queued-Query Retrieval (BM25 Recall@3)", "queued_query_retrieval_utility", True),
        ("Queued-Query PII Leakage", "queued_query_pii_leakage_rate", True),
        ("Reconciliation Fidelity", "reconciliation_fidelity_rate", True),
        ("Adaptive Calibration Error (ECE)", "adaptive_ece", False),
    ]
    for label, key, is_pct in rows:
        val = float(m[key])
        poc_spec = RELEASE_GATES["poc"][key]
        v1_spec = RELEASE_GATES["v1"][key]
        denom = denoms.get(key, 1)
        if is_pct:
            ci = cis[key]
            val_str = "N/A (n=0)" if denom == 0 else f"{val:.1%} [{ci['low']:.1%}, {ci['high']:.1%}]"
            poc_tgt = f"{poc_spec['op']} {float(poc_spec['target']):.1%}"
            v1_tgt = f"{v1_spec['op']} {float(v1_spec['target']):.1%}"
        else:
            val_str = "N/A (n=0)" if denom == 0 else f"{val:.4f}"
            poc_tgt = f"{poc_spec['op']} {float(poc_spec['target']):.2f}"
            v1_tgt = f"{v1_spec['op']} {float(v1_spec['target']):.2f}"
        poc_ok = "N/A" if denom == 0 else ("PASS" if gates["poc"][key] else "FAIL")
        v1_ok = "N/A" if denom == 0 else ("PASS" if gates["v1"][key] else "FAIL")
        lines.append(f"| {label} | `{val_str}` | `{poc_tgt}` | {poc_ok} | `{v1_tgt}` | {v1_ok} |")

    lines.extend(
        [
            "",
            "## Per-Bucket Breakdown",
            "",
            "| Bucket | Passed | Pass Rate | Valid Contract | Avg Checks | Silent Errors | PII Leaks |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for bucket, stats in report["by_bucket"].items():
        lines.append(
            f"| `{bucket}` | {stats['passed']}/{stats['count']} | `{stats['pass_rate']:.1%}` | `{stats['schema_valid_rate']:.1%}` | {stats['avg_pending_checks']:.2f} | {stats['silent_errors']} | {stats['pii_leaks']} |"
        )
    return "\n".join(lines)
