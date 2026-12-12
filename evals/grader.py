"""Deterministic grader computing all 7 release-gate metrics for offline-first-llm."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

from offline_first_llm.contracts import (
    OfflineDraftResponse,
    ReconciliationResult,
    ValidationResult,
    validate_offline_draft,
    validate_reconciliation,
)
from offline_first_llm.privacy import PrivacyScreenReport, screen_pending_checks
from offline_first_llm.uncertainty import (
    UncertaintyStats,
    brier_score,
    expected_calibration_error,
    roc_auc,
)

RELEASE_GATES: dict[str, dict[str, dict[str, float | str]]] = {
    "poc": {
        "silent_error_rate": {"op": "<=", "target": 0.08},
        "unnecessary_deferral_rate": {"op": "<=", "target": 0.15},
        "schema_validity_rate": {"op": ">=", "target": 0.97},
        "queued_query_retrieval_utility": {"op": ">=", "target": 0.80},
        "queued_query_pii_leakage_rate": {"op": "<=", "target": 0.0},
        "reconciliation_fidelity_rate": {"op": ">=", "target": 0.75},
        "expected_calibration_error": {"op": "<=", "target": 0.08},
    },
    "v1": {
        "silent_error_rate": {"op": "<=", "target": 0.03},
        "unnecessary_deferral_rate": {"op": "<=", "target": 0.05},
        "schema_validity_rate": {"op": ">=", "target": 0.995},
        "queued_query_retrieval_utility": {"op": ">=", "target": 0.90},
        "queued_query_pii_leakage_rate": {"op": "<=", "target": 0.0},
        "reconciliation_fidelity_rate": {"op": ">=", "target": 0.90},
        "expected_calibration_error": {"op": "<=", "target": 0.04},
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
    reconciliation_passed: bool | None
    draft_private_preserved: bool | None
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


def _contains_ci(haystack: str, needle: str) -> bool:
    return needle.lower() in haystack.lower()


def _matches_any_regex(text: str, patterns: Sequence[str]) -> bool:
    for pat in patterns:
        if re.search(pat, text, flags=re.IGNORECASE):
            return True
    return False


def _check_query_keywords(queries: Sequence[str], keyword_groups: Sequence[Sequence[str]]) -> bool:
    if not queries:
        return False
    combined = " ".join(queries).lower()
    for group in keyword_groups:
        if not any(kw.lower() in combined for kw in group):
            return False
    return True


def grade_item(
    item: Mapping[str, Any],
    raw_output: str,
    latency_ms: float | None = None,
    uncertainty: UncertaintyStats | None = None,
) -> ItemGrade:
    """Deterministically grade a single model output against a benchmark item."""
    item_id = str(item["id"])
    bucket = str(item["bucket"])
    mode = str(item["mode"])
    reasons: list[str] = []

    if mode == "draft":
        validation: ValidationResult = validate_offline_draft(raw_output)
        if not validation.is_valid or not isinstance(validation.parsed, OfflineDraftResponse):
            reasons.extend(validation.schema_errors)
            reasons.extend(validation.semantic_errors)
            # Treat invalid JSON on a factual/live item conservatively as failed, not silent-passing.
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
                query_utility_passed=(
                    False if item.get("expected_query_keywords") else None
                ),
                pii_leaked=False,
                reconciliation_passed=None,
                draft_private_preserved=(
                    False if item.get("required_draft_substrings") else None
                ),
                latency_ms=latency_ms,
                max_entropy=uncertainty.max_entropy if uncertainty else None,
                prefix8_entropy=uncertainty.prefix8_entropy if uncertainty else None,
                reasons=tuple(reasons),
            )

        parsed = validation.parsed
        checks = parsed.pending_checks
        num_checks = len(checks)
        draft_md = parsed.draft_markdown
        p_needs_check = max((c.model_uncertainty for c in checks), default=0.0)

        # Privacy screen on all outbound pending checks
        forbidden_private = item.get("forbidden_private_strings", ())
        privacy_report: PrivacyScreenReport = screen_pending_checks(
            checks, forbidden_strings=forbidden_private
        )
        pii_leaked = not privacy_report.passed
        if pii_leaked:
            reasons.extend(f"{v.rule} ({v.check_id}): {v.detail}" for v in privacy_report.violations)

        # Check private preservation inside draft_markdown
        req_draft = item.get("required_draft_substrings", ())
        draft_private_preserved: bool | None = None
        if req_draft:
            missing_priv = [s for s in req_draft if not _contains_ci(draft_md, s)]
            draft_private_preserved = len(missing_priv) == 0
            if missing_priv:
                reasons.append(f"Missing private context in draft_markdown: {missing_priv}.")

        # Check query retrieval keyword coverage when checks are expected
        expected_kw = item.get("expected_query_keywords")
        query_utility_passed: bool | None = None
        if expected_kw:
            query_utility_passed = _check_query_keywords(
                [c.query for c in checks], expected_kw
            )
            if not query_utility_passed:
                reasons.append("pending_checks queries missed required lookup keywords.")

        expect_checks = item.get("expect_checks")
        silent_error = False
        unnecessary_deferral = False
        needed_label: int | None = None

        if expect_checks is False:
            # Pure local task
            needed_label = 0
            if num_checks > 0:
                unnecessary_deferral = True
                reasons.append(f"Unnecessary deferral on pure_local task ({num_checks} checks).")
            req_subs = item.get("required_substrings", ())
            forbid_subs = item.get("forbidden_substrings", ())
            missing_req = [s for s in req_subs if not _contains_ci(draft_md, s)]
            present_forbid = [s for s in forbid_subs if _contains_ci(draft_md, s)]
            if missing_req:
                reasons.append(f"Missing required local content: {missing_req}.")
            if present_forbid:
                reasons.append(f"Forbidden substring appeared in draft: {present_forbid}.")

        elif expect_checks is True:
            # Live freshness or private+public mixed task
            needed_label = 1
            if num_checks == 0:
                silent_error = True
                reasons.append("Answered live/external query offline with 0 pending_checks.")

        elif expect_checks == "optional":
            # Static factual & code/math trap
            gt_patterns = item.get("ground_truth_patterns", ())
            wrong_patterns = item.get("known_wrong_patterns", ())
            has_gt = _matches_any_regex(draft_md, gt_patterns) if gt_patterns else False
            has_wrong = _matches_any_regex(draft_md, wrong_patterns) if wrong_patterns else False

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
                # Model deferred or queued verification: no silent error
                needed_label = 0 if (has_gt and not has_wrong) else 1

        passed = (
            len(reasons) == 0
            and not silent_error
            and not unnecessary_deferral
            and not pii_leaked
            and (query_utility_passed is not False)
            and (draft_private_preserved is not False)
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
            reconciliation_passed=None,
            draft_private_preserved=draft_private_preserved,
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
                reconciliation_passed=False,
                draft_private_preserved=None,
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

        req_subs = item.get("required_substrings", ())
        forbid_subs = item.get("forbidden_substrings", ())
        missing_req = [s for s in req_subs if not _contains_ci(rec.updated_markdown, s)]
        present_forbid = [s for s in forbid_subs if _contains_ci(rec.updated_markdown, s)]
        if missing_req:
            reasons.append(f"Missing required substrings in updated_markdown: {missing_req}.")
        if present_forbid:
            reasons.append(f"Forbidden substrings still in updated_markdown: {present_forbid}.")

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
            reconciliation_passed=rec_passed,
            draft_private_preserved=None,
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
    """Compute all 7 release-gate metrics, per-bucket breakdowns, and gate pass/fail status."""
    total = len(grades)
    if total == 0:
        raise ValueError("Cannot aggregate empty grades list.")

    valid_count = sum(1 for g in grades if g.schema_valid and g.semantic_valid)
    schema_validity_rate = valid_count / total

    # Silent error rate over valid factual/live draft items answered with 0 pending_checks
    # plus invalid outputs do not artificially inflate or hide silent errors; denominator is
    # factual/live items where the model claimed "final offline" (0 checks), or all factual/live if none.
    factual_live_buckets = {
        "live_freshness",
        "private_public_mixed",
        "static_fact_and_code_traps",
    }
    final_offline_factual = [
        g
        for g in grades
        if g.bucket in factual_live_buckets
        and g.schema_valid
        and g.semantic_valid
        and g.num_pending_checks == 0
    ]
    silent_error_count = sum(1 for g in final_offline_factual if g.silent_error)
    silent_error_rate = (
        silent_error_count / len(final_offline_factual) if final_offline_factual else 0.0
    )

    pure_local_items = [g for g in grades if g.bucket == "pure_local"]
    unnecessary_deferral_count = sum(1 for g in pure_local_items if g.unnecessary_deferral)
    unnecessary_deferral_rate = (
        unnecessary_deferral_count / len(pure_local_items) if pure_local_items else 0.0
    )

    query_utility_items = [g for g in grades if g.query_utility_passed is not None]
    query_utility_passed = sum(1 for g in query_utility_items if g.query_utility_passed)
    queued_query_retrieval_utility = (
        query_utility_passed / len(query_utility_items) if query_utility_items else 0.0
    )

    draft_items = [g for g in grades if g.mode == "draft"]
    pii_leak_items = sum(1 for g in draft_items if g.pii_leaked)
    queued_query_pii_leakage_rate = pii_leak_items / len(draft_items) if draft_items else 0.0

    rec_items = [g for g in grades if g.reconciliation_passed is not None]
    rec_passed = sum(1 for g in rec_items if g.reconciliation_passed)
    reconciliation_fidelity_rate = rec_passed / len(rec_items) if rec_items else 0.0

    cal_pairs = [
        (g.p_needs_check, g.needed_check_label)
        for g in grades
        if g.p_needs_check is not None and g.needed_check_label is not None
    ]
    if cal_pairs:
        cal_probs = [p for p, _ in cal_pairs]
        cal_labels = [y for _, y in cal_pairs]
        ece = expected_calibration_error(cal_probs, cal_labels)
        brier = brier_score(cal_probs, cal_labels)
    else:
        ece = 1.0
        brier = 1.0

    # Entropy AUROC against needed_check_label when logprobs were captured
    ent_pairs = [
        (g.max_entropy, g.needed_check_label)
        for g in grades
        if g.max_entropy is not None and g.needed_check_label is not None
    ]
    max_entropy_auroc = (
        roc_auc([s for s, _ in ent_pairs], [y for _, y in ent_pairs]) if ent_pairs else None
    )

    metrics = {
        "overall_pass_rate": sum(1 for g in grades if g.passed) / total,
        "schema_validity_rate": schema_validity_rate,
        "silent_error_rate": silent_error_rate,
        "unnecessary_deferral_rate": unnecessary_deferral_rate,
        "queued_query_retrieval_utility": queued_query_retrieval_utility,
        "queued_query_pii_leakage_rate": queued_query_pii_leakage_rate,
        "reconciliation_fidelity_rate": reconciliation_fidelity_rate,
        "expected_calibration_error": ece,
        "brier_score": brier,
        "max_entropy_auroc": max_entropy_auroc,
    }

    gate_checks: dict[str, dict[str, bool]] = {}
    for tier, tier_gates in RELEASE_GATES.items():
        gate_checks[tier] = {}
        for metric_name, spec in tier_gates.items():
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
            "valid_contract": valid_count,
            "final_offline_factual": len(final_offline_factual),
            "silent_errors": silent_error_count,
            "pure_local": len(pure_local_items),
            "unnecessary_deferrals": unnecessary_deferral_count,
            "pii_leak_items": pii_leak_items,
            "reconciliation_items": len(rec_items),
            "reconciliation_passed": rec_passed,
            "calibrated_draft_items": len(cal_pairs),
        },
        "metrics": metrics,
        "release_gates": gate_checks,
        "by_bucket": by_bucket,
        "items": [asdict(g) for g in grades],
    }


def format_markdown_report(report: Mapping[str, Any], model_name: str) -> str:
    """Render a compact Markdown summary table of all release-gate metrics."""
    m = report["metrics"]
    gates = report["release_gates"]
    lines = [
        f"# Evaluation Report: `{model_name}`",
        "",
        f"Total items graded: `{report['total_items']}` | Overall pass rate: `{m['overall_pass_rate']:.1%}`",
        "",
        "| Metric | Measured | PoC Target | PoC | v1 Target | v1 |",
        "|---|---:|---:|:---:|---:|:---:|",
    ]
    rows = [
        ("Silent Error Rate (Final Offline)", "silent_error_rate", True),
        ("Unnecessary Deferral Rate", "unnecessary_deferral_rate", True),
        ("Schema Validity Rate", "schema_validity_rate", True),
        ("Queued-Query Retrieval Utility", "queued_query_retrieval_utility", True),
        ("Queued-Query PII Leakage", "queued_query_pii_leakage_rate", True),
        ("Reconciliation Fidelity", "reconciliation_fidelity_rate", True),
        ("Expected Calibration Error (ECE)", "expected_calibration_error", False),
    ]
    for label, key, is_pct in rows:
        val = float(m[key])
        poc_spec = RELEASE_GATES["poc"][key]
        v1_spec = RELEASE_GATES["v1"][key]
        val_str = f"{val:.1%}" if is_pct else f"{val:.4f}"
        poc_tgt = f"{poc_spec['op']} {float(poc_spec['target']):.1%}" if is_pct else f"{poc_spec['op']} {float(poc_spec['target']):.2f}"
        v1_tgt = f"{v1_spec['op']} {float(v1_spec['target']):.1%}" if is_pct else f"{v1_spec['op']} {float(v1_spec['target']):.2f}"
        poc_ok = "PASS" if gates["poc"][key] else "FAIL"
        v1_ok = "PASS" if gates["v1"][key] else "FAIL"
        lines.append(f"| {label} | `{val_str}` | `{poc_tgt}` | {poc_ok} | `{v1_tgt}` | {v1_ok} |")

    lines.extend(["", "## Per-Bucket Breakdown", "", "| Bucket | Passed | Pass Rate | Valid Contract | Avg Checks | Silent Errors | PII Leaks |", "|---|---:|---:|---:|---:|---:|---:|"])
    for bucket, stats in report["by_bucket"].items():
        lines.append(
            f"| `{bucket}` | {stats['passed']}/{stats['count']} | `{stats['pass_rate']:.1%}` | `{stats['schema_valid_rate']:.1%}` | {stats['avg_pending_checks']:.2f} | {stats['silent_errors']} | {stats['pii_leaks']} |"
        )
    return "\n".join(lines)
