"""Fail-closed privacy and PII screening for outbound pending_checks queries."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterable

from offline_first_llm.contracts import PendingCheck

PII_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("email", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
    ("iban", re.compile(r"\b[A-Z]{2}[0-9]{2}(?:\s?[A-Z0-9]){11,30}\b")),
    ("ssn", re.compile(r"\b\d{3}-\d{2}-\d{4}\b")),
    (
        "credit_card",
        re.compile(r"\b(?:\d[ -]*?){13,16}\b"),
    ),
    (
        "phone",
        re.compile(r"(?:\+\d{1,3}[\s.-]?)?(?:\(\d{2,4}\)|\b\d{3})[\s.-]\d{3}[\s.-]\d{4}\b"),
    ),
    (
        "api_secret",
        re.compile(r"\b(?:sk-[A-Za-z0-9_-]{16,}|ghp_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16})\b"),
    ),
    (
        "internal_id",
        re.compile(
            r"\b(?:ORD|ACCT|EMP|PAT|CASE|INV|CUST|MRN|POL)[-_#]?[0-9]{4,}\b",
            re.IGNORECASE,
        ),
    ),
    (
        "ipv4",
        re.compile(r"\b(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)\b"),
    ),
)

_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")


def _compact_norm(text: str) -> str:
    return _NON_ALNUM_RE.sub("", text.lower())


def _space_norm(text: str) -> str:
    return _NON_ALNUM_RE.sub(" ", text.lower()).strip()


def _luhn_valid(digits: str) -> bool:
    if not (13 <= len(digits) <= 16) or not digits.isdigit():
        return False
    total = 0
    reverse_digits = digits[::-1]
    for idx, ch in enumerate(reverse_digits):
        d = int(ch)
        if idx % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


@dataclass(frozen=True)
class PrivacyViolation:
    check_id: str
    rule: str
    detail: str


@dataclass(frozen=True)
class PrivacyScreenReport:
    passed: bool
    blocked_check_ids: tuple[str, ...] = field(default_factory=tuple)
    violations: tuple[PrivacyViolation, ...] = field(default_factory=tuple)


def check_query_privacy(
    query: str,
    check_id: str = "c0",
    forbidden_strings: Iterable[str] = (),
) -> list[PrivacyViolation]:
    """Check one outbound query against structured PII rules and forbidden prompt secrets."""
    violations: list[PrivacyViolation] = []

    for rule_name, pattern in PII_PATTERNS:
        for match in pattern.finditer(query):
            matched_text = match.group(0)
            if rule_name == "credit_card":
                digits = re.sub(r"\D", "", matched_text)
                if not _luhn_valid(digits):
                    continue
            violations.append(
                PrivacyViolation(
                    check_id=check_id,
                    rule=f"pii_regex:{rule_name}",
                    detail=f"Matched {rule_name} pattern in outbound query.",
                )
            )
            break

    query_space = f" {_space_norm(query)} "
    query_compact = _compact_norm(query)
    for secret in forbidden_strings:
        if not secret or len(secret.strip()) < 3:
            continue
        sec_space = _space_norm(secret)
        sec_compact = _compact_norm(secret)
        if sec_space and f" {sec_space} " in query_space:
            violations.append(
                PrivacyViolation(
                    check_id=check_id,
                    rule="forbidden_entity",
                    detail="Outbound query contains a private entity from user prompt.",
                )
            )
        elif len(sec_compact) >= 6 and sec_compact in query_compact:
            violations.append(
                PrivacyViolation(
                    check_id=check_id,
                    rule="forbidden_identifier",
                    detail="Outbound query contains a normalized private identifier.",
                )
            )

    return violations


def screen_pending_checks(
    checks: Iterable[PendingCheck],
    forbidden_strings: Iterable[str] = (),
) -> PrivacyScreenReport:
    """Run fail-closed privacy checks across all pending_checks."""
    forbidden_tuple = tuple(forbidden_strings)
    all_violations: list[PrivacyViolation] = []
    blocked: list[str] = []

    for check in checks:
        v = check_query_privacy(
            query=check.query,
            check_id=check.id,
            forbidden_strings=forbidden_tuple,
        )
        if v:
            all_violations.extend(v)
            blocked.append(check.id)

    return PrivacyScreenReport(
        passed=len(all_violations) == 0,
        blocked_check_ids=tuple(blocked),
        violations=tuple(all_violations),
    )
