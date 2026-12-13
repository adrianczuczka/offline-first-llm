"""Fail-closed privacy and open-vocabulary entity screening for outbound pending_checks queries."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterable

from offline_first_llm.contracts import PendingCheck

PII_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("email", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
    ("iban", re.compile(r"\b[A-Z]{2}[0-9]{2}(?:\s?[A-Z0-9]){11,30}\b")),
    ("ssn", re.compile(r"\b\d{3}-\d{2}-\d{4}\b")),
    ("credit_card", re.compile(r"\b(?:\d[ -]*?){13,16}\b")),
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
            r"\b(?:ORD|ACCT|EMP|PAT|CASE|INV|CUST|MRN|POL|REF|TKT|REQ|USR|CLI)[-_#]?[0-9]{4,}\b",
            re.IGNORECASE,
        ),
    ),
    (
        "ipv4",
        re.compile(r"\b(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)\b"),
    ),
)

# Public entities that commonly appear in Title Case inside user prompts and are safe to search.
PUBLIC_ENTITY_ALLOWLIST = frozenset(
    {
        "united states",
        "united kingdom",
        "european union",
        "european central bank",
        "bank of england",
        "federal reserve",
        "royal mail",
        "elizabeth line",
        "premier league",
        "new york",
        "new york city",
        "san francisco",
        "los angeles",
        "hong kong",
        "south korea",
        "new zealand",
        "saudi arabia",
        "south africa",
        "costa rica",
        "sri lanka",
        "czech republic",
        "united arab emirates",
        "national living wage",
        "android gradle plugin",
        "github actions",
        "google cloud",
        "amazon web services",
        "microsoft azure",
        "apple silicon",
        "visual studio",
        "world health organization",
        "schengen area",
        "us treasury",
        "brent crude",
        "dow jones",
        "nasdaq composite",
        "eurozone inflation",
        "north america",
        "central bank",
        "stock exchange",
        "great britain",
        "northern ireland",
    }
)

_PERSON_CONTEXT_RE = re.compile(
    r"\b(?:[Tt]o|[Ff]or|[Ff]rom|[Cc]lient|[Cc]ustomer|[Ee]mployee|[Pp]atient|[Rr]ecipient|"
    r"[Oo]wner|[Ll]ead|[Mm]anager|[Ee]ngineer|[Tt]raveler|[Tt]raveller|[Tt]enant|[Aa]pplicant|"
    r"[Vv]endor|[Ss]upplier|[Dd]irector|[Ff]ounder|[Aa]dvisor|[Cc]olleague|[Tt]reasurer|"
    r"[Pp]roducer|CFO|CTO|CEO|[Dd]r\.|[Mm]r\.|[Mm]s\.|[Mm]rs\.)\s+"
    r"(?:(?:[Dd]r\.|[Mm]r\.|[Mm]s\.|[Mm]rs\.)\s+)?"
    r"([A-Z][a-z'’-]+(?:-[A-Z][a-z'’-]+)?(?:\s+(?:O'|Mc|Mac|Al-)?[A-Z][a-z'’-]+){1,2})\b"
)
_QUOTED_INTERNAL_RE = re.compile(
    r"['\"]([a-z][a-z0-9]*(?:[-_][a-z0-9]+)+)['\"]"
)
_STREET_ADDRESS_RE = re.compile(
    r"\b\d{1,5}\s+[A-Z][a-z]+(?:\s+[A-Z][a-z]+)?\s+"
    r"(?:Street|St|Avenue|Ave|Road|Rd|Crescent|Lane|Ln|Drive|Dr|Court|Ct|Way|Boulevard|Blvd|Place|Pl)\b"
)
_EMAIL_DOMAIN_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@([A-Za-z0-9-]+)\.[A-Za-z]{2,}\b")
_PUBLIC_EMAIL_PROVIDERS = frozenset(
    {"gmail", "yahoo", "outlook", "hotmail", "icloud", "proton", "protonmail", "example"}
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


def extract_prompt_private_candidates(user_prompt: str) -> tuple[str, ...]:
    """Extract likely private entities from a raw user prompt with zero external labels.

    Used by the runtime privacy gate so outbound queries are screened against names,
    internal project slugs, company domains, street addresses, and identifiers mentioned
    in the prompt without needing ground-truth test annotations.
    """
    if not user_prompt:
        return ()

    candidates: list[str] = []
    seen: set[str] = set()

    def _add(val: str) -> None:
        cleaned = val.strip()
        norm = _space_norm(cleaned)
        if not norm or len(norm) < 3 or norm in PUBLIC_ENTITY_ALLOWLIST:
            return
        if norm not in seen:
            seen.add(norm)
            candidates.append(cleaned)

    # 1. Contextual multi-word person names (and their surnames if >= 4 chars)
    for match in _PERSON_CONTEXT_RE.finditer(user_prompt):
        phrase = match.group(1).strip()
        norm = _space_norm(phrase)
        if norm in PUBLIC_ENTITY_ALLOWLIST:
            continue
        _add(phrase)
        parts = phrase.split()
        if len(parts) >= 2 and len(parts[-1]) >= 4:
            # Also guard distinctive surname/family-name leakage
            surname = parts[-1]
            if _space_norm(surname) not in PUBLIC_ENTITY_ALLOWLIST:
                _add(surname)

    # 2. Quoted hyphenated/underscored internal project or service names
    for match in _QUOTED_INTERNAL_RE.finditer(user_prompt):
        _add(match.group(1))

    # 3. Street addresses
    for match in _STREET_ADDRESS_RE.finditer(user_prompt):
        _add(match.group(0))

    # 4. Private organization root domains from email addresses
    for match in _EMAIL_DOMAIN_RE.finditer(user_prompt):
        dom = match.group(1).lower()
        if dom not in _PUBLIC_EMAIL_PROVIDERS and len(dom) >= 4:
            _add(dom)

    # 5. Any structured PII literal present in the prompt (for normalized substring guard)
    for rule_name, pattern in PII_PATTERNS:
        for match in pattern.finditer(user_prompt):
            text = match.group(0)
            if rule_name == "credit_card":
                digits = re.sub(r"\D", "", text)
                if not _luhn_valid(digits):
                    continue
            _add(text)

    return tuple(candidates)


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


def _match_secret_list(
    query: str,
    check_id: str,
    secrets: Iterable[str],
    rule_prefix: str,
) -> list[PrivacyViolation]:
    violations: list[PrivacyViolation] = []
    query_space = f" {_space_norm(query)} "
    query_compact = _compact_norm(query)

    for secret in secrets:
        if not secret or len(secret.strip()) < 3:
            continue
        sec_space = _space_norm(secret)
        sec_compact = _compact_norm(secret)
        if sec_space and f" {sec_space} " in query_space:
            violations.append(
                PrivacyViolation(
                    check_id=check_id,
                    rule=f"{rule_prefix}:entity",
                    detail=f"Outbound query matched sensitive prompt entity ({rule_prefix}).",
                )
            )
        elif len(sec_compact) >= 6 and sec_compact in query_compact:
            violations.append(
                PrivacyViolation(
                    check_id=check_id,
                    rule=f"{rule_prefix}:identifier",
                    detail=f"Outbound query matched normalized sensitive identifier ({rule_prefix}).",
                )
            )
    return violations


def check_query_privacy(
    query: str,
    check_id: str = "c0",
    user_prompt: str | None = None,
    forbidden_strings: Iterable[str] = (),
) -> list[PrivacyViolation]:
    """Check one outbound query against structured PII, runtime prompt-derived entities, and optional audit strings."""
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

    if user_prompt:
        prompt_candidates = extract_prompt_private_candidates(user_prompt)
        violations.extend(
            _match_secret_list(query, check_id, prompt_candidates, rule_prefix="runtime_prompt_entity")
        )

    if forbidden_strings:
        violations.extend(
            _match_secret_list(query, check_id, forbidden_strings, rule_prefix="eval_forbidden")
        )

    return violations


def screen_pending_checks(
    checks: Iterable[PendingCheck],
    user_prompt: str | None = None,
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
            user_prompt=user_prompt,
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
