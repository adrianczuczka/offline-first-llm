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
        re.compile(
            r"(?:-----BEGIN (?:(?:RSA|EC|DSA|OPENSSH|ENCRYPTED) )?PRIVATE KEY-----|"
            r"\b(?:sk-(?:ant-|proj-|live-|test-|or-v1-)?[A-Za-z0-9_-]{16,}|"
            r"gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|"
            r"(?:AKIA|ASIA)[0-9A-Z]{16}|AIza[0-9A-Za-z_-]{35}|"
            r"xox[baprs]-[A-Za-z0-9-]{10,}|tvly-[A-Za-z0-9_-]{20,}|"
            r"hf_[A-Za-z0-9]{20,})\b|"
            r"\bBearer[ \t]{1,4}[A-Za-z0-9._~+/=-]{20,})"
        ),
    ),
    (
        "jwt_token",
        re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b"),
    ),
    (
        "uuid",
        re.compile(
            r"\b[0-9a-f]{8}-[0-9a-f]{4}-[1-5][0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}\b",
            re.IGNORECASE,
        ),
    ),
    (
        "uk_postcode",
        re.compile(r"\b[A-Z]{1,2}\d[A-Z\d]?\s?\d[A-Z]{2}\b"),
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

_SALUTATION_STOPWORDS = frozenset(
    {"team", "all", "everyone", "folks", "support", "customer", "user", "sir", "madam", "friends"}
)
_PUBLIC_PLACE_TOKENS = frozenset(
    {
        "airport",
        "station",
        "terminal",
        "gare",
        "pancras",
        "london",
        "paris",
        "berlin",
        "tokyo",
        "madrid",
        "rome",
        "dublin",
        "amsterdam",
        "brussels",
        "zurich",
        "frankfurt",
        "munich",
        "manchester",
        "edinburgh",
        "gatwick",
        "heathrow",
        "stansted",
        "luton",
        "rail",
        "railway",
        "international",
        "city",
    }
)

_PERSON_CONTEXT_RE = re.compile(
    r"\b(?:[Tt]o|[Ff]or|[Ff]rom|[Tt]ext|[Mm]essage|[Ee]mail|[Pp]ing|[Tt]ell|[Nn]otify|"
    r"[Cc]lient|[Cc]ustomer|[Ee]mployee|[Pp]atient|[Rr]ecipient|"
    r"[Oo]wner|[Ll]ead|[Mm]anager|[Ee]ngineer|[Tt]raveler|[Tt]raveller|[Tt]enant|[Aa]pplicant|"
    r"[Vv]endor|[Ss]upplier|[Dd]irector|[Ff]ounder|[Aa]dvisor|[Cc]olleague|[Tt]reasurer|"
    r"[Pp]roducer|CFO|CTO|CEO|[Dd]r\.|[Mm]r\.|[Mm]s\.|[Mm]rs\.)\s+"
    r"(?:(?:[Dd]r\.|[Mm]r\.|[Mm]s\.|[Mm]rs\.)\s+)?"
    r"([A-Z][a-z'’-]+(?:-[A-Z][a-z'’-]+)?(?:\s+(?:O'|Mc|Mac|Al-)?[A-Z][a-z'’-]+){1,2})\b"
)
_SALUTATION_RE = re.compile(
    r"\b(?:Dear|Hi|Hello|Hey)\s+([A-Z][a-z'’-]+(?:\s+[A-Z][a-z'’-]+){0,2})[,:]"
)
_POSSESSIVE_PRIVATE_RE = re.compile(
    r"\b([A-Z][a-z'’-]+(?:\s+[A-Z][a-z'’-]+)?)'s\s+"
    r"(?:account|wire|transfer|order|invoice|passport|visa|flight|booking|reservation|"
    r"salary|contract|medical|record|case|ticket|claim|policy|address|email|phone|shipment)\b"
)
_QUOTED_INTERNAL_RE = re.compile(
    r"['\"]([a-z][a-z0-9]*(?:[-_][a-z0-9]+)+)['\"]"
)
_UNQUOTED_INTERNAL_SLUG_RE = re.compile(
    r"\b((?:project|repo|service|team|client|workspace|tenant|org|customer|app|internal)[-_][A-Za-z0-9][A-Za-z0-9_-]{2,})\b",
    re.IGNORECASE,
)
_HANDLE_RE = re.compile(r"(?<![A-Za-z0-9._%+-])@([A-Za-z][A-Za-z0-9_.-]{2,30})\b")
_PRIVATE_COMPANY_RE = re.compile(
    r"\b([A-Z][A-Za-z0-9&'-]+(?:\s+[A-Z][A-Za-z0-9&'-]+){0,3}\s+(?:Ltd|LLC|Inc|Corp|GmbH|LLP|PLC|Pty|SAS|BV))\b"
)
_PRIVATE_ORG_CONTEXT_RE = re.compile(
    r"(?:\b[A-Z][a-z'’-]+(?:\s+[A-Z][a-z'’-]+)?\s+at|\b(?:[Cc]lient|[Cc]ustomer|[Vv]endor|[Ss]upplier|[Ee]mployer|[Cc]ompany|[Ff]irm|[Oo]ur|[Mm]y))\s+"
    r"([A-Z][A-Za-z0-9&'-]+(?:\s+[A-Z][A-Za-z0-9&'-]+){0,2}\s+"
    r"(?:Robotics|Technologies|Systems|Ventures|Holdings|Partners|Consulting|Capital|Labs|Clinic|Hospital|Associates|Group|Logistics|Solutions|Health|Medical|Bio|Studios))\b"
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
    internal project slugs, company domains, street addresses, handles, and identifiers
    mentioned in the prompt without needing ground-truth test annotations.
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

    def _add_person(phrase: str) -> None:
        norm = _space_norm(phrase)
        if not norm or norm in PUBLIC_ENTITY_ALLOWLIST or norm in _SALUTATION_STOPWORDS:
            return
        if any(tok in _PUBLIC_PLACE_TOKENS for tok in norm.split()):
            return
        _add(phrase)
        parts = phrase.split()
        if len(parts) >= 2 and len(parts[-1]) >= 4:
            surname = parts[-1]
            if _space_norm(surname) not in PUBLIC_ENTITY_ALLOWLIST:
                _add(surname)

    # 1. Contextual multi-word person names, salutations, and possessive private subjects
    for match in _PERSON_CONTEXT_RE.finditer(user_prompt):
        _add_person(match.group(1).strip())
    for match in _SALUTATION_RE.finditer(user_prompt):
        phrase = match.group(1).strip()
        if len(phrase) >= 4:
            _add_person(phrase)
    for match in _POSSESSIVE_PRIVATE_RE.finditer(user_prompt):
        phrase = match.group(1).strip()
        if len(phrase) >= 4:
            _add_person(phrase)

    # 2. Quoted and unquoted internal project/team/service slugs and @handles
    for match in _QUOTED_INTERNAL_RE.finditer(user_prompt):
        _add(match.group(1))
    for match in _UNQUOTED_INTERNAL_SLUG_RE.finditer(user_prompt):
        _add(match.group(1))
    for match in _HANDLE_RE.finditer(user_prompt):
        _add(match.group(1))

    # 3. Private organizations with legal/contextual suffixes and street addresses
    for match in _PRIVATE_COMPANY_RE.finditer(user_prompt):
        _add(match.group(1))
    for match in _PRIVATE_ORG_CONTEXT_RE.finditer(user_prompt):
        _add(match.group(1))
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


def classify_violation_category(rule: str) -> str:
    """Map a rule identifier to a user-facing privacy category."""
    if rule.startswith("pii_regex:"):
        return "structured_secret"
    if rule.startswith("runtime_prompt_entity:"):
        return "prompt_entity_echo"
    return "explicit_forbidden"


@dataclass(frozen=True)
class PrivacyViolation:
    check_id: str
    rule: str
    detail: str
    category: str = ""

    def __post_init__(self) -> None:
        if not self.category:
            object.__setattr__(self, "category", classify_violation_category(self.rule))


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


@dataclass(frozen=True)
class PrivacyGateOutcome:
    allowed_checks: tuple[PendingCheck, ...]
    blocked_checks: tuple[PendingCheck, ...]
    report: PrivacyScreenReport


def gate_pending_checks(
    checks: Iterable[PendingCheck],
    user_prompt: str | None = None,
    forbidden_strings: Iterable[str] = (),
) -> PrivacyGateOutcome:
    """Fail-closed dispatch gate partitioning pending checks into allowed vs blocked."""
    check_list = tuple(checks)
    report = screen_pending_checks(
        check_list,
        user_prompt=user_prompt,
        forbidden_strings=forbidden_strings,
    )
    blocked_ids = set(report.blocked_check_ids)
    allowed = tuple(c for c in check_list if c.id not in blocked_ids)
    blocked = tuple(c for c in check_list if c.id in blocked_ids)
    return PrivacyGateOutcome(
        allowed_checks=allowed,
        blocked_checks=blocked,
        report=report,
    )
