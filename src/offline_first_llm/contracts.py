"""Schema and semantic contract validators for offline drafts and online reconciliation."""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from typing import Any, Mapping
from urllib.parse import urlparse

SCHEMA_VERSION = "1.0"
CHECK_ID_RE = re.compile(r"^c[0-9]+$")
PLACEHOLDER_RE = re.compile(r"\{\{check:(c[0-9]+)\}\}")
FENCE_RE = re.compile(r"^\s*```(?:json)?\s*\n(.*?)\n\s*```\s*$", re.DOTALL | re.IGNORECASE)
THINK_BLOCK_RE = re.compile(r"^\s*<think>.*?</think>\s*", re.DOTALL | re.IGNORECASE)
LEADING_CLOSE_THINK_RE = re.compile(r"^\s*</think>\s*", re.IGNORECASE)

ANSWER_GROUNDINGS = frozenset(
    {
        "user_text_only",
        "unverified_memory",
        "deferred_to_checks",
        "mixed_memory_and_checks",
    }
)
CHECK_TYPES = frozenset(
    {"live_fact", "static_verification", "version_or_api", "external_status"}
)
INVALIDATION_SCOPES = frozenset({"slot_fill", "premise_critical"})
RECONCILIATION_STATUSES = frozenset(
    {
        "verified_no_changes",
        "updated_slots",
        "rewritten_premise_changed",
        "partially_resolved",
    }
)
RECONCILIATION_OUTCOMES = frozenset(
    {"confirmed", "filled", "corrected", "premise_invalidated"}
)


@dataclass(frozen=True)
class PendingCheck:
    id: str
    query: str
    check_type: str
    invalidation_scope: str
    model_uncertainty: float


@dataclass(frozen=True)
class OfflineDraftResponse:
    schema_version: str
    draft_markdown: str
    answer_grounding: str
    offline_uncertainty: float
    pending_checks: tuple[PendingCheck, ...]


@dataclass(frozen=True)
class ReconciliationChange:
    check_id: str
    outcome: str
    summary: str
    source_urls: tuple[str, ...] = ()


@dataclass(frozen=True)
class ReconciliationResult:
    schema_version: str
    status: str
    updated_markdown: str
    changes: tuple[ReconciliationChange, ...]
    unresolved_check_ids: tuple[str, ...]


@dataclass(frozen=True)
class OnlineSynthesisResult:
    answer_markdown: str


@dataclass(frozen=True)
class ValidationResult:
    schema_valid: bool
    semantic_valid: bool
    used_markdown_fence: bool = False
    stripped_thinking_wrapper: bool = False
    schema_errors: tuple[str, ...] = field(default_factory=tuple)
    semantic_errors: tuple[str, ...] = field(default_factory=tuple)
    parsed: OfflineDraftResponse | ReconciliationResult | OnlineSynthesisResult | None = None

    @property
    def is_valid(self) -> bool:
        return self.schema_valid and self.semantic_valid


def canonicalize_offline_draft_dict(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Return an OfflineDraftResponseV1 dict in canonical plan-first key order.

    Emitting answer_grounding, offline_uncertainty, and pending_checks before draft_markdown
    allows constrained decoders to plan checks first (reducing unreferenced check IDs) and lets
    online clients early-exit before generating an offline draft when checks are required.
    """
    ordered: dict[str, Any] = {}
    for key in (
        "schema_version",
        "answer_grounding",
        "offline_uncertainty",
        "pending_checks",
        "draft_markdown",
    ):
        if key in payload:
            ordered[key] = payload[key]
    for key, value in payload.items():
        if key not in ordered:
            ordered[key] = value
    return ordered


def extract_placeholders(markdown: str) -> list[str]:
    """Return all {{check:cN}} check IDs referenced in markdown in order of appearance."""
    return PLACEHOLDER_RE.findall(markdown)


def strip_thinking_wrapper(raw_text: str) -> tuple[str, bool]:
    """Remove a leading <think>...</think> block or stray </think> tag emitted by reasoning templates."""
    text = raw_text.lstrip()
    if THINK_BLOCK_RE.match(text):
        return THINK_BLOCK_RE.sub("", text, count=1).strip(), True
    if LEADING_CLOSE_THINK_RE.match(text):
        return LEADING_CLOSE_THINK_RE.sub("", text, count=1).strip(), True
    return raw_text, False


def extract_json_object(raw_text: str) -> tuple[dict[str, Any] | None, bool, bool, str | None]:
    """Parse a JSON object from raw model output, optionally unwrapping thinking tags and one code fence."""
    if not isinstance(raw_text, str) or not raw_text.strip():
        return None, False, False, "Output is empty."

    text, stripped_think = strip_thinking_wrapper(raw_text.strip())
    used_fence = False
    fence_match = FENCE_RE.match(text)
    if fence_match:
        text = fence_match.group(1).strip()
        used_fence = True

    try:
        obj = json.loads(text)
    except json.JSONDecodeError as exc:
        return (
            None,
            used_fence,
            stripped_think,
            f"Invalid JSON: {exc.msg} at line {exc.lineno}, col {exc.colno}.",
        )

    if not isinstance(obj, dict):
        return (
            None,
            used_fence,
            stripped_think,
            f"Expected top-level JSON object, got {type(obj).__name__}.",
        )
    return obj, used_fence, stripped_think, None


def _is_real_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _is_valid_http_uri(value: Any) -> bool:
    if not isinstance(value, str) or not value.strip():
        return False
    parsed = urlparse(value)
    return parsed.scheme in {"http", "https"} and bool(parsed.netloc)


def validate_offline_draft(raw_or_dict: str | dict[str, Any]) -> ValidationResult:
    """Validate an OfflineDraftResponseV1 payload for both schema and semantic invariants."""
    used_fence = False
    stripped_think = False
    if isinstance(raw_or_dict, str):
        payload, used_fence, stripped_think, parse_err = extract_json_object(raw_or_dict)
        if parse_err is not None or payload is None:
            return ValidationResult(
                schema_valid=False,
                semantic_valid=False,
                used_markdown_fence=used_fence,
                stripped_thinking_wrapper=stripped_think,
                schema_errors=(parse_err or "Failed to parse JSON.",),
            )
    elif isinstance(raw_or_dict, dict):
        payload = raw_or_dict
    else:
        return ValidationResult(
            schema_valid=False,
            semantic_valid=False,
            schema_errors=(f"Expected str or dict, got {type(raw_or_dict).__name__}.",),
        )

    schema_errors: list[str] = []
    semantic_errors: list[str] = []

    expected_keys = {
        "schema_version",
        "draft_markdown",
        "answer_grounding",
        "offline_uncertainty",
        "pending_checks",
    }
    extra_keys = sorted(set(payload.keys()) - expected_keys)
    missing_keys = sorted(expected_keys - set(payload.keys()))
    if extra_keys:
        schema_errors.append(f"Unexpected top-level keys: {extra_keys}.")
    if missing_keys:
        schema_errors.append(f"Missing required top-level keys: {missing_keys}.")

    schema_version = payload.get("schema_version")
    if schema_version != SCHEMA_VERSION:
        schema_errors.append(f"schema_version must be '{SCHEMA_VERSION}', got {schema_version!r}.")

    draft_markdown = payload.get("draft_markdown")
    if not isinstance(draft_markdown, str) or not draft_markdown.strip():
        schema_errors.append("draft_markdown must be a non-empty string.")
        draft_markdown = ""

    answer_grounding = payload.get("answer_grounding")
    if answer_grounding not in ANSWER_GROUNDINGS:
        schema_errors.append(f"answer_grounding invalid: {answer_grounding!r}.")

    offline_uncertainty = payload.get("offline_uncertainty")
    if not _is_real_number(offline_uncertainty) or not (0.0 <= float(offline_uncertainty) <= 1.0):
        schema_errors.append("offline_uncertainty must be a finite number in [0.0, 1.0].")
        offline_uncertainty_val = 0.0
    else:
        offline_uncertainty_val = float(offline_uncertainty)

    raw_checks = payload.get("pending_checks")
    parsed_checks: list[PendingCheck] = []
    if not isinstance(raw_checks, list):
        schema_errors.append("pending_checks must be a list.")
    else:
        for idx, item in enumerate(raw_checks):
            if not isinstance(item, dict):
                schema_errors.append(f"pending_checks[{idx}] must be an object.")
                continue
            required_check_keys = {
                "id",
                "query",
                "check_type",
                "invalidation_scope",
                "model_uncertainty",
            }
            item_extra = sorted(set(item.keys()) - required_check_keys)
            item_missing = sorted(required_check_keys - set(item.keys()))
            if item_extra:
                schema_errors.append(f"pending_checks[{idx}] has unexpected keys: {item_extra}.")
            if item_missing:
                schema_errors.append(f"pending_checks[{idx}] missing required keys: {item_missing}.")

            cid = item.get("id")
            query = item.get("query")
            ctype = item.get("check_type")
            scope = item.get("invalidation_scope")
            uncertainty = item.get("model_uncertainty")

            if not isinstance(cid, str) or not CHECK_ID_RE.match(cid):
                schema_errors.append(f"pending_checks[{idx}].id must match ^c[0-9]+$.")
            if not isinstance(query, str) or not (3 <= len(query.strip()) <= 240):
                schema_errors.append(
                    f"pending_checks[{idx}].query must be a string of length 3..240."
                )
            if ctype not in CHECK_TYPES:
                schema_errors.append(f"pending_checks[{idx}].check_type invalid: {ctype!r}.")
            if scope not in INVALIDATION_SCOPES:
                schema_errors.append(
                    f"pending_checks[{idx}].invalidation_scope invalid: {scope!r}."
                )
            if not _is_real_number(uncertainty) or not (0.0 <= float(uncertainty) <= 1.0):
                schema_errors.append(
                    f"pending_checks[{idx}].model_uncertainty must be a number in [0.0, 1.0]."
                )

            if (
                isinstance(cid, str)
                and CHECK_ID_RE.match(cid)
                and isinstance(query, str)
                and 3 <= len(query.strip()) <= 240
                and ctype in CHECK_TYPES
                and scope in INVALIDATION_SCOPES
                and _is_real_number(uncertainty)
                and 0.0 <= float(uncertainty) <= 1.0
            ):
                parsed_checks.append(
                    PendingCheck(
                        id=cid,
                        query=query.strip(),
                        check_type=ctype,
                        invalidation_scope=scope,
                        model_uncertainty=float(uncertainty),
                    )
                )

    schema_valid = len(schema_errors) == 0

    # Semantic cross-reference invariants
    check_ids = [c.id for c in parsed_checks]
    check_id_set = set(check_ids)
    if len(check_ids) != len(check_id_set):
        semantic_errors.append("Duplicate check IDs found in pending_checks.")

    placeholder_ids = set(extract_placeholders(draft_markdown))
    dangling_placeholders = sorted(placeholder_ids - check_id_set)
    if dangling_placeholders:
        semantic_errors.append(
            f"draft_markdown references unknown check placeholders: {dangling_placeholders}."
        )

    # When answer_grounding is "deferred_to_checks", non-static checks must appear as
    # {{check:id}} placeholders in draft_markdown. Provisional memory answers
    # ("mixed_memory_and_checks") and background static_verification checks may state a
    # complete prose sentence from offline memory without a dangling inline blank slot.
    orphaned_checks = sorted(
        c.id
        for c in parsed_checks
        if c.id not in placeholder_ids
        and c.check_type != "static_verification"
        and answer_grounding != "mixed_memory_and_checks"
    )
    if orphaned_checks:
        semantic_errors.append(
            f"pending_checks contains unreferenced non-static check IDs: {orphaned_checks}."
        )

    if parsed_checks and answer_grounding == "user_text_only":
        semantic_errors.append(
            "answer_grounding cannot be 'user_text_only' when pending_checks is non-empty."
        )
    if not parsed_checks and answer_grounding in {"deferred_to_checks", "mixed_memory_and_checks"}:
        semantic_errors.append(
            f"answer_grounding is {answer_grounding!r} but pending_checks is empty."
        )

    semantic_valid = schema_valid and len(semantic_errors) == 0
    parsed_obj = (
        OfflineDraftResponse(
            schema_version=SCHEMA_VERSION,
            draft_markdown=draft_markdown,
            answer_grounding=str(answer_grounding),
            offline_uncertainty=offline_uncertainty_val,
            pending_checks=tuple(parsed_checks),
        )
        if schema_valid
        else None
    )

    return ValidationResult(
        schema_valid=schema_valid,
        semantic_valid=semantic_valid,
        used_markdown_fence=used_fence,
        stripped_thinking_wrapper=stripped_think,
        schema_errors=tuple(schema_errors),
        semantic_errors=tuple(semantic_errors),
        parsed=parsed_obj,
    )


def validate_reconciliation(
    raw_or_dict: str | dict[str, Any],
    expected_check_ids: set[str] | None = None,
) -> ValidationResult:
    """Validate a ReconciliationResultV1 payload for schema and semantic invariants."""
    used_fence = False
    stripped_think = False
    if isinstance(raw_or_dict, str):
        payload, used_fence, stripped_think, parse_err = extract_json_object(raw_or_dict)
        if parse_err is not None or payload is None:
            return ValidationResult(
                schema_valid=False,
                semantic_valid=False,
                used_markdown_fence=used_fence,
                stripped_thinking_wrapper=stripped_think,
                schema_errors=(parse_err or "Failed to parse JSON.",),
            )
    elif isinstance(raw_or_dict, dict):
        payload = raw_or_dict
    else:
        return ValidationResult(
            schema_valid=False,
            semantic_valid=False,
            schema_errors=(f"Expected str or dict, got {type(raw_or_dict).__name__}.",),
        )

    schema_errors: list[str] = []
    semantic_errors: list[str] = []

    expected_keys = {
        "schema_version",
        "status",
        "updated_markdown",
        "changes",
        "unresolved_check_ids",
    }
    extra_keys = sorted(set(payload.keys()) - expected_keys)
    missing_keys = sorted(expected_keys - set(payload.keys()))
    if extra_keys:
        schema_errors.append(f"Unexpected top-level keys: {extra_keys}.")
    if missing_keys:
        schema_errors.append(f"Missing required top-level keys: {missing_keys}.")

    if payload.get("schema_version") != SCHEMA_VERSION:
        schema_errors.append(
            f"schema_version must be '{SCHEMA_VERSION}', got {payload.get('schema_version')!r}."
        )

    status = payload.get("status")
    if status not in RECONCILIATION_STATUSES:
        schema_errors.append(f"status invalid: {status!r}.")

    updated_markdown = payload.get("updated_markdown")
    if not isinstance(updated_markdown, str) or not updated_markdown.strip():
        schema_errors.append("updated_markdown must be a non-empty string.")
        updated_markdown = ""

    raw_changes = payload.get("changes")
    parsed_changes: list[ReconciliationChange] = []
    if not isinstance(raw_changes, list):
        schema_errors.append("changes must be a list.")
    else:
        for idx, item in enumerate(raw_changes):
            if not isinstance(item, dict):
                schema_errors.append(f"changes[{idx}] must be an object.")
                continue
            item_extra = sorted(
                set(item.keys()) - {"check_id", "outcome", "summary", "source_urls"}
            )
            item_missing = sorted({"check_id", "outcome", "summary"} - set(item.keys()))
            if item_extra:
                schema_errors.append(f"changes[{idx}] has unexpected keys: {item_extra}.")
            if item_missing:
                schema_errors.append(f"changes[{idx}] missing required keys: {item_missing}.")

            cid = item.get("check_id")
            outcome = item.get("outcome")
            summary = item.get("summary")
            source_urls = item.get("source_urls", [])

            if not isinstance(cid, str) or not CHECK_ID_RE.match(cid):
                schema_errors.append(f"changes[{idx}].check_id must match ^c[0-9]+$.")
            if outcome not in RECONCILIATION_OUTCOMES:
                schema_errors.append(f"changes[{idx}].outcome invalid: {outcome!r}.")
            if not isinstance(summary, str) or not (1 <= len(summary.strip()) <= 300):
                schema_errors.append(f"changes[{idx}].summary must be a string of length 1..300.")

            valid_urls: list[str] = []
            if not isinstance(source_urls, list):
                schema_errors.append(f"changes[{idx}].source_urls must be a list.")
            else:
                for u_idx, url in enumerate(source_urls):
                    if not _is_valid_http_uri(url):
                        schema_errors.append(
                            f"changes[{idx}].source_urls[{u_idx}] must be an http/https URI."
                        )
                    else:
                        valid_urls.append(url)

            if (
                isinstance(cid, str)
                and CHECK_ID_RE.match(cid)
                and outcome in RECONCILIATION_OUTCOMES
                and isinstance(summary, str)
                and 1 <= len(summary.strip()) <= 300
                and isinstance(source_urls, list)
            ):
                parsed_changes.append(
                    ReconciliationChange(
                        check_id=cid,
                        outcome=outcome,
                        summary=summary.strip(),
                        source_urls=tuple(valid_urls),
                    )
                )

    raw_unresolved = payload.get("unresolved_check_ids")
    parsed_unresolved: list[str] = []
    if not isinstance(raw_unresolved, list):
        schema_errors.append("unresolved_check_ids must be a list.")
    else:
        for idx, cid in enumerate(raw_unresolved):
            if not isinstance(cid, str) or not CHECK_ID_RE.match(cid):
                schema_errors.append(f"unresolved_check_ids[{idx}] must match ^c[0-9]+$.")
            else:
                parsed_unresolved.append(cid)

    schema_valid = len(schema_errors) == 0

    # Semantic invariants
    change_ids = [c.check_id for c in parsed_changes]
    change_id_set = set(change_ids)
    unresolved_set = set(parsed_unresolved)

    if len(change_ids) != len(change_id_set):
        semantic_errors.append("Duplicate check_id entries in changes.")
    if len(parsed_unresolved) != len(unresolved_set):
        semantic_errors.append("Duplicate check IDs in unresolved_check_ids.")

    overlap = sorted(change_id_set & unresolved_set)
    if overlap:
        semantic_errors.append(
            f"Check IDs cannot appear in both changes and unresolved_check_ids: {overlap}."
        )

    leftover_placeholders = set(extract_placeholders(updated_markdown))
    resolved_leftovers = sorted(leftover_placeholders - unresolved_set)
    if resolved_leftovers:
        semantic_errors.append(
            f"updated_markdown still contains resolved placeholders: {resolved_leftovers}."
        )

    if any(c.outcome == "premise_invalidated" for c in parsed_changes) and status not in {
        "rewritten_premise_changed",
        "partially_resolved",
    }:
        semantic_errors.append(
            f"status must be 'rewritten_premise_changed' (or 'partially_resolved') when a premise is invalidated, got {status!r}."
        )

    if unresolved_set and status != "partially_resolved":
        semantic_errors.append(
            f"status must be 'partially_resolved' when unresolved_check_ids is non-empty, got {status!r}."
        )
    if not unresolved_set and status == "partially_resolved":
        semantic_errors.append(
            "status 'partially_resolved' requires at least one entry in unresolved_check_ids."
        )

    if expected_check_ids is not None:
        covered = change_id_set | unresolved_set
        missing_expected = sorted(expected_check_ids - covered)
        if missing_expected:
            semantic_errors.append(
                f"Expected check IDs were neither changed nor marked unresolved: {missing_expected}."
            )

    semantic_valid = schema_valid and len(semantic_errors) == 0
    parsed_obj = (
        ReconciliationResult(
            schema_version=SCHEMA_VERSION,
            status=status,
            updated_markdown=updated_markdown,
            changes=tuple(parsed_changes),
            unresolved_check_ids=tuple(parsed_unresolved),
        )
        if schema_valid
        else None
    )

    return ValidationResult(
        schema_valid=schema_valid,
        semantic_valid=semantic_valid,
        used_markdown_fence=used_fence,
        stripped_thinking_wrapper=stripped_think,
        schema_errors=tuple(schema_errors),
        semantic_errors=tuple(semantic_errors),
        parsed=parsed_obj,
    )


def _normalize_schema_for_grammar(node: Any) -> Any:
    """Strip metadata keys and convert `const` to single-value `enum` for GBNF/OpenAI compatibility."""
    if isinstance(node, list):
        return [_normalize_schema_for_grammar(item) for item in node]
    if not isinstance(node, dict):
        return node
    out: dict[str, Any] = {}
    for key, value in node.items():
        if key in {"$schema", "$id", "title", "description", "format"}:
            continue
        if key == "const":
            out["enum"] = [value]
        else:
            out[key] = _normalize_schema_for_grammar(value)
    return out


_FALLBACK_DRAFT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": [
        "schema_version",
        "answer_grounding",
        "offline_uncertainty",
        "pending_checks",
        "draft_markdown",
    ],
    "properties": {
        "schema_version": {"type": "string", "enum": [SCHEMA_VERSION]},
        "answer_grounding": {"type": "string", "enum": sorted(ANSWER_GROUNDINGS)},
        "offline_uncertainty": {"type": "number", "minimum": 0.0, "maximum": 1.0},
        "pending_checks": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": [
                    "id",
                    "query",
                    "check_type",
                    "invalidation_scope",
                    "model_uncertainty",
                ],
                "properties": {
                    "id": {"type": "string", "pattern": "^c[0-9]+$"},
                    "query": {"type": "string", "minLength": 3, "maxLength": 240},
                    "check_type": {"type": "string", "enum": sorted(CHECK_TYPES)},
                    "invalidation_scope": {"type": "string", "enum": sorted(INVALIDATION_SCOPES)},
                    "model_uncertainty": {"type": "number", "minimum": 0.0, "maximum": 1.0},
                },
            },
        },
        "draft_markdown": {"type": "string", "minLength": 1},
    },
}

_FALLBACK_RECONCILE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": [
        "schema_version",
        "status",
        "updated_markdown",
        "changes",
        "unresolved_check_ids",
    ],
    "properties": {
        "schema_version": {"type": "string", "enum": [SCHEMA_VERSION]},
        "status": {"type": "string", "enum": sorted(RECONCILIATION_STATUSES)},
        "updated_markdown": {"type": "string", "minLength": 1},
        "changes": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["check_id", "outcome", "summary"],
                "properties": {
                    "check_id": {"type": "string", "pattern": "^c[0-9]+$"},
                    "outcome": {"type": "string", "enum": sorted(RECONCILIATION_OUTCOMES)},
                    "summary": {"type": "string", "minLength": 1, "maxLength": 300},
                    "source_urls": {"type": "array", "items": {"type": "string"}},
                },
            },
        },
        "unresolved_check_ids": {
            "type": "array",
            "items": {"type": "string", "pattern": "^c[0-9]+$"},
        },
    },
}


_FALLBACK_ONLINE_SYNTHESIS_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["answer_markdown"],
    "properties": {
        "answer_markdown": {"type": "string", "minLength": 1},
    },
}


def validate_online_synthesis(raw_or_dict: str | dict[str, Any]) -> ValidationResult:
    """Validate a 1-field {"answer_markdown": "..."} online_direct synthesis payload."""
    used_fence = False
    stripped_think = False
    if isinstance(raw_or_dict, str):
        payload, used_fence, stripped_think, parse_err = extract_json_object(raw_or_dict)
        if parse_err is not None or payload is None:
            return ValidationResult(
                schema_valid=False,
                semantic_valid=False,
                used_markdown_fence=used_fence,
                stripped_thinking_wrapper=stripped_think,
                schema_errors=(parse_err or "Failed to parse JSON.",),
            )
    elif isinstance(raw_or_dict, dict):
        payload = raw_or_dict
    else:
        return ValidationResult(
            schema_valid=False,
            semantic_valid=False,
            schema_errors=(f"Expected str or dict, got {type(raw_or_dict).__name__}.",),
        )

    schema_errors: list[str] = []
    semantic_errors: list[str] = []
    expected_keys = {"answer_markdown"}
    extra_keys = sorted(set(payload.keys()) - expected_keys)
    missing_keys = sorted(expected_keys - set(payload.keys()))
    if extra_keys:
        schema_errors.append(f"Unexpected top-level keys: {extra_keys}.")
    if missing_keys:
        schema_errors.append(f"Missing required top-level keys: {missing_keys}.")

    answer_md = payload.get("answer_markdown")
    if not isinstance(answer_md, str) or not answer_md.strip():
        schema_errors.append("answer_markdown must be a non-empty string.")
        answer_md = ""
    else:
        trimmed = answer_md.strip()
        if trimmed.startswith("{") and trimmed.endswith("}"):
            try:
                inner = json.loads(trimmed)
                if isinstance(inner, dict):
                    semantic_errors.append(
                        "answer_markdown must contain natural prose, not a nested raw JSON object."
                    )
            except json.JSONDecodeError:
                pass
        if extract_placeholders(trimmed):
            semantic_errors.append(
                "answer_markdown in online_direct synthesis must not contain raw {{check:}} tokens."
            )

    schema_valid = len(schema_errors) == 0
    semantic_valid = schema_valid and len(semantic_errors) == 0
    return ValidationResult(
        schema_valid=schema_valid,
        semantic_valid=semantic_valid,
        used_markdown_fence=used_fence,
        stripped_thinking_wrapper=stripped_think,
        schema_errors=tuple(schema_errors),
        semantic_errors=tuple(semantic_errors),
        parsed=OnlineSynthesisResult(answer_markdown=answer_md.strip()) if semantic_valid else None,
    )


def get_contract_json_schema(mode: str) -> dict[str, Any]:
    """Return a GBNF/OpenAI-compatible JSON Schema for 'draft', 'reconcile', or 'online_direct' mode."""
    from pathlib import Path

    if mode == "online_direct":
        return json.loads(json.dumps(_FALLBACK_ONLINE_SYNTHESIS_SCHEMA))
    if mode not in {"draft", "reconcile"}:
        raise ValueError(f"Unsupported contract mode: {mode!r}")
    schema_filename = (
        "offline_draft_v1.schema.json" if mode == "draft" else "reconciliation_v1.schema.json"
    )
    repo_schema_path = Path(__file__).resolve().parents[2] / "schemas" / schema_filename
    if repo_schema_path.exists():
        raw = json.loads(repo_schema_path.read_text(encoding="utf-8"))
        return _normalize_schema_for_grammar(raw)
    return json.loads(
        json.dumps(_FALLBACK_DRAFT_SCHEMA if mode == "draft" else _FALLBACK_RECONCILE_SCHEMA)
    )


def build_response_format_json_schema(mode: str) -> dict[str, Any]:
    """Build an OpenAI/llama-server response_format payload enforcing strict JSON Schema decoding."""
    name = (
        "offline_draft_v1"
        if mode == "draft"
        else ("online_synthesis_v1" if mode == "online_direct" else "reconciliation_v1")
    )
    return {
        "type": "json_schema",
        "json_schema": {
            "name": name,
            "strict": True,
            "schema": get_contract_json_schema(mode),
        },
    }
