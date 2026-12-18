"""Terminal rendering and colorized unified diffs for offline drafts and reconciliations."""

from __future__ import annotations

import difflib
from typing import Sequence

from cli.store import StoredDraft

_RESET = "\033[0m"
_BOLD = "\033[1m"
_DIM = "\033[2m"
_RED = "\033[31m"
_GREEN = "\033[32m"
_YELLOW = "\033[33m"
_CYAN = "\033[36m"


def _paint(text: str, code: str, use_color: bool) -> str:
    return f"{code}{text}{_RESET}" if use_color else text


def render_draft_view(stored: StoredDraft, use_color: bool = False) -> str:
    """Render an offline draft, its calibrated uncertainty badge, and queued/blocked checks."""
    draft = stored.draft_json
    lines: list[str] = []
    header = f"Draft {stored.id} [{stored.status}]"
    lines.append(_paint(header, _BOLD + _CYAN, use_color))

    unc_str = f"raw={stored.raw_uncertainty:.2f}"
    if stored.calibrated_uncertainty is not None:
        unc_str += f", calibrated={stored.calibrated_uncertainty:.2f}"
    if stored.calibration_action:
        unc_str += f" ({stored.calibration_action})"
    lines.append(f"Grounding: {draft.get('answer_grounding')} | p_needs_check: {unc_str}")
    lines.append("")
    lines.append(str(draft.get("draft_markdown", "")))

    if stored.checks:
        lines.append("")
        lines.append(_paint("Pending Checks:", _BOLD, use_color))
        for ch in stored.checks:
            if ch.privacy_status == "blocked_pii":
                badge = _paint("BLOCKED (PII)", _RED + _BOLD, use_color)
                extra = f" – {ch.privacy_reason}" if ch.privacy_reason else ""
            elif ch.sync_status == "ok":
                badge = _paint("SYNCED", _GREEN, use_color)
                extra = f" -> {(ch.retrieved_fact or '')[:120]}"
            elif ch.sync_status == "failed":
                badge = _paint("FAILED", _YELLOW, use_color)
                extra = ""
            else:
                badge = _paint("QUEUED", _YELLOW, use_color)
                extra = ""
            lines.append(
                f"  - [{ch.check_id}] ({ch.check_type}, {ch.invalidation_scope}) "
                f"{badge}: {ch.query!r}{extra}"
            )
    else:
        lines.append("")
        lines.append(_paint("No internet checks required (complete offline).", _GREEN, use_color))

    return "\n".join(lines)


def render_reconciliation_diff(stored: StoredDraft, use_color: bool = False) -> str:
    """Render reconciled markdown, unified diff against the offline draft, and structured change log."""
    rec = stored.reconciliation_json
    if not rec:
        return f"Draft {stored.id} has not been reconciled yet (status={stored.status})."

    old_md = str(stored.draft_json.get("draft_markdown", ""))
    new_md = str(rec.get("updated_markdown", ""))
    status = str(rec.get("status", ""))

    lines: list[str] = []
    status_color = _YELLOW + _BOLD if status == "rewritten_premise_changed" else _GREEN + _BOLD
    lines.append(
        f"{_paint(f'Reconciled {stored.id}', _BOLD + _CYAN, use_color)} "
        f"[{_paint(status, status_color, use_color)}]"
    )
    lines.append("")
    lines.append(_paint("Updated Answer:", _BOLD, use_color))
    lines.append(new_md)

    diff_lines = list(
        difflib.unified_diff(
            old_md.splitlines(),
            new_md.splitlines(),
            fromfile="offline_draft.md",
            tofile="reconciled.md",
            lineterm="",
        )
    )
    if diff_lines:
        lines.append("")
        lines.append(_paint("Diff (offline -> reconciled):", _BOLD, use_color))
        for dl in diff_lines:
            if dl.startswith(("+++", "---", "@@")):
                lines.append(_paint(dl, _CYAN, use_color))
            elif dl.startswith("+"):
                lines.append(_paint(dl, _GREEN, use_color))
            elif dl.startswith("-"):
                lines.append(_paint(dl, _RED, use_color))
            else:
                lines.append(_paint(dl, _DIM, use_color))

    changes = rec.get("changes") or []
    if changes:
        lines.append("")
        lines.append(_paint("Applied Changes:", _BOLD, use_color))
        for ch in changes:
            urls = ", ".join(ch.get("source_urls") or ())
            url_part = f" ({urls})" if urls else ""
            lines.append(
                f"  - [{ch.get('check_id')}] {ch.get('outcome')}: {ch.get('summary')}{url_part}"
            )

    unresolved = rec.get("unresolved_check_ids") or []
    if unresolved:
        lines.append("")
        lines.append(
            _paint(
                f"Unresolved checks remaining: {', '.join(unresolved)}",
                _YELLOW + _BOLD,
                use_color,
            )
        )

    return "\n".join(lines)


def render_status_table(drafts: Sequence[StoredDraft]) -> str:
    """Render a compact Markdown-like table of queued and reconciled drafts."""
    if not drafts:
        return "No drafts stored in the local queue."
    lines = [
        "| Draft ID | Status | Checks | p_needs_check | Prompt |",
        "|---|---|---:|---:|---|",
    ]
    for d in drafts:
        p_val = d.calibrated_uncertainty if d.calibrated_uncertainty is not None else d.raw_uncertainty
        prompt_preview = d.user_prompt.replace("\n", " ")[:60]
        if len(d.user_prompt) > 60:
            prompt_preview += "..."
        lines.append(
            f"| {d.id} | {d.status} | {len(d.checks)} | {p_val:.2f} | {prompt_preview} |"
        )
    return "\n".join(lines)
