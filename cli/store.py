"""SQLite-backed local queue for offline drafts, privacy-gated checks, and reconciliations."""

from __future__ import annotations

import json
import sqlite3
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from offline_first_llm.contracts import OfflineDraftResponse, PendingCheck, ReconciliationResult
from offline_first_llm.privacy import PrivacyGateOutcome


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


@dataclass(frozen=True)
class StoredCheck:
    draft_id: str
    check_id: str
    query: str
    check_type: str
    invalidation_scope: str
    model_uncertainty: float
    privacy_status: str
    privacy_reason: str
    sync_status: str
    retrieved_fact: str | None
    source_urls: tuple[str, ...]
    synced_at: str | None


@dataclass(frozen=True)
class StoredDraft:
    id: str
    created_at: str
    updated_at: str
    user_prompt: str
    draft_json: dict[str, Any]
    raw_uncertainty: float
    calibrated_uncertainty: float | None
    calibration_action: str | None
    status: str
    reconciliation_json: dict[str, Any] | None
    checks: tuple[StoredCheck, ...] = ()


class OfflineQueueStore:
    """Durable local SQLite store for offline drafts and deferred internet checks."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS drafts (
                    id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    user_prompt TEXT NOT NULL,
                    draft_json TEXT NOT NULL,
                    raw_uncertainty REAL NOT NULL,
                    calibrated_uncertainty REAL,
                    calibration_action TEXT,
                    status TEXT NOT NULL,
                    reconciliation_json TEXT
                );

                CREATE TABLE IF NOT EXISTS pending_checks (
                    draft_id TEXT NOT NULL,
                    check_id TEXT NOT NULL,
                    query TEXT NOT NULL,
                    check_type TEXT NOT NULL,
                    invalidation_scope TEXT NOT NULL,
                    model_uncertainty REAL NOT NULL,
                    privacy_status TEXT NOT NULL,
                    privacy_reason TEXT NOT NULL DEFAULT '',
                    sync_status TEXT NOT NULL,
                    retrieved_fact TEXT,
                    source_urls_json TEXT NOT NULL DEFAULT '[]',
                    synced_at TEXT,
                    PRIMARY KEY (draft_id, check_id),
                    FOREIGN KEY (draft_id) REFERENCES drafts(id) ON DELETE CASCADE
                );
                """
            )

    @staticmethod
    def _draft_to_dict(draft: OfflineDraftResponse) -> dict[str, Any]:
        return {
            "schema_version": draft.schema_version,
            "draft_markdown": draft.draft_markdown,
            "answer_grounding": draft.answer_grounding,
            "offline_uncertainty": draft.offline_uncertainty,
            "pending_checks": [
                {
                    "id": c.id,
                    "query": c.query,
                    "check_type": c.check_type,
                    "invalidation_scope": c.invalidation_scope,
                    "model_uncertainty": c.model_uncertainty,
                }
                for c in draft.pending_checks
            ],
        }

    @staticmethod
    def _reconciliation_to_dict(rec: ReconciliationResult) -> dict[str, Any]:
        return {
            "schema_version": rec.schema_version,
            "status": rec.status,
            "updated_markdown": rec.updated_markdown,
            "changes": [
                {
                    "check_id": ch.check_id,
                    "outcome": ch.outcome,
                    "summary": ch.summary,
                    "source_urls": list(ch.source_urls),
                }
                for ch in rec.changes
            ],
            "unresolved_check_ids": list(rec.unresolved_check_ids),
        }

    def create_draft(
        self,
        user_prompt: str,
        draft: OfflineDraftResponse,
        privacy_outcome: PrivacyGateOutcome,
        calibrated_uncertainty: float | None = None,
        calibration_action: str | None = None,
        draft_id: str | None = None,
    ) -> StoredDraft:
        """Persist an offline draft and its privacy-screened pending checks."""
        did = draft_id or f"draft_{uuid.uuid4().hex[:10]}"
        now = _utc_now()
        blocked_ids = set(privacy_outcome.report.blocked_check_ids)
        violation_by_id: dict[str, list[str]] = {}
        for v in privacy_outcome.report.violations:
            violation_by_id.setdefault(v.check_id, []).append(f"{v.rule}: {v.detail}")

        if not draft.pending_checks:
            status = "final_offline"
        elif any(c.id not in blocked_ids for c in draft.pending_checks):
            status = "pending_sync"
        else:
            status = "blocked_privacy"

        draft_dict = self._draft_to_dict(draft)
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO drafts (
                    id, created_at, updated_at, user_prompt, draft_json,
                    raw_uncertainty, calibrated_uncertainty, calibration_action,
                    status, reconciliation_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, NULL)
                """,
                (
                    did,
                    now,
                    now,
                    user_prompt,
                    json.dumps(draft_dict, ensure_ascii=False),
                    float(draft.offline_uncertainty),
                    float(calibrated_uncertainty) if calibrated_uncertainty is not None else None,
                    calibration_action,
                    status,
                ),
            )
            for check in draft.pending_checks:
                is_blocked = check.id in blocked_ids
                priv_status = "blocked_pii" if is_blocked else "allowed"
                priv_reason = "; ".join(violation_by_id.get(check.id, ()))
                sync_status = "blocked" if is_blocked else "queued"
                conn.execute(
                    """
                    INSERT INTO pending_checks (
                        draft_id, check_id, query, check_type, invalidation_scope,
                        model_uncertainty, privacy_status, privacy_reason,
                        sync_status, retrieved_fact, source_urls_json, synced_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, '[]', NULL)
                    """,
                    (
                        did,
                        check.id,
                        check.query,
                        check.check_type,
                        check.invalidation_scope,
                        float(check.model_uncertainty),
                        priv_status,
                        priv_reason,
                        sync_status,
                    ),
                )
        stored = self.get_draft(did)
        assert stored is not None
        return stored

    @staticmethod
    def _row_to_check(row: sqlite3.Row) -> StoredCheck:
        return StoredCheck(
            draft_id=str(row["draft_id"]),
            check_id=str(row["check_id"]),
            query=str(row["query"]),
            check_type=str(row["check_type"]),
            invalidation_scope=str(row["invalidation_scope"]),
            model_uncertainty=float(row["model_uncertainty"]),
            privacy_status=str(row["privacy_status"]),
            privacy_reason=str(row["privacy_reason"]),
            sync_status=str(row["sync_status"]),
            retrieved_fact=row["retrieved_fact"],
            source_urls=tuple(json.loads(row["source_urls_json"] or "[]")),
            synced_at=row["synced_at"],
        )

    def _hydrate_draft(self, conn: sqlite3.Connection, row: sqlite3.Row) -> StoredDraft:
        check_rows = conn.execute(
            "SELECT * FROM pending_checks WHERE draft_id = ? ORDER BY check_id ASC",
            (row["id"],),
        ).fetchall()
        rec_raw = row["reconciliation_json"]
        return StoredDraft(
            id=str(row["id"]),
            created_at=str(row["created_at"]),
            updated_at=str(row["updated_at"]),
            user_prompt=str(row["user_prompt"]),
            draft_json=json.loads(row["draft_json"]),
            raw_uncertainty=float(row["raw_uncertainty"]),
            calibrated_uncertainty=(
                float(row["calibrated_uncertainty"])
                if row["calibrated_uncertainty"] is not None
                else None
            ),
            calibration_action=row["calibration_action"],
            status=str(row["status"]),
            reconciliation_json=json.loads(rec_raw) if rec_raw else None,
            checks=tuple(self._row_to_check(r) for r in check_rows),
        )

    def get_draft(self, draft_id: str) -> StoredDraft | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM drafts WHERE id = ?", (draft_id,)).fetchone()
            if row is None:
                return None
            return self._hydrate_draft(conn, row)

    def list_drafts(self, status: str | None = None, limit: int = 50) -> list[StoredDraft]:
        with self._connect() as conn:
            if status:
                rows = conn.execute(
                    "SELECT * FROM drafts WHERE status = ? ORDER BY created_at DESC LIMIT ?",
                    (status, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM drafts ORDER BY created_at DESC LIMIT ?",
                    (limit,),
                ).fetchall()
            return [self._hydrate_draft(conn, r) for r in rows]

    def record_check_result(
        self,
        draft_id: str,
        check_id: str,
        sync_status: str,
        retrieved_fact: str | None = None,
        source_urls: Sequence[str] = (),
        privacy_status: str | None = None,
        privacy_reason: str | None = None,
    ) -> None:
        """Store retrieved public fact (or blocked/failed status) for one pending check."""
        now = _utc_now()
        with self._connect() as conn:
            if privacy_status is not None:
                conn.execute(
                    """
                    UPDATE pending_checks
                    SET sync_status = ?, retrieved_fact = ?, source_urls_json = ?,
                        synced_at = ?, privacy_status = ?, privacy_reason = ?
                    WHERE draft_id = ? AND check_id = ?
                    """,
                    (
                        sync_status,
                        retrieved_fact,
                        json.dumps(list(source_urls), ensure_ascii=False),
                        now,
                        privacy_status,
                        privacy_reason or "",
                        draft_id,
                        check_id,
                    ),
                )
            else:
                conn.execute(
                    """
                    UPDATE pending_checks
                    SET sync_status = ?, retrieved_fact = ?, source_urls_json = ?, synced_at = ?
                    WHERE draft_id = ? AND check_id = ?
                    """,
                    (
                        sync_status,
                        retrieved_fact,
                        json.dumps(list(source_urls), ensure_ascii=False),
                        now,
                        draft_id,
                        check_id,
                    ),
                )
            # Recompute draft status based on remaining queued checks
            remaining = conn.execute(
                "SELECT COUNT(*) AS n FROM pending_checks WHERE draft_id = ? AND sync_status = 'queued'",
                (draft_id,),
            ).fetchone()["n"]
            if remaining == 0:
                conn.execute(
                    "UPDATE drafts SET status = 'synced', updated_at = ? WHERE id = ? AND status != 'reconciled'",
                    (now, draft_id),
                )

    def save_reconciliation(self, draft_id: str, result: ReconciliationResult) -> StoredDraft:
        """Persist validated ReconciliationResultV1 and mark the draft reconciled."""
        now = _utc_now()
        rec_dict = self._reconciliation_to_dict(result)
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE drafts
                SET reconciliation_json = ?, status = 'reconciled', updated_at = ?
                WHERE id = ?
                """,
                (json.dumps(rec_dict, ensure_ascii=False), now, draft_id),
            )
        stored = self.get_draft(draft_id)
        assert stored is not None
        return stored

    @staticmethod
    def to_pending_checks(checks: Sequence[StoredCheck]) -> list[PendingCheck]:
        return [
            PendingCheck(
                id=c.check_id,
                query=c.query,
                check_type=c.check_type,
                invalidation_scope=c.invalidation_scope,
                model_uncertainty=c.model_uncertainty,
            )
            for c in checks
        ]
