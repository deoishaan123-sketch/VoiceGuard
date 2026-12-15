"""SQLite-backed verification persistence for restart-safe local deployments."""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from threading import Lock

from app.schemas.analysis import AnalysisStatus, PreventionDecision
from app.schemas.verification import (
    AnalysisVerificationContext,
    DemoVerificationOutcome,
    VerificationRecord,
    VerificationStatus,
)
from app.services.verification import (
    InvalidVerificationTransitionError,
    VerificationNotFoundError,
)


class SqliteVerificationProvider:
    """Persist non-sensitive verification metadata and analysis context locally."""

    provider_name = "local-demo-v1"

    def __init__(
        self,
        database_path: Path,
        ttl_seconds: int,
        clock=None,
    ) -> None:
        self._path = Path(database_path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._ttl = timedelta(seconds=ttl_seconds)
        self._clock = clock or (lambda: datetime.now(UTC))
        self._init_lock = Lock()
        self._initialize()

    @contextmanager
    def _connect(self):
        connection = sqlite3.connect(str(self._path), timeout=5)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        try:
            yield connection
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    def _initialize(self) -> None:
        with self._init_lock, self._connect() as connection:
            connection.executescript(
                """
                    CREATE TABLE IF NOT EXISTS verification_records (
                        verification_id TEXT PRIMARY KEY,
                        analysis_id TEXT NOT NULL,
                        session_id TEXT NOT NULL,
                        requested_for_decision TEXT NOT NULL,
                        status TEXT NOT NULL,
                        created_at TEXT NOT NULL,
                        expires_at TEXT NOT NULL,
                        provider TEXT NOT NULL,
                        result_reason TEXT,
                        sensitive_action_allowed INTEGER NOT NULL
                    );

                    CREATE INDEX IF NOT EXISTS idx_verification_status_expires
                    ON verification_records(status, expires_at);

                    CREATE TABLE IF NOT EXISTS analysis_contexts (
                        analysis_id TEXT PRIMARY KEY,
                        session_id TEXT NOT NULL,
                        prevention_decision TEXT NOT NULL,
                        policy_version TEXT NOT NULL,
                        model_sha256 TEXT,
                        result_status TEXT NOT NULL
                    );
                    """
            )

    def _now(self) -> datetime:
        now = self._clock()
        return now if now.tzinfo else now.replace(tzinfo=UTC)

    @staticmethod
    def _record(row: sqlite3.Row) -> VerificationRecord:
        return VerificationRecord(
            verification_id=row["verification_id"],
            analysis_id=row["analysis_id"],
            session_id=row["session_id"],
            requested_for_decision=PreventionDecision(row["requested_for_decision"]),
            status=VerificationStatus(row["status"]),
            created_at=datetime.fromisoformat(row["created_at"]),
            expires_at=datetime.fromisoformat(row["expires_at"]),
            provider=row["provider"],
            result_reason=row["result_reason"],
            sensitive_action_allowed=bool(row["sensitive_action_allowed"]),
        )

    @staticmethod
    def _context(row: sqlite3.Row) -> AnalysisVerificationContext:
        return AnalysisVerificationContext(
            analysis_id=row["analysis_id"],
            session_id=row["session_id"],
            prevention_decision=PreventionDecision(row["prevention_decision"]),
            policy_version=row["policy_version"],
            model_sha256=row["model_sha256"],
            result_status=AnalysisStatus(row["result_status"]),
        )

    def record_analysis(self, context: AnalysisVerificationContext) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO analysis_contexts (
                    analysis_id,
                    session_id,
                    prevention_decision,
                    policy_version,
                    model_sha256,
                    result_status
                )
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(analysis_id) DO UPDATE SET
                    session_id = excluded.session_id,
                    prevention_decision = excluded.prevention_decision,
                    policy_version = excluded.policy_version,
                    model_sha256 = excluded.model_sha256,
                    result_status = excluded.result_status
                """,
                (
                    context.analysis_id,
                    context.session_id,
                    context.prevention_decision.value,
                    context.policy_version,
                    context.model_sha256,
                    context.result_status.value,
                ),
            )

    def get_analysis_context(self, analysis_id: str) -> AnalysisVerificationContext:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM analysis_contexts WHERE analysis_id = ?",
                (analysis_id,),
            ).fetchone()

        if row is None:
            raise VerificationNotFoundError(
                "The analysis context was not found for verification."
            )

        return self._context(row)

    def create_verification(
        self, context: AnalysisVerificationContext
    ) -> VerificationRecord:
        now = self._now()
        record = VerificationRecord(
            verification_id=__import__("uuid").uuid4().hex,
            analysis_id=context.analysis_id,
            session_id=context.session_id,
            requested_for_decision=context.prevention_decision,
            status=VerificationStatus.PENDING,
            created_at=now,
            expires_at=now + self._ttl,
            provider=self.provider_name,
            sensitive_action_allowed=False,
        )

        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO verification_records (
                    verification_id,
                    analysis_id,
                    session_id,
                    requested_for_decision,
                    status,
                    created_at,
                    expires_at,
                    provider,
                    result_reason,
                    sensitive_action_allowed
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.verification_id,
                    record.analysis_id,
                    record.session_id,
                    record.requested_for_decision.value,
                    record.status.value,
                    record.created_at.isoformat(),
                    record.expires_at.isoformat(),
                    record.provider,
                    record.result_reason,
                    int(record.sensitive_action_allowed),
                ),
            )

        return record

    def get_verification(self, verification_id: str) -> VerificationRecord:
        now = self._now()

        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM verification_records WHERE verification_id = ?",
                (verification_id,),
            ).fetchone()

            if row is None:
                raise VerificationNotFoundError(
                    "The verification request was not found."
                )

            record = self._record(row)

            if record.status is VerificationStatus.PENDING and now >= record.expires_at:
                connection.execute(
                    """
                    UPDATE verification_records
                    SET status = ?, result_reason = ?, sensitive_action_allowed = 0
                    WHERE verification_id = ? AND status = ?
                    """,
                    (
                        VerificationStatus.EXPIRED.value,
                        "TTL_EXPIRED",
                        verification_id,
                        VerificationStatus.PENDING.value,
                    ),
                )
                record = record.model_copy(
                    update={
                        "status": VerificationStatus.EXPIRED,
                        "result_reason": "TTL_EXPIRED",
                        "sensitive_action_allowed": False,
                    }
                )

        return record

    def complete_verification(
        self,
        verification_id: str,
        outcome: DemoVerificationOutcome,
        *,
        result_reason: str,
    ) -> VerificationRecord:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM verification_records WHERE verification_id = ?",
                (verification_id,),
            ).fetchone()

            if row is None:
                raise VerificationNotFoundError(
                    "The verification request was not found."
                )

            record = self._record(row)
            now = self._now()

            if record.status is VerificationStatus.PENDING and now >= record.expires_at:
                connection.execute(
                    """
                    UPDATE verification_records
                    SET status = ?, result_reason = ?, sensitive_action_allowed = 0
                    WHERE verification_id = ? AND status = ?
                    """,
                    (
                        VerificationStatus.EXPIRED.value,
                        "TTL_EXPIRED",
                        verification_id,
                        VerificationStatus.PENDING.value,
                    ),
                )
                record = record.model_copy(
                    update={
                        "status": VerificationStatus.EXPIRED,
                        "result_reason": "TTL_EXPIRED",
                        "sensitive_action_allowed": False,
                    }
                )

            if record.status is not VerificationStatus.PENDING:
                raise InvalidVerificationTransitionError(
                    f"A verification in {record.status.value} state cannot be completed."
                )

            new_status = (
                VerificationStatus.PASSED
                if outcome is DemoVerificationOutcome.PASSED
                else VerificationStatus.FAILED
            )
            allowed = new_status is VerificationStatus.PASSED

            cursor = connection.execute(
                """
                UPDATE verification_records
                SET status = ?, result_reason = ?, sensitive_action_allowed = ?
                WHERE verification_id = ? AND status = ?
                """,
                (
                    new_status.value,
                    result_reason,
                    int(allowed),
                    verification_id,
                    VerificationStatus.PENDING.value,
                ),
            )

            if cursor.rowcount != 1:
                raise InvalidVerificationTransitionError(
                    "The verification state changed before completion."
                )

        return record.model_copy(
            update={
                "status": new_status,
                "result_reason": result_reason,
                "sensitive_action_allowed": allowed,
            }
        )
