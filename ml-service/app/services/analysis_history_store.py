"""SQLite-backed, account-scoped snapshots of completed analyses."""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from app.schemas.analysis import AnalysisResponse, AnalysisStatus, RiskLevel


@dataclass(frozen=True)
class AnalysisHistoryRecord:
    analysis_id: str
    account_id: str
    created_at: datetime
    status: AnalysisStatus
    risk_level: RiskLevel
    raw_spoof_score: float | None
    response: AnalysisResponse


@dataclass(frozen=True)
class AnalysisHistoryPage:
    records: list[AnalysisHistoryRecord]
    total: int


class AnalysisHistoryStore:
    """Stores response snapshots only; callers must never pass upload content here."""

    def __init__(self, database_path: Path, clock=None) -> None:
        self._path = Path(database_path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._clock = clock or (lambda: datetime.now(UTC))
        self._initialize()

    @contextmanager
    def _connect(self):
        connection = sqlite3.connect(str(self._path), timeout=5)
        connection.row_factory = sqlite3.Row
        try:
            yield connection
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    def _initialize(self) -> None:
        with self._connect() as connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS analysis_history (
                    analysis_id TEXT PRIMARY KEY,
                    account_id TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    status TEXT NOT NULL,
                    risk_level TEXT NOT NULL,
                    raw_spoof_score REAL,
                    response_json TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_analysis_history_account_created
                ON analysis_history(account_id, created_at DESC, analysis_id DESC);
                """
            )

    def _now(self) -> datetime:
        now = self._clock()
        if now.tzinfo is None:
            return now.replace(tzinfo=UTC)
        return now.astimezone(UTC)

    def save(self, account_id: str, response: AnalysisResponse) -> AnalysisHistoryRecord:
        """Persist a completed API response without retaining any uploaded audio."""

        created_at = self._now()
        snapshot = json.dumps(response.model_dump(mode="json"), separators=(",", ":"), sort_keys=True)
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO analysis_history (
                    analysis_id, account_id, created_at, status, risk_level,
                    raw_spoof_score, response_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    response.analysis_id,
                    account_id,
                    created_at.isoformat(),
                    response.status.value,
                    response.risk_level.value,
                    response.antispoof_score,
                    snapshot,
                ),
            )
        return AnalysisHistoryRecord(
            analysis_id=response.analysis_id,
            account_id=account_id,
            created_at=created_at,
            status=response.status,
            risk_level=response.risk_level,
            raw_spoof_score=response.antispoof_score,
            response=response,
        )

    def list_for_account(self, account_id: str, *, limit: int, offset: int) -> AnalysisHistoryPage:
        with self._connect() as connection:
            total = connection.execute(
                "SELECT COUNT(*) FROM analysis_history WHERE account_id = ?", (account_id,)
            ).fetchone()[0]
            rows = connection.execute(
                """
                SELECT analysis_id, account_id, created_at, status, risk_level, raw_spoof_score,
                       response_json
                FROM analysis_history
                WHERE account_id = ?
                ORDER BY created_at DESC, analysis_id DESC
                LIMIT ? OFFSET ?
                """,
                (account_id, limit, offset),
            ).fetchall()
        return AnalysisHistoryPage(records=[self._record(row) for row in rows], total=total)

    def get_for_account(self, account_id: str, analysis_id: str) -> AnalysisHistoryRecord | None:
        with self._connect() as connection:
            row = connection.execute(
                """
                SELECT analysis_id, account_id, created_at, status, risk_level, raw_spoof_score,
                       response_json
                FROM analysis_history
                WHERE account_id = ? AND analysis_id = ?
                """,
                (account_id, analysis_id),
            ).fetchone()
        return self._record(row) if row is not None else None

    @staticmethod
    def _record(row: sqlite3.Row) -> AnalysisHistoryRecord:
        return AnalysisHistoryRecord(
            analysis_id=row["analysis_id"],
            account_id=row["account_id"],
            created_at=datetime.fromisoformat(row["created_at"]),
            status=AnalysisStatus(row["status"]),
            risk_level=RiskLevel(row["risk_level"]),
            raw_spoof_score=row["raw_spoof_score"],
            response=AnalysisResponse.model_validate_json(row["response_json"]),
        )
