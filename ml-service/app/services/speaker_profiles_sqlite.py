from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from app.services.speaker_verification import SpeakerProfile, SpeakerVerificationError

_SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")


@dataclass(frozen=True)
class StoredSpeakerProfile:
    account_id: str | None
    speaker_id: str
    embedding: np.ndarray
    enrollment_utterances: int
    model_sha256: str
    created_at: str
    updated_at: str


class SpeakerProfileStore:
    def __init__(self, database_path: Path) -> None:
        self.database_path = Path(database_path)
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.database_path, timeout=10.0)
        connection.execute("PRAGMA foreign_keys=ON")
        connection.execute("PRAGMA busy_timeout=10000")
        return connection

    def _initialize(self) -> None:
        with self._connect() as connection:
            table_exists = connection.execute(
                "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'speaker_profiles'"
            ).fetchone()
            if table_exists is None:
                self._create_account_scoped_table(connection)
            elif not self._is_account_scoped_schema(connection):
                self._migrate_legacy_schema(connection)
            self._create_indexes(connection)

    @staticmethod
    def _create_account_scoped_table(
        connection: sqlite3.Connection,
        *,
        table_name: str = "speaker_profiles",
    ) -> None:
        connection.execute(
            f"""
            CREATE TABLE {table_name} (
                account_id TEXT,
                speaker_id TEXT NOT NULL,
                embedding BLOB NOT NULL,
                embedding_dim INTEGER NOT NULL,
                enrollment_utterances INTEGER NOT NULL,
                model_sha256 TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                PRIMARY KEY (account_id, speaker_id)
            )
            """
        )

    @staticmethod
    def _is_account_scoped_schema(connection: sqlite3.Connection) -> bool:
        columns = connection.execute("PRAGMA table_info(speaker_profiles)").fetchall()
        by_name = {column[1]: column for column in columns}
        return (
            "account_id" in by_name
            and by_name.get("account_id")[5] == 1
            and by_name.get("speaker_id")[5] == 2
        )

    def _migrate_legacy_schema(self, connection: sqlite3.Connection) -> None:
        """Rebuild the legacy global-key table without assigning profile ownership.

        The profile database intentionally remains independent from the account
        database, so no foreign key is used here.  Existing rows receive a NULL
        ``account_id`` and can only be accessed through explicit legacy store
        calls; account-scoped API routes never fall back to them.
        """
        required_columns = {
            "speaker_id",
            "embedding",
            "embedding_dim",
            "enrollment_utterances",
            "model_sha256",
            "created_at",
            "updated_at",
        }
        legacy_columns = {
            column[1]
            for column in connection.execute("PRAGMA table_info(speaker_profiles)").fetchall()
        }
        if "account_id" in legacy_columns:
            raise RuntimeError("Cannot safely migrate a partially account-scoped speaker_profiles schema.")
        if not required_columns.issubset(legacy_columns):
            raise RuntimeError("Cannot safely migrate an unknown speaker_profiles schema.")

        connection.execute("BEGIN IMMEDIATE")
        try:
            self._create_account_scoped_table(
                connection,
                table_name="speaker_profiles_account_migration",
            )
            connection.execute(
                """
                INSERT INTO speaker_profiles_account_migration (
                    account_id, speaker_id, embedding, embedding_dim,
                    enrollment_utterances, model_sha256, created_at, updated_at
                )
                SELECT NULL, speaker_id, embedding, embedding_dim,
                       enrollment_utterances, model_sha256, created_at, updated_at
                FROM speaker_profiles
                """
            )
            connection.execute("DROP TABLE speaker_profiles")
            connection.execute(
                "ALTER TABLE speaker_profiles_account_migration RENAME TO speaker_profiles"
            )
        except Exception:
            connection.rollback()
            raise

    @staticmethod
    def _create_indexes(connection: sqlite3.Connection) -> None:
        connection.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_speaker_profiles_account_speaker
            ON speaker_profiles(account_id, speaker_id)
            """
        )

    @staticmethod
    def _validate_model_sha256(model_sha256: str) -> str:
        value = str(model_sha256).strip().lower()
        if not _SHA256_RE.fullmatch(value):
            raise SpeakerVerificationError(
                "model_sha256 must be a 64-character hexadecimal SHA256."
            )
        return value

    @staticmethod
    def _validate_embedding(embedding: np.ndarray) -> np.ndarray:
        value = np.asarray(embedding, dtype=np.float32).reshape(-1)

        if value.shape != (192,):
            raise SpeakerVerificationError(
                f"Speaker profile embedding must be 192-D, got {value.shape}."
            )

        if not np.isfinite(value).all():
            raise SpeakerVerificationError(
                "Speaker profile embedding contains non-finite values."
            )

        norm = float(np.linalg.norm(value))
        if norm <= 1e-12:
            raise SpeakerVerificationError(
                "Speaker profile embedding is zero-norm."
            )

        return (value / norm).astype(np.float32)

    @staticmethod
    def _validate_account_id(account_id: str | None) -> str | None:
        if account_id is None:
            return None
        value = str(account_id).strip()
        if not value:
            raise SpeakerVerificationError("account_id must not be empty.")
        return value

    def save(
        self,
        profile: SpeakerProfile,
        *,
        model_sha256: str,
        account_id: str | None = None,
    ) -> StoredSpeakerProfile:
        speaker_id = profile.speaker_id.strip()
        account_id = self._validate_account_id(account_id)

        if not speaker_id:
            raise SpeakerVerificationError(
                "speaker_id must not be empty."
            )

        model_sha256 = self._validate_model_sha256(model_sha256)
        embedding = self._validate_embedding(profile.embedding)
        now = datetime.now(UTC).isoformat()

        with self._connect() as connection:
            existing = connection.execute(
                """
                SELECT created_at FROM speaker_profiles
                WHERE account_id IS ? AND speaker_id = ?
                """,
                (account_id, speaker_id),
            ).fetchone()

            created_at = existing[0] if existing else now

            values = (
                account_id,
                speaker_id,
                sqlite3.Binary(embedding.tobytes()),
                192,
                int(profile.enrollment_utterances),
                model_sha256,
                created_at,
                now,
            )
            if account_id is None:
                # NULL values do not participate in SQLite UNIQUE conflicts.
                # Keep legacy records deterministically updatable without
                # accidentally treating them as an account-visible fallback.
                if existing:
                    connection.execute(
                        """
                        UPDATE speaker_profiles
                        SET embedding = ?, embedding_dim = ?, enrollment_utterances = ?,
                            model_sha256 = ?, updated_at = ?
                        WHERE account_id IS NULL AND speaker_id = ?
                        """,
                        (values[2], values[3], values[4], values[5], now, speaker_id),
                    )
                else:
                    connection.execute(
                        """
                        INSERT INTO speaker_profiles (
                            account_id, speaker_id, embedding, embedding_dim,
                            enrollment_utterances, model_sha256, created_at, updated_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        values,
                    )
            else:
                connection.execute(
                    """
                    INSERT INTO speaker_profiles (
                        account_id, speaker_id, embedding, embedding_dim,
                        enrollment_utterances, model_sha256, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(account_id, speaker_id) DO UPDATE SET
                        embedding = excluded.embedding,
                        embedding_dim = excluded.embedding_dim,
                        enrollment_utterances = excluded.enrollment_utterances,
                        model_sha256 = excluded.model_sha256,
                        updated_at = excluded.updated_at
                    """,
                    values,
                )
            connection.commit()

        return StoredSpeakerProfile(
            account_id=account_id,
            speaker_id=speaker_id,
            embedding=embedding,
            enrollment_utterances=int(profile.enrollment_utterances),
            model_sha256=model_sha256,
            created_at=created_at,
            updated_at=now,
        )

    def get(
        self,
        speaker_id: str,
        *,
        account_id: str | None = None,
        expected_model_sha256: str | None = None,
    ) -> StoredSpeakerProfile | None:
        account_id = self._validate_account_id(account_id)
        with self._connect() as connection:
            row = connection.execute(
                """
                SELECT account_id,
                       speaker_id,
                       embedding,
                       embedding_dim,
                       enrollment_utterances,
                       model_sha256,
                       created_at,
                       updated_at
                FROM speaker_profiles
                WHERE account_id IS ? AND speaker_id = ?
                """,
                (account_id, str(speaker_id).strip()),
            ).fetchone()

        if row is None:
            return None

        (
            stored_account_id,
            stored_speaker_id,
            embedding_blob,
            embedding_dim,
            enrollment_utterances,
            model_sha256,
            created_at,
            updated_at,
        ) = row

        if int(embedding_dim) != 192:
            raise SpeakerVerificationError(
                "Stored speaker profile has an invalid embedding dimension."
            )

        if expected_model_sha256 is not None:
            expected = self._validate_model_sha256(expected_model_sha256)
            if model_sha256.lower() != expected:
                raise SpeakerVerificationError(
                    "Speaker profile model SHA256 does not match the active model."
                )

        embedding = np.frombuffer(
            embedding_blob,
            dtype=np.float32,
        ).copy()

        embedding = self._validate_embedding(embedding)

        return StoredSpeakerProfile(
            account_id=stored_account_id,
            speaker_id=stored_speaker_id,
            embedding=embedding,
            enrollment_utterances=int(enrollment_utterances),
            model_sha256=model_sha256,
            created_at=created_at,
            updated_at=updated_at,
        )

    def delete(self, speaker_id: str, *, account_id: str) -> bool:
        account_id = self._validate_account_id(account_id)
        if account_id is None:
            raise SpeakerVerificationError("account_id is required to delete a speaker profile.")
        with self._connect() as connection:
            cursor = connection.execute(
                "DELETE FROM speaker_profiles WHERE account_id IS ? AND speaker_id = ?",
                (account_id, str(speaker_id).strip()),
            )
            connection.commit()
            return cursor.rowcount == 1

    def count(self) -> int:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT COUNT(*) FROM speaker_profiles"
            ).fetchone()

        return int(row[0])
