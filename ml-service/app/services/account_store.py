"""SQLite persistence for local accounts and opaque server-managed sessions."""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from threading import Lock

from app.auth_security import (
    generate_password_reset_token,
    generate_session_token,
    hash_password,
    hash_session_token,
    verify_password,
)
from app.schemas.auth import AccountPlan, AccountRole

DUPLICATE_EMAIL_CONSTRAINT = "UNIQUE constraint failed: accounts.email"


@dataclass(frozen=True)
class AccountRecord:
    account_id: str
    email: str
    created_at: datetime
    plan: AccountPlan
    role: AccountRole


@dataclass(frozen=True)
class UsageReservation:
    scope: str
    identity_hash: str
    period: str
    limit: int


@dataclass(frozen=True)
class UsageSnapshot:
    used_checks: int
    reserved_checks: int
    reset_at: datetime | None


class UsageLimitExceeded(Exception):
    def __init__(self, reset_at: datetime) -> None:
        super().__init__("Analysis quota exhausted.")
        self.reset_at = reset_at


class DuplicateAccountError(Exception):
    pass


class AccountStore:
    def __init__(self, database_path: Path, session_ttl_seconds: int, clock=None) -> None:
        self._path = Path(database_path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._session_ttl = timedelta(seconds=session_ttl_seconds)
        self._clock = clock or (lambda: datetime.now(UTC))
        self._init_lock = Lock()
        self._usage_initialized = False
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
                    CREATE TABLE IF NOT EXISTS accounts (
                        account_id TEXT PRIMARY KEY,
                        email TEXT NOT NULL UNIQUE,
                        password_hash TEXT NOT NULL,
                        created_at TEXT NOT NULL,
                        plan TEXT NOT NULL DEFAULT 'free'
                            CHECK (plan IN ('free', 'plus', 'pro')),
                        role TEXT NOT NULL DEFAULT 'user'
                            CHECK (role IN ('user', 'admin'))
                    );

                    CREATE TABLE IF NOT EXISTS account_sessions (
                        token_hash TEXT PRIMARY KEY,
                        account_id TEXT NOT NULL REFERENCES accounts(account_id) ON DELETE CASCADE,
                        created_at TEXT NOT NULL,
                        expires_at TEXT NOT NULL,
                        revoked_at TEXT
                    );

                    CREATE INDEX IF NOT EXISTS idx_account_sessions_account
                    ON account_sessions(account_id);

                    CREATE INDEX IF NOT EXISTS idx_account_sessions_expires
                    ON account_sessions(expires_at);

                    CREATE INDEX IF NOT EXISTS idx_account_sessions_revoked
                    ON account_sessions(revoked_at);

                    CREATE TABLE IF NOT EXISTS password_reset_tokens (
                        token_hash TEXT PRIMARY KEY,
                        account_id TEXT NOT NULL REFERENCES accounts(account_id) ON DELETE CASCADE,
                        created_at TEXT NOT NULL,
                        expires_at TEXT NOT NULL,
                        used_at TEXT
                    );

                    CREATE INDEX IF NOT EXISTS idx_password_reset_tokens_account
                    ON password_reset_tokens(account_id);

                    CREATE INDEX IF NOT EXISTS idx_password_reset_tokens_expires
                    ON password_reset_tokens(expires_at);
                """
            )
            columns = {row[1] for row in connection.execute("PRAGMA table_info(accounts)").fetchall()}
            if "plan" not in columns:
                connection.execute(
                    """
                    ALTER TABLE accounts
                    ADD COLUMN plan TEXT NOT NULL DEFAULT 'free'
                        CHECK (plan IN ('free', 'plus', 'pro'))
                    """
                )
            if "role" not in columns:
                connection.execute(
                    """
                    ALTER TABLE accounts
                    ADD COLUMN role TEXT NOT NULL DEFAULT 'user'
                        CHECK (role IN ('user', 'admin'))
                    """
                )

    def _initialize_usage(self) -> None:
        if self._usage_initialized:
            return
        with self._init_lock:
            if self._usage_initialized:
                return
            with self._connect() as connection:
                connection.executescript(
                    """
                    CREATE TABLE IF NOT EXISTS account_usage (
                        scope TEXT NOT NULL CHECK (scope IN ('account', 'guest')),
                        identity_hash TEXT NOT NULL,
                        period TEXT NOT NULL,
                        used_checks INTEGER NOT NULL DEFAULT 0 CHECK (used_checks >= 0),
                        reserved_checks INTEGER NOT NULL DEFAULT 0 CHECK (reserved_checks >= 0),
                        exhausted_at TEXT,
                        reset_at TEXT,
                        PRIMARY KEY (scope, identity_hash, period)
                    );

                    CREATE INDEX IF NOT EXISTS idx_account_usage_period
                    ON account_usage(period);
                    """
                )
                columns = {
                    row[1]
                    for row in connection.execute("PRAGMA table_info(account_usage)").fetchall()
                }
                if "exhausted_at" not in columns:
                    connection.execute("ALTER TABLE account_usage ADD COLUMN exhausted_at TEXT")
                if "reset_at" not in columns:
                    connection.execute("ALTER TABLE account_usage ADD COLUMN reset_at TEXT")
            self._usage_initialized = True

    def _now(self) -> datetime:
        now = self._clock()
        if now.tzinfo is None:
            return now.replace(tzinfo=UTC)
        return now.astimezone(UTC)

    @staticmethod
    def usage_period(now: datetime) -> str:
        return f"{now.year:04d}-{now.month:02d}"

    @staticmethod
    def usage_reset_at(period: str) -> datetime:
        year, month = (int(part) for part in period.split("-", 1))
        if month == 12:
            return datetime(year + 1, 1, 1, tzinfo=UTC)
        return datetime(year, month + 1, 1, tzinfo=UTC)

    def current_usage_window(self) -> tuple[str, datetime]:
        period = self.usage_period(self._now())
        return period, self._now() + timedelta(hours=24)

    def reserve_usage(self, scope: str, identity_hash: str, limit: int) -> UsageReservation:
        if scope not in {"account", "guest"}:
            raise ValueError("Unsupported usage scope.")
        now = self._now()
        period = self.usage_period(now)
        self._initialize_usage()
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(
                """
                SELECT period, used_checks, reserved_checks, reset_at
                FROM account_usage
                WHERE scope = ? AND identity_hash = ? AND period = ?
                """,
                (scope, identity_hash, period),
            ).fetchone()
            if row is None:
                row = connection.execute(
                    """
                    SELECT period, used_checks, reserved_checks, reset_at
                    FROM account_usage
                    WHERE scope = ? AND identity_hash = ?
                    ORDER BY period DESC
                    LIMIT 1
                    """,
                    (scope, identity_hash),
                ).fetchone()
                if row is not None and row["period"] != period:
                    connection.execute(
                        """
                        UPDATE account_usage
                        SET period = ?
                        WHERE scope = ? AND identity_hash = ? AND period = ?
                        """,
                        (period, scope, identity_hash, row["period"]),
                    )
            reset_at = (
                datetime.fromisoformat(row["reset_at"])
                if row is not None and row["reset_at"]
                else None
            )
            if reset_at is not None and now >= reset_at:
                connection.execute(
                    """
                    UPDATE account_usage
                    SET used_checks = 0, reserved_checks = 0,
                        exhausted_at = NULL, reset_at = NULL
                    WHERE scope = ? AND identity_hash = ? AND period = ?
                    """,
                    (scope, identity_hash, period),
                )
                row = None
            used_checks = row["used_checks"] if row is not None else 0
            reserved_checks = row["reserved_checks"] if row is not None else 0
            if used_checks + reserved_checks >= limit:
                effective_reset_at = reset_at or now + timedelta(hours=24)
                if reset_at is None and used_checks >= limit:
                    connection.execute(
                        """
                        UPDATE account_usage
                        SET exhausted_at = ?, reset_at = ?
                        WHERE scope = ? AND identity_hash = ? AND period = ?
                        """,
                        (
                            now.isoformat(),
                            effective_reset_at.isoformat(),
                            scope,
                            identity_hash,
                            period,
                        ),
                    )
                raise UsageLimitExceeded(effective_reset_at)
            connection.execute(
                """
                INSERT INTO account_usage
                    (scope, identity_hash, period, used_checks, reserved_checks, exhausted_at, reset_at)
                VALUES (?, ?, ?, 0, 1, NULL, NULL)
                ON CONFLICT(scope, identity_hash, period)
                DO UPDATE SET reserved_checks = reserved_checks + 1
                """,
                (scope, identity_hash, period),
            )
        return UsageReservation(scope, identity_hash, period, limit)

    def commit_usage(self, reservation: UsageReservation) -> None:
        self._initialize_usage()
        with self._connect() as connection:
            updated = connection.execute(
                """
                UPDATE account_usage
                SET used_checks = used_checks + 1,
                    reserved_checks = reserved_checks - 1,
                    exhausted_at = CASE
                        WHEN used_checks + 1 >= ? THEN ?
                        ELSE exhausted_at
                    END,
                    reset_at = CASE
                        WHEN used_checks + 1 >= ? THEN ?
                        ELSE reset_at
                    END
                WHERE scope = ? AND identity_hash = ? AND period = ? AND reserved_checks > 0
                """,
                (
                    reservation.limit,
                    self._now().isoformat(),
                    reservation.limit,
                    (self._now() + timedelta(hours=24)).isoformat(),
                    reservation.scope,
                    reservation.identity_hash,
                    reservation.period,
                ),
            ).rowcount
            if updated != 1:
                raise RuntimeError("Usage reservation could not be committed.")

    def release_usage(self, reservation: UsageReservation) -> None:
        self._initialize_usage()
        with self._connect() as connection:
            updated = connection.execute(
                """
                UPDATE account_usage
                SET reserved_checks = reserved_checks - 1
                WHERE scope = ? AND identity_hash = ? AND period = ? AND reserved_checks > 0
                """,
                (reservation.scope, reservation.identity_hash, reservation.period),
            ).rowcount
            if updated != 1:
                raise RuntimeError("Usage reservation could not be released.")

    def get_usage(
        self,
        scope: str,
        identity_hash: str,
        limit: int | None = None,
    ) -> UsageSnapshot:
        if scope not in {"account", "guest"}:
            raise ValueError("Unsupported usage scope.")
        period = self.usage_period(self._now())
        now = self._now()
        self._initialize_usage()
        with self._connect() as connection:
            row = connection.execute(
                """
                SELECT period, used_checks, reserved_checks, reset_at
                FROM account_usage
                WHERE scope = ? AND identity_hash = ? AND period = ?
                """,
                (scope, identity_hash, period),
            ).fetchone()
            if row is None:
                row = connection.execute(
                    """
                    SELECT period, used_checks, reserved_checks, reset_at
                    FROM account_usage
                    WHERE scope = ? AND identity_hash = ?
                    ORDER BY period DESC
                    LIMIT 1
                    """,
                    (scope, identity_hash),
                ).fetchone()
                if row is not None and row["period"] != period:
                    connection.execute(
                        """
                        UPDATE account_usage
                        SET period = ?
                        WHERE scope = ? AND identity_hash = ? AND period = ?
                        """,
                        (period, scope, identity_hash, row["period"]),
                    )
        if row is None:
            return UsageSnapshot(used_checks=0, reserved_checks=0, reset_at=None)
        reset_at = datetime.fromisoformat(row["reset_at"]) if row["reset_at"] else None
        if reset_at is not None and now >= reset_at:
            with self._connect() as connection:
                connection.execute(
                    """
                    UPDATE account_usage
                    SET used_checks = 0, reserved_checks = 0,
                        exhausted_at = NULL, reset_at = NULL
                    WHERE scope = ? AND identity_hash = ? AND period = ?
                    """,
                    (scope, identity_hash, period),
                )
            return UsageSnapshot(used_checks=0, reserved_checks=0, reset_at=None)
        if reset_at is None and limit is not None and row["used_checks"] >= limit:
            reset_at = now + timedelta(hours=24)
            with self._connect() as connection:
                connection.execute(
                    """
                    UPDATE account_usage
                    SET exhausted_at = ?, reset_at = ?
                    WHERE scope = ? AND identity_hash = ? AND period = ?
                    """,
                    (now.isoformat(), reset_at.isoformat(), scope, identity_hash, period),
                )
        return UsageSnapshot(row["used_checks"], row["reserved_checks"], reset_at)

    @staticmethod
    def _account(row: sqlite3.Row) -> AccountRecord:
        return AccountRecord(
            account_id=row["account_id"],
            email=row["email"],
            created_at=datetime.fromisoformat(row["created_at"]),
            plan=AccountPlan(row["plan"]),
            role=AccountRole(row["role"]),
        )

    @staticmethod
    def _cleanup_sessions(connection: sqlite3.Connection, now: datetime) -> None:
        connection.execute(
            """
            DELETE FROM account_sessions
            WHERE expires_at <= ? OR revoked_at IS NOT NULL
            """,
            (now.isoformat(),),
        )

    def _insert_session(
        self,
        connection: sqlite3.Connection,
        account_id: str,
        now: datetime,
    ) -> str:
        token = generate_session_token()
        connection.execute(
            """
            INSERT INTO account_sessions
                (token_hash, account_id, created_at, expires_at, revoked_at)
            VALUES (?, ?, ?, ?, NULL)
            """,
            (
                hash_session_token(token),
                account_id,
                now.isoformat(),
                (now + self._session_ttl).isoformat(),
            ),
        )
        return token

    def create_account(self, email: str, password: str) -> tuple[AccountRecord, str]:
        now = self._now()
        account_id = __import__("uuid").uuid4().hex
        try:
            with self._connect() as connection:
                self._cleanup_sessions(connection, now)
                connection.execute(
                    """
                    INSERT INTO accounts (account_id, email, password_hash, created_at, plan, role)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        account_id,
                        email,
                        hash_password(password),
                        now.isoformat(),
                        AccountPlan.FREE.value,
                        AccountRole.USER.value,
                    ),
                )
                token = self._insert_session(connection, account_id, now)
        except sqlite3.IntegrityError as error:
            if str(error) == DUPLICATE_EMAIL_CONSTRAINT:
                raise DuplicateAccountError from error
            raise

        account = AccountRecord(
            account_id=account_id,
            email=email,
            created_at=now,
            plan=AccountPlan.FREE,
            role=AccountRole.USER,
        )
        return account, token

    def get_by_email(self, email: str) -> AccountRecord | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM accounts WHERE email = ?",
                (email,),
            ).fetchone()
        return self._account(row) if row is not None else None

    def promote_to_admin(self, email: str) -> AccountRecord | None:
        with self._connect() as connection:
            connection.execute(
                "UPDATE accounts SET role = ? WHERE email = ?",
                (AccountRole.ADMIN.value, email),
            )
            row = connection.execute(
                "SELECT * FROM accounts WHERE email = ?",
                (email,),
            ).fetchone()
        return self._account(row) if row is not None else None

    def authenticate(self, email: str, password: str) -> AccountRecord | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM accounts WHERE email = ?",
                (email,),
            ).fetchone()

        if row is None or not verify_password(password, row["password_hash"]):
            return None
        return self._account(row)

    def create_session(self, account_id: str) -> str:
        now = self._now()
        with self._connect() as connection:
            self._cleanup_sessions(connection, now)
            return self._insert_session(connection, account_id, now)

    def get_by_session(self, token: str) -> AccountRecord | None:
        now = self._now()
        token_hash = hash_session_token(token)
        with self._connect() as connection:
            self._cleanup_sessions(connection, now)
            row = connection.execute(
                """
                SELECT accounts.*
                FROM account_sessions
                JOIN accounts ON accounts.account_id = account_sessions.account_id
                WHERE account_sessions.token_hash = ?
                  AND account_sessions.revoked_at IS NULL
                  AND account_sessions.expires_at > ?
                """,
                (token_hash, now.isoformat()),
            ).fetchone()
        return self._account(row) if row is not None else None

    def cleanup_sessions(self) -> None:
        with self._connect() as connection:
            self._cleanup_sessions(connection, self._now())

    def revoke_session(self, token: str) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                UPDATE account_sessions
                SET revoked_at = ?
                WHERE token_hash = ? AND revoked_at IS NULL
                """,
                (self._now().isoformat(), hash_session_token(token)),
            )

    def reset_password_for_account(self, email: str, password: str) -> bool:
        account = self.get_by_email(email)
        if account is None:
            return False
        now = self._now().isoformat()
        with self._connect() as connection:
            connection.execute(
                "UPDATE accounts SET password_hash = ? WHERE account_id = ?",
                (hash_password(password), account.account_id),
            )
            connection.execute(
                """
                UPDATE account_sessions
                SET revoked_at = ?
                WHERE account_id = ? AND revoked_at IS NULL
                """,
                (now, account.account_id),
            )
        return True

    def create_password_reset_token(self, account_id: str, ttl_seconds: int) -> str:
        now = self._now()
        token = generate_password_reset_token()
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO password_reset_tokens
                    (token_hash, account_id, created_at, expires_at, used_at)
                VALUES (?, ?, ?, ?, NULL)
                """,
                (
                    hash_session_token(token),
                    account_id,
                    now.isoformat(),
                    (now + timedelta(seconds=ttl_seconds)).isoformat(),
                ),
            )
        return token

    def reset_password_with_token(self, token: str, password: str) -> bool:
        now = self._now()
        token_hash = hash_session_token(token)
        now_text = now.isoformat()
        with self._connect() as connection:
            row = connection.execute(
                """
                SELECT account_id
                FROM password_reset_tokens
                WHERE token_hash = ? AND used_at IS NULL AND expires_at > ?
                """,
                (token_hash, now_text),
            ).fetchone()
            if row is None:
                return False

            connection.execute(
                "UPDATE accounts SET password_hash = ? WHERE account_id = ?",
                (hash_password(password), row["account_id"]),
            )
            connection.execute(
                """
                UPDATE password_reset_tokens
                SET used_at = ?
                WHERE token_hash = ? AND used_at IS NULL
                """,
                (now_text, token_hash),
            )
            connection.execute(
                """
                UPDATE account_sessions
                SET revoked_at = ?
                WHERE account_id = ? AND revoked_at IS NULL
                """,
                (now_text, row["account_id"]),
            )
        return True
