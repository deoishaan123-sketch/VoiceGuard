from __future__ import annotations

import sqlite3
from datetime import UTC, datetime
from pathlib import Path

from fastapi import Depends
from fastapi.testclient import TestClient

from app.auth_dependencies import build_account_dependencies
from app.main import create_app
from app.schemas.auth import AccountRole
from app.services.account_store import AccountStore
from app.settings import Settings
from test_api import FakeRuntime

ORIGIN = "http://localhost:3000"
PASSWORD = "correct horse battery staple"


def make_client(tmp_path: Path) -> tuple[TestClient, AccountStore, Settings]:
    settings = Settings(
        account_database_path=tmp_path / "accounts.sqlite3",
        verification_database_path=tmp_path / "verifications.sqlite3",
        speaker_profile_database_path=tmp_path / "speaker-profiles.sqlite3",
        auth_session_ttl_seconds=3600,
        auth_cookie_secure=False,
    )
    store = AccountStore(settings.account_database_path, 3600)
    app = create_app(settings, FakeRuntime(), account_store=store)
    _, admin_account = build_account_dependencies(settings, lambda: store)

    @app.get("/test/admin-only")
    def admin_only(account=Depends(admin_account)):
        return {"email": account.email, "role": account.role}

    return TestClient(app), store, settings


def credentials(email: str = "user@example.com") -> dict[str, str]:
    return {"email": email, "password": PASSWORD}


def test_existing_accounts_migrate_to_user_role(tmp_path: Path) -> None:
    database_path = tmp_path / "accounts.sqlite3"
    with sqlite3.connect(database_path) as connection:
        connection.execute(
            """
            CREATE TABLE accounts (
                account_id TEXT PRIMARY KEY,
                email TEXT NOT NULL UNIQUE,
                password_hash TEXT NOT NULL,
                created_at TEXT NOT NULL,
                plan TEXT NOT NULL DEFAULT 'free'
            )
            """
        )
        connection.execute(
            "INSERT INTO accounts (account_id, email, password_hash, created_at) VALUES (?, ?, ?, ?)",
            ("account-1", "user@example.com", "corrupt", datetime.now(UTC).isoformat()),
        )
        connection.commit()

    store = AccountStore(database_path, 3600)

    account = store.get_by_email("user@example.com")
    assert account is not None
    assert account.role is AccountRole.USER
    with sqlite3.connect(database_path) as connection:
        assert connection.execute("SELECT role FROM accounts").fetchone()[0] == "user"


def test_public_registration_creates_user_and_rejects_admin_role(tmp_path: Path) -> None:
    client, store, _ = make_client(tmp_path)
    with client:
        rejected = client.post(
            "/api/v1/auth/register",
            json={**credentials(), "role": "admin"},
            headers={"Origin": ORIGIN},
        )
        registered = client.post(
            "/api/v1/auth/register",
            json=credentials(),
            headers={"Origin": ORIGIN},
        )

    assert rejected.status_code == 422
    assert registered.status_code == 201
    assert registered.json()["role"] == "user"
    account = store.get_by_email("user@example.com")
    assert account is not None
    assert account.role is AccountRole.USER


def test_admin_dependency_requires_authentication_and_role(tmp_path: Path) -> None:
    client, store, _ = make_client(tmp_path)
    with client:
        unauthenticated = client.get("/test/admin-only")
        registered = client.post(
            "/api/v1/auth/register",
            json=credentials(),
            headers={"Origin": ORIGIN},
        )
        ordinary_user = client.get("/test/admin-only")

    assert unauthenticated.status_code == 401
    assert registered.status_code == 201
    assert ordinary_user.status_code == 403

    promoted = store.promote_to_admin("user@example.com")
    assert promoted is not None
    assert promoted.role is AccountRole.ADMIN

    with client:
        client.cookies.clear()
        login = client.post(
            "/api/v1/auth/login",
            json=credentials(),
            headers={"Origin": ORIGIN},
        )
        admin_response = client.get("/test/admin-only")

    assert login.status_code == 200
    assert login.json()["role"] == "admin"
    assert admin_response.status_code == 200
    assert admin_response.json() == {"email": "user@example.com", "role": "admin"}


def test_admin_login_returns_verified_role_for_frontend_routing(tmp_path: Path) -> None:
    client, store, _ = make_client(tmp_path)
    store.create_account("admin@example.com", PASSWORD)
    assert store.promote_to_admin("admin@example.com") is not None

    with client:
        response = client.post(
            "/api/v1/auth/login",
            json=credentials("admin@example.com"),
            headers={"Origin": ORIGIN},
        )

    assert response.status_code == 200
    assert response.json()["role"] == "admin"


def test_admin_session_endpoint_enforces_server_role(tmp_path: Path) -> None:
    client, store, _ = make_client(tmp_path)
    with client:
        unauthenticated = client.get("/api/v1/admin/session")
        registered = client.post(
            "/api/v1/auth/register",
            json=credentials(),
            headers={"Origin": ORIGIN},
        )
        ordinary_user = client.get("/api/v1/admin/session")

    assert unauthenticated.status_code == 401
    assert registered.status_code == 201
    assert ordinary_user.status_code == 403

    assert store.promote_to_admin("user@example.com") is not None
    with client:
        client.cookies.clear()
        login = client.post(
            "/api/v1/auth/login",
            json=credentials(),
            headers={"Origin": ORIGIN},
        )
        admin_response = client.get("/api/v1/admin/session")

    assert login.status_code == 200
    assert admin_response.status_code == 200
    assert admin_response.json()["role"] == "admin"


def test_admin_provisioning_is_idempotent_and_does_not_create_accounts(tmp_path: Path) -> None:
    store = AccountStore(tmp_path / "accounts.sqlite3", 3600)

    assert store.promote_to_admin("missing@example.com") is None
    assert store.get_by_email("missing@example.com") is None

    store.create_account("user@example.com", PASSWORD)
    first = store.promote_to_admin("user@example.com")
    second = store.promote_to_admin("user@example.com")

    assert first is not None and first.role is AccountRole.ADMIN
    assert second is not None and second.role is AccountRole.ADMIN
    with sqlite3.connect(tmp_path / "accounts.sqlite3") as connection:
        assert connection.execute("SELECT COUNT(*) FROM accounts").fetchone()[0] == 1
