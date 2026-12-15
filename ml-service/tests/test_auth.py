from __future__ import annotations

import sqlite3
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from test_api import FakeRuntime

from app.auth_security import generate_session_token, hash_session_token
from app.main import create_app
from app.services.account_store import AccountStore
from app.settings import Settings

ORIGIN = "http://localhost:3000"
PASSWORD = "correct horse battery staple"


def make_client(tmp_path: Path, *, ttl: int = 3600) -> tuple[TestClient, AccountStore, Settings]:
    settings = Settings(
        account_database_path=tmp_path / "accounts.sqlite3",
        verification_database_path=tmp_path / "verifications.sqlite3",
        speaker_profile_database_path=tmp_path / "speaker-profiles.sqlite3",
        auth_session_ttl_seconds=ttl,
        auth_cookie_secure=False,
    )
    store = AccountStore(settings.account_database_path, ttl)
    return TestClient(create_app(settings, FakeRuntime(), account_store=store)), store, settings


def auth_headers() -> dict[str, str]:
    return {"Origin": ORIGIN}


def credentials(email: str = "User@example.com", password: str = PASSWORD) -> dict[str, str]:
    return {"email": email, "password": password}


def test_secure_cookie_is_the_default() -> None:
    assert Settings().auth_cookie_secure is True


def test_registration_creates_account_and_auto_logs_in(tmp_path: Path) -> None:
    client, _, settings = make_client(tmp_path)
    with client:
        response = client.post(
            "/api/v1/auth/register",
            json=credentials(),
            headers=auth_headers(),
        )
        current = client.get("/api/v1/auth/me")

    assert response.status_code == 201
    assert response.json()["email"] == "user@example.com"
    assert response.json()["plan"] == "free"
    assert response.cookies.get(settings.auth_cookie_name)
    cookie = response.headers["set-cookie"]
    assert "HttpOnly" in cookie
    assert "SameSite=lax" in cookie
    assert "Path=/" in cookie
    assert "Max-Age=3600" in cookie
    assert "Secure" not in cookie
    assert current.status_code == 200
    assert current.json()["account_id"] == response.json()["account_id"]

    with sqlite3.connect(settings.account_database_path) as connection:
        account = connection.execute("SELECT password_hash FROM accounts").fetchone()
        session = connection.execute("SELECT token_hash FROM account_sessions").fetchone()
    assert account is not None
    assert account[0].startswith("$argon2")
    assert PASSWORD not in account[0]
    assert session is not None
    assert response.cookies.get(settings.auth_cookie_name) not in session[0]


def test_login_logout_and_revocation(tmp_path: Path) -> None:
    client, _, _ = make_client(tmp_path)
    with client:
        registered = client.post("/api/v1/auth/register", json=credentials(), headers=auth_headers())
        client.cookies.clear()
        login = client.post("/api/v1/auth/login", json=credentials(), headers=auth_headers())
        assert login.status_code == 200
        assert client.get("/api/v1/auth/me").status_code == 200
        logout = client.post("/api/v1/auth/logout", headers=auth_headers())
        after_logout = client.get("/api/v1/auth/me")

    assert registered.status_code == 201
    assert logout.status_code == 204
    assert after_logout.status_code == 401
    cleared_cookie = logout.headers.get("set-cookie", "")
    assert "voxguard_session=" in cleared_cookie
    assert "Max-Age=0" in cleared_cookie
    assert "expires=" in cleared_cookie.lower()
    assert "HttpOnly" in cleared_cookie
    assert "SameSite=lax" in cleared_cookie
    assert "Path=/" in cleared_cookie
    assert "Secure" not in cleared_cookie


def test_secure_cookie_mode_sets_secure_attribute(tmp_path: Path) -> None:
    client, _, settings = make_client(tmp_path)
    settings.auth_cookie_secure = True
    with client:
        response = client.post("/api/v1/auth/register", json=credentials(), headers=auth_headers())

    assert response.status_code == 201
    assert "Secure" in response.headers["set-cookie"]


def test_cross_site_session_cookie_uses_none_and_secure_attributes(tmp_path: Path) -> None:
    client, _, settings = make_client(tmp_path)
    settings.auth_cookie_secure = True
    settings.auth_cookie_samesite = "none"
    with client:
        response = client.post("/api/v1/auth/register", json=credentials(), headers=auth_headers())
        logout = client.post(
            "/api/v1/auth/logout",
            headers={
                **auth_headers(),
                "Cookie": f"{settings.auth_cookie_name}={response.cookies[settings.auth_cookie_name]}",
            },
        )

    assert response.status_code == 201
    cookie = response.headers["set-cookie"]
    assert "SameSite=none" in cookie
    assert "Secure" in cookie
    assert logout.status_code == 204
    cleared_cookie = logout.headers["set-cookie"]
    assert "SameSite=none" in cleared_cookie
    assert "Secure" in cleared_cookie


def test_registration_rolls_back_when_initial_session_creation_fails(tmp_path: Path, monkeypatch) -> None:
    store = AccountStore(tmp_path / "accounts.sqlite3", 3600)

    def fail_initial_session(*args, **kwargs):
        raise RuntimeError("session insert failed")

    monkeypatch.setattr(store, "_insert_session", fail_initial_session)

    try:
        store.create_account("user@example.com", PASSWORD)
    except RuntimeError as error:
        assert str(error) == "session insert failed"
    else:
        raise AssertionError("expected initial session creation to fail")

    with sqlite3.connect(tmp_path / "accounts.sqlite3") as connection:
        assert connection.execute("SELECT COUNT(*) FROM accounts").fetchone()[0] == 0
        assert connection.execute("SELECT COUNT(*) FROM account_sessions").fetchone()[0] == 0


def test_unexpected_integrity_error_propagates_and_rolls_back(tmp_path: Path, monkeypatch) -> None:
    store = AccountStore(tmp_path / "accounts.sqlite3", 3600)

    def fail_with_unrelated_integrity_error(*args, **kwargs):
        raise sqlite3.IntegrityError("UNIQUE constraint failed: account_sessions.token_hash")

    monkeypatch.setattr(store, "_insert_session", fail_with_unrelated_integrity_error)

    with pytest.raises(sqlite3.IntegrityError, match="account_sessions.token_hash"):
        store.create_account("user@example.com", PASSWORD)

    with sqlite3.connect(tmp_path / "accounts.sqlite3") as connection:
        assert connection.execute("SELECT COUNT(*) FROM accounts").fetchone()[0] == 0
        assert connection.execute("SELECT COUNT(*) FROM account_sessions").fetchone()[0] == 0


def test_client_cannot_assign_paid_plan_during_registration(tmp_path: Path) -> None:
    client, _, settings = make_client(tmp_path)
    with client:
        response = client.post(
            "/api/v1/auth/register",
            json={**credentials(), "plan": "pro"},
            headers=auth_headers(),
        )
        registered = client.post("/api/v1/auth/register", json=credentials(), headers=auth_headers())
        client.cookies.clear()
        login = client.post(
            "/api/v1/auth/login",
            json={**credentials(), "plan": "plus"},
            headers=auth_headers(),
        )

    assert response.status_code == 422
    assert registered.status_code == 201
    assert login.status_code == 422
    with sqlite3.connect(settings.account_database_path) as connection:
        assert connection.execute("SELECT plan FROM accounts").fetchone()[0] == "free"


def test_existing_accounts_without_plan_migrate_to_free(tmp_path: Path) -> None:
    database_path = tmp_path / "accounts.sqlite3"
    with sqlite3.connect(database_path) as connection:
        connection.execute(
            """
            CREATE TABLE accounts (
                account_id TEXT PRIMARY KEY,
                email TEXT NOT NULL UNIQUE,
                password_hash TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        connection.execute(
            "INSERT INTO accounts (account_id, email, password_hash, created_at) VALUES (?, ?, ?, ?)",
            ("account-1", "user@example.com", "corrupt", datetime.now(UTC).isoformat()),
        )
        connection.commit()

    store = AccountStore(database_path, 3600)

    with sqlite3.connect(database_path) as connection:
        assert connection.execute("SELECT plan FROM accounts WHERE account_id = ?", ("account-1",)).fetchone()[0] == "free"
    assert store.authenticate("user@example.com", PASSWORD) is None


def test_sqlite_rejects_invalid_account_plan(tmp_path: Path) -> None:
    store = AccountStore(tmp_path / "accounts.sqlite3", 3600)
    account, _ = store.create_account("user@example.com", PASSWORD)

    with sqlite3.connect(tmp_path / "accounts.sqlite3") as connection, pytest.raises(sqlite3.IntegrityError):
        connection.execute(
            "UPDATE accounts SET plan = ? WHERE account_id = ?",
            ("enterprise", account.account_id),
        )


def test_corrupted_password_hash_fails_login_without_internal_error(tmp_path: Path) -> None:
    client, _, settings = make_client(tmp_path)
    with client:
        registered = client.post("/api/v1/auth/register", json=credentials(), headers=auth_headers())
        with sqlite3.connect(settings.account_database_path) as connection:
            connection.execute(
                "UPDATE accounts SET password_hash = ? WHERE email = ?",
                ("not-a-valid-password-hash", "user@example.com"),
            )
            connection.commit()
        client.cookies.clear()
        login = client.post("/api/v1/auth/login", json=credentials(), headers=auth_headers())

    assert registered.status_code == 201
    assert login.status_code == 401
    assert login.json()["detail"] == "Invalid credentials."
    assert "hash" not in login.text.lower()


def test_auth_rate_limits_exhaust_and_registration_login_scopes_are_independent(tmp_path: Path) -> None:
    settings = Settings(
        account_database_path=tmp_path / "accounts.sqlite3",
        verification_database_path=tmp_path / "verifications.sqlite3",
        speaker_profile_database_path=tmp_path / "speaker-profiles.sqlite3",
        auth_cookie_secure=False,
        auth_register_rate_limit_per_window=1,
        auth_register_email_rate_limit_per_window=10,
        auth_login_rate_limit_per_window=1,
        auth_login_email_rate_limit_per_window=10,
    )
    store = AccountStore(settings.account_database_path, settings.auth_session_ttl_seconds)
    client = TestClient(create_app(settings, FakeRuntime(), account_store=store))
    with client:
        registered = client.post("/api/v1/auth/register", json=credentials(), headers=auth_headers())
        second_registration = client.post(
            "/api/v1/auth/register",
            json=credentials(email="other@example.com"),
            headers=auth_headers(),
        )
        client.cookies.clear()
        login = client.post("/api/v1/auth/login", json=credentials(), headers=auth_headers())
        second_login = client.post("/api/v1/auth/login", json=credentials(), headers=auth_headers())

    assert registered.status_code == 201
    assert second_registration.status_code == 429
    assert login.status_code == 200
    assert second_login.status_code == 429


def test_email_rate_limit_is_independent_from_ip_limit(tmp_path: Path) -> None:
    settings = Settings(
        account_database_path=tmp_path / "accounts.sqlite3",
        verification_database_path=tmp_path / "verifications.sqlite3",
        speaker_profile_database_path=tmp_path / "speaker-profiles.sqlite3",
        auth_cookie_secure=False,
        auth_register_rate_limit_per_window=10,
        auth_register_email_rate_limit_per_window=1,
    )
    store = AccountStore(settings.account_database_path, 3600)
    client = TestClient(create_app(settings, FakeRuntime(), account_store=store))
    with client:
        first = client.post("/api/v1/auth/register", json=credentials(), headers=auth_headers())
        second = client.post("/api/v1/auth/register", json=credentials(), headers=auth_headers())

    assert first.status_code == 201
    assert second.status_code == 429


def test_password_reset_flow_revokes_sessions_and_token_is_single_use(tmp_path: Path) -> None:
    sent_tokens: list[str] = []

    def sender(_settings, _email: str, token: str) -> None:
        sent_tokens.append(token)

    settings = Settings(
        account_database_path=tmp_path / "accounts.sqlite3",
        verification_database_path=tmp_path / "verifications.sqlite3",
        speaker_profile_database_path=tmp_path / "speaker-profiles.sqlite3",
        auth_cookie_secure=False,
        smtp_host="smtp.example.test",
        smtp_from_email="no-reply@example.test",
    )
    store = AccountStore(settings.account_database_path, 3600)
    client = TestClient(
        create_app(
            settings,
            FakeRuntime(),
            account_store=store,
            password_reset_email_sender=sender,
        )
    )
    with client:
        registration = client.post("/api/v1/auth/register", json=credentials(), headers=auth_headers())
        request = client.post(
            "/api/v1/auth/password-reset/request",
            json={"email": "USER@example.com"},
            headers=auth_headers(),
        )
        old_session = client.get("/api/v1/auth/me")
        reset = client.post(
            "/api/v1/auth/password-reset/confirm",
            json={"token": sent_tokens[0], "password": "new correct horse"},
            headers=auth_headers(),
        )
        revoked = client.get("/api/v1/auth/me")
        reused = client.post(
            "/api/v1/auth/password-reset/confirm",
            json={"token": sent_tokens[0], "password": "another correct password"},
            headers=auth_headers(),
        )
        client.cookies.clear()
        old_login = client.post("/api/v1/auth/login", json=credentials(), headers=auth_headers())
        new_login = client.post(
            "/api/v1/auth/login",
            json={"email": "user@example.com", "password": "new correct horse"},
            headers=auth_headers(),
        )

    assert registration.status_code == 201
    assert request.status_code == 202
    assert old_session.status_code == 200
    assert reset.status_code == 204
    assert revoked.status_code == 401
    assert reused.status_code == 400
    assert old_login.status_code == 401
    assert new_login.status_code == 200


def test_password_reset_unknown_email_is_generic_and_rate_limited(tmp_path: Path) -> None:
    settings = Settings(
        account_database_path=tmp_path / "accounts.sqlite3",
        verification_database_path=tmp_path / "verifications.sqlite3",
        speaker_profile_database_path=tmp_path / "speaker-profiles.sqlite3",
        auth_cookie_secure=False,
        smtp_host="smtp.example.test",
        smtp_from_email="no-reply@example.test",
        password_reset_rate_limit_per_window=1,
    )
    sender = lambda _settings, _email, _token: None
    client = TestClient(create_app(settings, FakeRuntime(), password_reset_email_sender=sender))
    with client:
        first = client.post(
            "/api/v1/auth/password-reset/request",
            json={"email": "unknown@example.com"},
            headers=auth_headers(),
        )
        second = client.post(
            "/api/v1/auth/password-reset/request",
            json={"email": "unknown@example.com"},
            headers=auth_headers(),
        )

    assert first.status_code == 202
    assert "If an account exists" in first.json()["message"]
    assert second.status_code == 429


def test_password_reset_token_expiry_and_invalid_token(tmp_path: Path) -> None:
    current_time = [datetime.now(UTC)]
    settings = Settings(
        account_database_path=tmp_path / "accounts.sqlite3",
        verification_database_path=tmp_path / "verifications.sqlite3",
        speaker_profile_database_path=tmp_path / "speaker-profiles.sqlite3",
        auth_cookie_secure=False,
        smtp_host="smtp.example.test",
        smtp_from_email="no-reply@example.test",
        password_reset_token_ttl_seconds=60,
    )
    store = AccountStore(settings.account_database_path, 3600, clock=lambda: current_time[0])
    sent_tokens: list[str] = []
    client = TestClient(
        create_app(
            settings,
            FakeRuntime(),
            account_store=store,
            password_reset_email_sender=lambda _settings, _email, token: sent_tokens.append(token),
        )
    )
    account, _ = store.create_account("user@example.com", PASSWORD)
    with client:
        request = client.post(
            "/api/v1/auth/password-reset/request",
            json={"email": account.email},
            headers=auth_headers(),
        )
        invalid = client.post(
            "/api/v1/auth/password-reset/confirm",
            json={"token": "not-a-token", "password": "new correct horse"},
            headers=auth_headers(),
        )
        current_time[0] += timedelta(seconds=61)
        expired = client.post(
            "/api/v1/auth/password-reset/confirm",
            json={"token": sent_tokens[0], "password": "new correct horse"},
            headers=auth_headers(),
        )

    assert request.status_code == 202
    assert invalid.status_code == 400
    assert expired.status_code == 400


def test_expired_session_is_rejected(tmp_path: Path) -> None:
    current_time = [datetime.now(UTC)]
    settings = Settings(
        account_database_path=tmp_path / "accounts.sqlite3",
        verification_database_path=tmp_path / "verifications.sqlite3",
        speaker_profile_database_path=tmp_path / "speaker-profiles.sqlite3",
        auth_session_ttl_seconds=60,
        auth_cookie_secure=False,
    )
    store = AccountStore(settings.account_database_path, 60, clock=lambda: current_time[0])
    client = TestClient(create_app(settings, FakeRuntime(), account_store=store))
    with client:
        registration = client.post("/api/v1/auth/register", json=credentials(), headers=auth_headers())
        assert registration.status_code == 201
        current_time[0] += timedelta(seconds=61)
        expired = client.get("/api/v1/auth/me")

    assert expired.status_code == 401


def test_cleanup_removes_expired_and_revoked_sessions_but_keeps_valid_session(tmp_path: Path) -> None:
    current_time = [datetime.now(UTC)]
    store = AccountStore(tmp_path / "accounts.sqlite3", 60, clock=lambda: current_time[0])
    account, valid_token = store.create_account("valid@example.com", PASSWORD)
    revoked_token = generate_session_token()
    expired_token = generate_session_token()
    with sqlite3.connect(tmp_path / "accounts.sqlite3") as connection:
        connection.execute(
            """
            INSERT INTO account_sessions
                (token_hash, account_id, created_at, expires_at, revoked_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                hash_session_token(revoked_token),
                account.account_id,
                current_time[0].isoformat(),
                (current_time[0] + timedelta(seconds=60)).isoformat(),
                current_time[0].isoformat(),
            ),
        )
        connection.execute(
            """
            INSERT INTO account_sessions
                (token_hash, account_id, created_at, expires_at, revoked_at)
            VALUES (?, ?, ?, ?, NULL)
            """,
            (
                hash_session_token(expired_token),
                account.account_id,
                (current_time[0] - timedelta(seconds=120)).isoformat(),
                (current_time[0] - timedelta(seconds=60)).isoformat(),
            ),
        )
        connection.commit()

    store.cleanup_sessions()

    assert store.get_by_session(valid_token) is not None
    assert store.get_by_session(revoked_token) is None
    assert store.get_by_session(expired_token) is None


def test_state_changing_auth_requests_reject_untrusted_origins(tmp_path: Path) -> None:
    client, _, _ = make_client(tmp_path)
    with client:
        missing = client.post("/api/v1/auth/register", json=credentials())
        untrusted = client.post(
            "/api/v1/auth/login",
            json=credentials(),
            headers={"Origin": "https://attacker.example"},
        )
        logout = client.post(
            "/api/v1/auth/logout",
            headers={"Origin": "https://attacker.example"},
        )

    assert missing.status_code == 403
    assert untrusted.status_code == 403
    assert logout.status_code == 403


def test_cors_credentials_are_limited_to_explicit_origins(tmp_path: Path) -> None:
    client, _, _ = make_client(tmp_path)
    with client:
        allowed = client.options(
            "/api/v1/auth/login",
            headers={
                "Origin": ORIGIN,
                "Access-Control-Request-Method": "POST",
            },
        )
        rejected = client.options(
            "/api/v1/auth/login",
            headers={
                "Origin": "https://attacker.example",
                "Access-Control-Request-Method": "POST",
            },
        )

    assert allowed.status_code == 200
    assert allowed.headers["access-control-allow-origin"] == ORIGIN
    assert allowed.headers["access-control-allow-credentials"] == "true"
    assert rejected.status_code == 400


def test_configured_origin_is_shared_by_cors_and_auth(tmp_path: Path) -> None:
    origin = "https://voiceguard.example"
    settings = Settings(
        account_database_path=tmp_path / "accounts.sqlite3",
        verification_database_path=tmp_path / "verifications.sqlite3",
        speaker_profile_database_path=tmp_path / "speaker-profiles.sqlite3",
        frontend_allowed_origins=origin,
        auth_cookie_secure=False,
    )
    store = AccountStore(settings.account_database_path, settings.auth_session_ttl_seconds)

    with TestClient(create_app(settings, FakeRuntime(), account_store=store)) as api:
        cors = api.options(
            "/api/v1/auth/login",
            headers={
                "Origin": origin,
                "Access-Control-Request-Method": "POST",
            },
        )
        registration = api.post(
            "/api/v1/auth/register",
            json=credentials(),
            headers={"Origin": origin},
        )

    assert cors.headers["access-control-allow-origin"] == origin
    assert registration.status_code == 201


def test_unrelated_app_construction_does_not_initialize_account_database(tmp_path: Path) -> None:
    settings = Settings(
        account_database_path=tmp_path / "accounts.sqlite3",
        verification_database_path=tmp_path / "verifications.sqlite3",
        speaker_profile_database_path=tmp_path / "speaker-profiles.sqlite3",
    )
    create_app(settings, FakeRuntime())

    assert not settings.account_database_path.exists()
