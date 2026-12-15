from __future__ import annotations

import sqlite3
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from pathlib import Path

from fastapi.testclient import TestClient
from test_api import FakeRuntime, wav_payload

from app.auth_security import hash_guest_identifier
from app.main import create_app
from app.security import API_KEY_HEADER
from app.services.account_store import AccountStore, UsageLimitExceeded
from app.settings import Settings

PASSWORD = "correct horse battery staple"
ORIGIN = "http://localhost:3000"


def make_usage_client(
    tmp_path: Path,
    *,
    account_limit: int = 10,
    guest_limit: int = 2,
    clock=None,
    runtime=None,
) -> tuple[TestClient, AccountStore, Settings]:
    settings = Settings(
        account_database_path=tmp_path / "accounts.sqlite3",
        verification_database_path=tmp_path / "verifications.sqlite3",
        speaker_profile_database_path=tmp_path / "speaker-profiles.sqlite3",
        auth_cookie_secure=False,
        monthly_voice_check_limit_free=account_limit,
        monthly_voice_check_limit_guest=guest_limit,
        monthly_voice_check_limit_plus=account_limit,
        monthly_voice_check_limit_pro=account_limit,
    )
    store = AccountStore(settings.account_database_path, settings.auth_session_ttl_seconds, clock=clock)
    return TestClient(create_app(settings, runtime or FakeRuntime(), account_store=store)), store, settings


def analyze(client: TestClient, *, seconds: float = 5.0):
    return client.post("/api/v1/analyze", files={"file": ("sample.wav", wav_payload(seconds), "audio/wav")})


def register(client: TestClient, email: str) -> None:
    response = client.post(
        "/api/v1/auth/register",
        json={"email": email, "password": PASSWORD},
        headers={"Origin": ORIGIN},
    )
    assert response.status_code == 201


def test_guest_first_and_last_checks_then_quota_reset_response(tmp_path: Path) -> None:
    client, _, settings = make_usage_client(tmp_path, guest_limit=2)
    with client:
        first = analyze(client)
        second = analyze(client)
        rejected = analyze(client)
        usage = client.get("/api/v1/usage")

    assert first.status_code == 200
    assert second.status_code == 200
    assert rejected.status_code == 429
    assert rejected.headers["retry-after"]
    assert usage.json()["scope"] == "guest"
    assert "plan" not in usage.json()
    assert usage.json()["used_checks"] == 2
    assert usage.json()["monthly_limit"] == 2
    assert usage.json()["remaining_checks"] == 0
    assert settings.guest_cookie_name in client.cookies


def test_account_quota_is_separate_from_guest_and_other_account(tmp_path: Path) -> None:
    client, _, _ = make_usage_client(tmp_path, account_limit=1, guest_limit=2)
    with client:
        register(client, "first@example.com")
        assert analyze(client).status_code == 200
        assert analyze(client).status_code == 429
        first_usage = client.get("/api/v1/usage")
        client.cookies.clear()
        register(client, "second@example.com")
        assert analyze(client).status_code == 200
        second_usage = client.get("/api/v1/usage")
        client.cookies.clear()
        assert analyze(client).status_code == 200
        guest_usage = client.get("/api/v1/usage")

    assert first_usage.json()["scope"] == "account"
    assert first_usage.json()["used_checks"] == 1
    assert second_usage.json()["used_checks"] == 1
    assert guest_usage.json()["scope"] == "guest"
    assert guest_usage.json()["used_checks"] == 1


def test_ten_analysis_limit_resets_24_hours_after_exhaustion(tmp_path: Path) -> None:
    current = [datetime(2026, 1, 31, 23, 59, tzinfo=UTC)]
    client, _, _ = make_usage_client(tmp_path, guest_limit=10, clock=lambda: current[0])
    with client:
        for _ in range(10):
            assert analyze(client).status_code == 200
        exhausted = client.get("/api/v1/usage")
        rejected = analyze(client)
        current[0] += timedelta(hours=24)
        reset = client.get("/api/v1/usage")
        accepted_after_reset = analyze(client)

    assert exhausted.json()["used_checks"] == 10
    assert exhausted.json()["remaining_checks"] == 0
    assert exhausted.json()["reset_at"] == "2026-02-01T23:59:00Z"
    assert rejected.status_code == 429
    assert reset.json()["used_checks"] == 0
    assert reset.json()["remaining_checks"] == 10
    assert reset.json().get("reset_at") is None
    assert accepted_after_reset.status_code == 200


def test_invalid_upload_does_not_consume_guest_quota(tmp_path: Path) -> None:
    client, _, _ = make_usage_client(tmp_path, guest_limit=1)
    with client:
        invalid = client.post("/api/v1/analyze", files={"file": ("bad.txt", b"bad", "text/plain")})
        usage = client.get("/api/v1/usage")

    assert invalid.status_code == 415
    assert usage.json()["used_checks"] == 0
    assert usage.json()["remaining_checks"] == 1


def test_failed_analysis_releases_reservation(tmp_path: Path) -> None:
    class FailingRuntime(FakeRuntime):
        def predict(self, _):
            raise RuntimeError("simulated inference failure")

    client, _, _ = make_usage_client(tmp_path, guest_limit=1, runtime=FailingRuntime())
    client = TestClient(client.app, raise_server_exceptions=False)
    with client:
        failed = analyze(client)
        usage = client.get("/api/v1/usage")

    assert failed.status_code == 500
    assert usage.json()["used_checks"] == 0
    assert usage.json()["remaining_checks"] == 1


def test_guest_cookie_is_flagged_and_only_hash_is_stored(tmp_path: Path) -> None:
    client, _, settings = make_usage_client(tmp_path, guest_limit=1)
    with client:
        response = analyze(client)

    token = client.cookies.get(settings.guest_cookie_name)
    assert token
    cookie_header = response.headers["set-cookie"]
    assert "HttpOnly" in cookie_header
    assert "SameSite=lax" in cookie_header
    assert "Path=/" in cookie_header
    with sqlite3.connect(settings.account_database_path) as connection:
        stored = connection.execute("SELECT identity_hash FROM account_usage").fetchone()[0]
    assert stored == hash_guest_identifier(token)
    assert token not in stored


def test_concurrent_reservations_cannot_exceed_limit(tmp_path: Path) -> None:
    store = AccountStore(tmp_path / "accounts.sqlite3", 3600)

    def reserve_and_commit(_: int) -> bool:
        try:
            reservation = store.reserve_usage("guest", "hashed-guest", 2)
        except UsageLimitExceeded:
            return False
        store.commit_usage(reservation)
        return True

    with ThreadPoolExecutor(max_workers=8) as executor:
        results = list(executor.map(reserve_and_commit, range(8)))

    assert sum(results) == 2
    assert store.get_usage("guest", "hashed-guest").used_checks == 2


def test_api_key_protection_remains_in_force_for_usage(tmp_path: Path) -> None:
    settings = Settings(
        api_auth_token="test-key",
        account_database_path=tmp_path / "accounts.sqlite3",
        verification_database_path=tmp_path / "verifications.sqlite3",
        speaker_profile_database_path=tmp_path / "speaker-profiles.sqlite3",
        auth_cookie_secure=False,
    )
    store = AccountStore(settings.account_database_path, settings.auth_session_ttl_seconds)
    with TestClient(create_app(settings, FakeRuntime(), account_store=store)) as client:
        missing = client.get("/api/v1/usage")
        valid = client.get("/api/v1/usage", headers={API_KEY_HEADER: "test-key"})

    assert missing.status_code == 401
    assert valid.status_code == 200


def test_missing_or_invalid_session_falls_back_to_guest_safely(tmp_path: Path) -> None:
    client, _, settings = make_usage_client(tmp_path, account_limit=1, guest_limit=1)
    with client:
        client.cookies.set(settings.auth_cookie_name, "not-a-session-token")
        usage = client.get("/api/v1/usage")
        result = analyze(client)

    assert usage.status_code == 200
    assert usage.json()["scope"] == "guest"
    assert result.status_code == 200
