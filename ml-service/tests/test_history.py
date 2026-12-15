from __future__ import annotations

import sqlite3
from datetime import UTC, datetime, timedelta
from pathlib import Path

from fastapi.testclient import TestClient
from test_api import FakeRuntime, wav_payload

from app.main import create_app
from app.security import API_KEY_HEADER
from app.services.account_store import AccountStore
from app.services.analysis_history_store import AnalysisHistoryStore
from app.settings import Settings

PASSWORD = "correct horse battery staple"
ORIGIN = "http://localhost:3000"


def make_client(
    tmp_path: Path,
    *,
    api_key: str | None = None,
    history_store: AnalysisHistoryStore | None = None,
) -> tuple[TestClient, Settings]:
    settings = Settings(
        api_auth_token=api_key,
        account_database_path=tmp_path / "accounts.sqlite3",
        verification_database_path=tmp_path / "verifications.sqlite3",
        speaker_profile_database_path=tmp_path / "speaker-profiles.sqlite3",
        auth_cookie_secure=False,
    )
    account_store = AccountStore(settings.account_database_path, settings.auth_session_ttl_seconds)
    return (
        TestClient(
            create_app(
                settings,
                FakeRuntime(),
                account_store=account_store,
                analysis_history_store=history_store,
            )
        ),
        settings,
    )


def register(client: TestClient, email: str) -> dict:
    response = client.post(
        "/api/v1/auth/register",
        json={"email": email, "password": PASSWORD},
        headers={"Origin": ORIGIN},
    )
    assert response.status_code == 201
    return response.json()


def analyze(client: TestClient) -> dict:
    response = client.post(
        "/api/v1/analyze", files={"file": ("sample.wav", wav_payload(), "audio/wav")}
    )
    assert response.status_code == 200
    return response.json()


def test_authenticated_analysis_is_saved_and_detail_returns_complete_snapshot(tmp_path: Path) -> None:
    client, _ = make_client(tmp_path)
    with client:
        register(client, "owner@example.com")
        analysis = analyze(client)
        listing = client.get("/api/v1/history")
        detail = client.get(f"/api/v1/history/{analysis['analysis_id']}")

    assert listing.status_code == 200
    body = listing.json()
    assert body["total"] == 1
    assert body["items"][0]["analysis_id"] == analysis["analysis_id"]
    assert body["items"][0]["status"] == analysis["status"]
    assert body["items"][0]["risk_level"] == analysis["risk_level"]
    assert body["items"][0]["raw_spoof_score"] == analysis["antispoof_score"]
    assert detail.status_code == 200
    assert detail.json()["response"] == analysis
    assert detail.json()["created_at"].endswith("Z") or "+00:00" in detail.json()["created_at"]


def test_history_is_account_scoped_and_requires_authentication(tmp_path: Path) -> None:
    client, _ = make_client(tmp_path)
    with client:
        register(client, "first@example.com")
        first_analysis = analyze(client)
        client.cookies.clear()
        register(client, "second@example.com")
        second_listing = client.get("/api/v1/history")
        forbidden_detail = client.get(f"/api/v1/history/{first_analysis['analysis_id']}")
        client.cookies.clear()
        unauthenticated_listing = client.get("/api/v1/history")
        unauthenticated_detail = client.get(f"/api/v1/history/{first_analysis['analysis_id']}")

    assert second_listing.status_code == 200
    assert second_listing.json()["items"] == []
    assert forbidden_detail.status_code == 404
    assert unauthenticated_listing.status_code == 401
    assert unauthenticated_detail.status_code == 401


def test_guest_analysis_is_not_saved_or_assigned_after_registration(tmp_path: Path) -> None:
    client, settings = make_client(tmp_path)
    with client:
        analyze(client)
        AnalysisHistoryStore(settings.account_database_path)
        with sqlite3.connect(settings.account_database_path) as connection:
            assert connection.execute("SELECT COUNT(*) FROM analysis_history").fetchone()[0] == 0
        register(client, "new-account@example.com")
        listing = client.get("/api/v1/history")

    assert listing.status_code == 200
    assert listing.json()["total"] == 0


def test_history_survives_store_recreation_and_never_contains_audio_bytes(tmp_path: Path) -> None:
    client, settings = make_client(tmp_path)
    payload = wav_payload()
    with client:
        register(client, "durable@example.com")
        response = client.post("/api/v1/analyze", files={"file": ("sample.wav", payload, "audio/wav")})
        assert response.status_code == 200
        analysis_id = response.json()["analysis_id"]

    recreated = AnalysisHistoryStore(settings.account_database_path)
    account = AccountStore(settings.account_database_path, settings.auth_session_ttl_seconds).authenticate(
        "durable@example.com", PASSWORD
    )
    assert account is not None
    record = recreated.get_for_account(account.account_id, analysis_id)
    assert record is not None
    assert record.response.analysis_id == analysis_id
    with sqlite3.connect(settings.account_database_path) as connection:
        stored_snapshot = connection.execute(
            "SELECT response_json FROM analysis_history WHERE analysis_id = ?", (analysis_id,)
        ).fetchone()[0]
        columns = {row[1]: row[2] for row in connection.execute("PRAGMA table_info(analysis_history)")}
    assert payload not in stored_snapshot.encode("utf-8")
    assert not {"audio", "audio_bytes", "payload", "file_bytes"} & set(columns)
    assert all(column_type.upper() != "BLOB" for column_type in columns.values())


def test_history_pagination_is_newest_first_and_bounded(tmp_path: Path) -> None:
    now = [datetime(2026, 1, 1, tzinfo=UTC)]

    def clock() -> datetime:
        value = now[0]
        now[0] += timedelta(seconds=1)
        return value

    database_path = tmp_path / "accounts.sqlite3"
    history_store = AnalysisHistoryStore(database_path, clock=clock)
    client, _ = make_client(tmp_path, history_store=history_store)
    with client:
        register(client, "pages@example.com")
        analyses = [analyze(client) for _ in range(3)]
        first_page = client.get("/api/v1/history?page=1&page_size=2")
        second_page = client.get("/api/v1/history?page=2&page_size=2")
        oversized_page = client.get("/api/v1/history?page_size=101")

    assert first_page.status_code == 200
    assert first_page.json()["total"] == 3
    assert [item["analysis_id"] for item in first_page.json()["items"]] == [
        analyses[2]["analysis_id"],
        analyses[1]["analysis_id"],
    ]
    assert [item["analysis_id"] for item in second_page.json()["items"]] == [analyses[0]["analysis_id"]]
    assert oversized_page.status_code == 422


def test_history_honors_configured_api_key(tmp_path: Path) -> None:
    client, _ = make_client(tmp_path, api_key="history-key")
    with client:
        register(client, "key@example.com")
        missing = client.get("/api/v1/history")
        valid = client.get("/api/v1/history", headers={API_KEY_HEADER: "history-key"})

    assert missing.status_code == 401
    assert valid.status_code == 200
