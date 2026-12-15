from __future__ import annotations

import io

import numpy as np
import soundfile as sf
from fastapi.testclient import TestClient

from app.main import create_app


class _FakeRuntime:
    def warmup(self):
        pass

    def shutdown(self):
        pass
from app.schemas.speaker import SpeakerVerificationResponse
from app.services.speaker_profiles_sqlite import SpeakerProfileStore
from app.services.speaker_verification import (
    SpeakerProfile,
    SpeakerVerificationResult,
)
from app.settings import Settings

MODEL_SHA = "D71B85D9B48058EF68004F04F1B78ACEBEFB9DFCF542E19B976A12A5AD1F10B0"
API_KEY = "test-api-key"


class FakeSpeakerVerifier:
    model_sha256 = MODEL_SHA
    threshold = 0.509819

    def enroll_from_waveforms(self, speaker_id, waveforms):
        assert len(waveforms) >= 3

        embedding = np.ones(192, dtype=np.float32)
        embedding /= np.linalg.norm(embedding)

        return SpeakerProfile(
            speaker_id=speaker_id,
            embedding=embedding,
            enrollment_utterances=len(waveforms),
        )

    def verify(self, profile, waveform, sample_rate):
        assert waveform.ndim == 2
        assert waveform.shape[0] == 1
        assert sample_rate == 16000

        return SpeakerVerificationResult(
            speaker_id=profile.speaker_id,
            similarity=0.812345,
            threshold=self.threshold,
            matched=True,
            model_sha256=self.model_sha256,
            execution_provider="CPUExecutionProvider",
        )


def wav_bytes(seconds=2.0):
    samples = np.zeros(int(16000 * seconds), dtype=np.float32)
    buffer = io.BytesIO()
    sf.write(buffer, samples, 16000, format="WAV")
    return buffer.getvalue()


def make_app(tmp_path, *, rate_limit=30):
    settings = Settings(
        api_auth_token=API_KEY,
        account_database_path=tmp_path / "accounts.sqlite3",
        speaker_profile_database_path=tmp_path / "speaker_profiles.sqlite3",
        speaker_verification_rate_limit_per_window=rate_limit,
        auth_cookie_secure=False,
    )

    return create_app(
        settings=settings,
        runtime=_FakeRuntime(),
        live_inference_provider=object(),
        speaker_verification_service=FakeSpeakerVerifier(),
        speaker_profile_store=SpeakerProfileStore(
            settings.speaker_profile_database_path
        ),
    )


def enrollment_files():
    payload = wav_bytes()
    return [
        ("files", ("one.wav", payload, "audio/wav")),
        ("files", ("two.wav", payload, "audio/wav")),
        ("files", ("three.wav", payload, "audio/wav")),
    ]


def register(client, email="alice@example.com"):
    response = client.post(
        "/api/v1/auth/register",
        json={"email": email, "password": "correct horse battery staple"},
        headers={"Origin": "http://localhost:3000"},
    )
    assert response.status_code == 201
    return response.json()


def test_enrollment_requires_api_key(tmp_path):
    with TestClient(make_app(tmp_path)) as client:
        register(client)
        response = client.post(
            "/api/v1/speakers/alice/enroll",
            files=enrollment_files(),
        )

    assert response.status_code == 401
    assert response.json()["detail"] == "API authentication required."


def test_enrollment_rejects_wrong_file_count(tmp_path):
    payload = wav_bytes()

    files = [
        ("files", ("one.wav", payload, "audio/wav")),
    ]

    with TestClient(make_app(tmp_path)) as client:
        register(client)
        response = client.post(
            "/api/v1/speakers/alice/enroll",
            files=files,
            headers={"X-VoxGuard-API-Key": API_KEY},
        )

    assert response.status_code == 422


def test_enrollment_and_verify_persist_profile(tmp_path):
    with TestClient(make_app(tmp_path)) as client:
        register(client)
        enroll = client.post(
            "/api/v1/speakers/alice/enroll",
            files=enrollment_files(),
            headers={"X-VoxGuard-API-Key": API_KEY},
        )

        assert enroll.status_code == 200
        enrollment_body = enroll.json()

        assert enrollment_body["speaker_id"] == "alice"
        assert enrollment_body["enrollment_utterances"] == 3
        assert enrollment_body["model_sha256"].lower() == MODEL_SHA.lower()
        assert "embedding" not in enrollment_body
        assert "audio" not in enrollment_body

        verify = client.post(
            "/api/v1/speakers/alice/verify",
            files={
                "file": (
                    "query.wav",
                    wav_bytes(),
                    "audio/wav",
                )
            },
            headers={"X-VoxGuard-API-Key": API_KEY},
        )

        assert verify.status_code == 200

        body = SpeakerVerificationResponse.model_validate(
            verify.json()
        )

        assert body.speaker_id == "alice"
        assert body.matched is True
        assert body.similarity == 0.812345
        assert body.threshold == 0.509819
        assert body.enrollment_utterances == 3
        assert body.model_sha256.lower() == MODEL_SHA.lower()


def test_verify_unknown_speaker_returns_404(tmp_path):
    with TestClient(make_app(tmp_path)) as client:
        register(client)
        response = client.post(
            "/api/v1/speakers/unknown/verify",
            files={
                "file": (
                    "query.wav",
                    wav_bytes(),
                    "audio/wav",
                )
            },
            headers={"X-VoxGuard-API-Key": API_KEY},
        )

    assert response.status_code == 404


def test_enrollment_rejects_unsupported_extension(tmp_path):
    payload = wav_bytes()

    files = [
        ("files", ("one.txt", payload, "text/plain")),
        ("files", ("two.wav", payload, "audio/wav")),
        ("files", ("three.wav", payload, "audio/wav")),
    ]

    with TestClient(make_app(tmp_path)) as client:
        register(client)
        response = client.post(
            "/api/v1/speakers/alice/enroll",
            files=files,
            headers={"X-VoxGuard-API-Key": API_KEY},
        )

    assert response.status_code == 415


def test_speaker_rate_limit_is_enforced(tmp_path):
    with TestClient(make_app(tmp_path, rate_limit=1)) as client:
        register(client)
        first = client.post(
            "/api/v1/speakers/alice/enroll",
            files=enrollment_files(),
            headers={"X-VoxGuard-API-Key": API_KEY},
        )

        second = client.post(
            "/api/v1/speakers/alice/enroll",
            files=enrollment_files(),
            headers={"X-VoxGuard-API-Key": API_KEY},
        )

    assert first.status_code == 200
    assert second.status_code == 429
    assert second.headers["Retry-After"]
    assert second.headers["X-RateLimit-Limit"] == "1"


def test_enrollment_requires_authenticated_account(tmp_path):
    with TestClient(make_app(tmp_path)) as client:
        response = client.post(
            "/api/v1/speakers/alice/enroll",
            files=enrollment_files(),
            headers={"X-VoxGuard-API-Key": API_KEY},
        )

    assert response.status_code == 401
    assert response.json()["detail"] == "Authentication required."


def test_verification_requires_authenticated_account(tmp_path):
    with TestClient(make_app(tmp_path)) as client:
        response = client.post(
            "/api/v1/speakers/alice/verify",
            files={"file": ("query.wav", wav_bytes(), "audio/wav")},
            headers={"X-VoxGuard-API-Key": API_KEY},
        )

    assert response.status_code == 401
    assert response.json()["detail"] == "Authentication required."


def test_accounts_can_use_the_same_speaker_id_without_cross_account_access(tmp_path):
    with TestClient(make_app(tmp_path)) as client:
        account_a = register(client, "a@example.com")
        enrolled_a = client.post(
            "/api/v1/speakers/shared/enroll",
            files=enrollment_files(),
            headers={"X-VoxGuard-API-Key": API_KEY},
        )
        assert enrolled_a.status_code == 200
        assert enrolled_a.json()["enrollment_utterances"] == 3

        client.cookies.clear()
        account_b = register(client, "b@example.com")
        inaccessible = client.post(
            "/api/v1/speakers/shared/verify",
            files={"file": ("query.wav", wav_bytes(), "audio/wav")},
            headers={"X-VoxGuard-API-Key": API_KEY},
        )
        assert inaccessible.status_code == 404

        b_files = enrollment_files() + [("files", ("four.wav", wav_bytes(), "audio/wav"))]
        enrolled_b = client.post(
            "/api/v1/speakers/shared/enroll",
            files=b_files,
            headers={"X-VoxGuard-API-Key": API_KEY},
        )
        assert enrolled_b.status_code == 200
        assert enrolled_b.json()["enrollment_utterances"] == 4

        client.cookies.clear()
        login_a = client.post(
            "/api/v1/auth/login",
            json={"email": "a@example.com", "password": "correct horse battery staple"},
            headers={"Origin": "http://localhost:3000"},
        )
        assert login_a.status_code == 200
        verified_a = client.post(
            "/api/v1/speakers/shared/verify",
            files={"file": ("query.wav", wav_bytes(), "audio/wav")},
            headers={"X-VoxGuard-API-Key": API_KEY},
        )

    assert account_a["account_id"] != account_b["account_id"]
    assert verified_a.status_code == 200
    assert verified_a.json()["enrollment_utterances"] == 3


def test_account_can_delete_its_own_speaker_profile(tmp_path):
    with TestClient(make_app(tmp_path)) as client:
        register(client)
        enrolled = client.post(
            "/api/v1/speakers/alice/enroll",
            files=enrollment_files(),
            headers={"X-VoxGuard-API-Key": API_KEY},
        )
        deleted = client.delete(
            "/api/v1/speakers/alice",
            headers={"X-VoxGuard-API-Key": API_KEY},
        )
        verified = client.post(
            "/api/v1/speakers/alice/verify",
            files={"file": ("query.wav", wav_bytes(), "audio/wav")},
            headers={"X-VoxGuard-API-Key": API_KEY},
        )

    assert enrolled.status_code == 200
    assert deleted.status_code == 204
    assert deleted.content == b""
    assert verified.status_code == 404


def test_delete_nonexistent_speaker_profile_returns_404(tmp_path):
    with TestClient(make_app(tmp_path)) as client:
        register(client)
        response = client.delete(
            "/api/v1/speakers/missing",
            headers={"X-VoxGuard-API-Key": API_KEY},
        )

    assert response.status_code == 404
    assert response.json()["detail"] == "Speaker profile was not found."


def test_account_cannot_delete_another_accounts_speaker_profile(tmp_path):
    with TestClient(make_app(tmp_path)) as client:
        register(client, "a@example.com")
        enrolled = client.post(
            "/api/v1/speakers/private/enroll",
            files=enrollment_files(),
            headers={"X-VoxGuard-API-Key": API_KEY},
        )
        assert enrolled.status_code == 200

        client.cookies.clear()
        register(client, "b@example.com")
        attempted_delete = client.delete(
            "/api/v1/speakers/private",
            headers={"X-VoxGuard-API-Key": API_KEY},
        )

        client.cookies.clear()
        login_a = client.post(
            "/api/v1/auth/login",
            json={"email": "a@example.com", "password": "correct horse battery staple"},
            headers={"Origin": "http://localhost:3000"},
        )
        assert login_a.status_code == 200
        still_exists = client.post(
            "/api/v1/speakers/private/verify",
            files={"file": ("query.wav", wav_bytes(), "audio/wav")},
            headers={"X-VoxGuard-API-Key": API_KEY},
        )

    assert attempted_delete.status_code == 404
    assert still_exists.status_code == 200


def test_delete_does_not_remove_unowned_legacy_profile(tmp_path):
    profile_store = SpeakerProfileStore(tmp_path / "speaker_profiles.sqlite3")
    profile_store.save(
        SpeakerProfile(
            speaker_id="legacy",
            embedding=np.ones(192, dtype=np.float32),
            enrollment_utterances=3,
        ),
        model_sha256=MODEL_SHA,
    )

    with TestClient(make_app(tmp_path)) as client:
        register(client)
        response = client.delete(
            "/api/v1/speakers/legacy",
            headers={"X-VoxGuard-API-Key": API_KEY},
        )

    assert response.status_code == 404
    assert profile_store.get("legacy") is not None


def test_delete_requires_api_key_and_authenticated_account(tmp_path):
    with TestClient(make_app(tmp_path)) as client:
        register(client)
        missing_api_key = client.delete("/api/v1/speakers/alice")
        client.cookies.clear()
        missing_session = client.delete(
            "/api/v1/speakers/alice",
            headers={"X-VoxGuard-API-Key": API_KEY},
        )

    assert missing_api_key.status_code == 401
    assert missing_api_key.json()["detail"] == "API authentication required."
    assert missing_session.status_code == 401
    assert missing_session.json()["detail"] == "Authentication required."


def test_delete_is_subject_to_speaker_rate_limit(tmp_path):
    with TestClient(make_app(tmp_path, rate_limit=1)) as client:
        register(client)
        first = client.delete(
            "/api/v1/speakers/missing",
            headers={"X-VoxGuard-API-Key": API_KEY},
        )
        second = client.delete(
            "/api/v1/speakers/missing",
            headers={"X-VoxGuard-API-Key": API_KEY},
        )

    assert first.status_code == 404
    assert second.status_code == 429
    assert second.headers["Retry-After"]
