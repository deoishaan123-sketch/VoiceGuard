from io import BytesIO
from types import SimpleNamespace

import numpy as np
import soundfile as sf
from fastapi.testclient import TestClient

from app.main import create_app
from app.schemas.analysis import VADModelInfo, VADSegment
from app.services.replay_detection import ReplayDetectionStatus
from app.services.speaker_profiles_sqlite import SpeakerProfileStore
from app.services.speaker_verification import (
    SpeakerProfile,
    SpeakerVerificationResult,
)
from app.settings import Settings


class FakeVAD:
    metadata = VADModelInfo(model_id="test-vad", model_version="1", execution_device="cpu")

    def detect(self, waveform, sample_rate):
        return [VADSegment(start_seconds=0.0, end_seconds=waveform.size / sample_rate)]


class FakeRuntime:
    ready = True
    error = None
    manifest_version = "test-manifest"
    model_version = "test-version"
    execution_device = "cpu"
    diagnostic = None
    vad = FakeVAD()

    def warmup(self):
        pass

    def predict(self, waveform):
        from app.schemas.analysis import AntiSpoofOutput

        return AntiSpoofOutput(
            model_id="test-aasist",
            model_version="test-version",
            model_sha256="afd7146dbec5b89f96e7a473d646af2e247ced2a0b51af8606ddfc1a3b342845",
            execution_device="cpu",
            score_direction="class 0 = spoof",
            raw_logits=[0.0, 1.0],
            spoof_probability=0.1,
            bonafide_probability=0.9,
            windows_analysed=1,
        )


class FakeReplay:
    ready = True
    diagnostic = None

    def warmup(self):
        pass

    def detect(self, _):
        return SimpleNamespace(
            status=ReplayDetectionStatus.SUFFICIENT_EVIDENCE,
            replay_score=0.95,
        )


class FakeSpeakerVerifier:
    model_sha256 = "d71b85d9b48058ef68004f04f1b78acebefb9dfcf542e19b976a12a5ad1f10b0"
    threshold = 0.509819

    def verify(self, profile, waveform, sample_rate):
        return SpeakerVerificationResult(
            speaker_id=profile.speaker_id,
            similarity=0.8,
            threshold=self.threshold,
            matched=True,
            model_sha256=self.model_sha256,
            execution_provider="CPUExecutionProvider",
        )


def stereo_wav_payload() -> bytes:
    samples = np.zeros((220_500, 2), dtype=np.float32)
    t = np.linspace(0, 5, 220_500, endpoint=False, dtype=np.float32)
    samples[:, 0] = 0.1 * np.sin(2 * np.pi * 440 * t)
    samples[:, 1] = 0.1 * np.sin(2 * np.pi * 550 * t)

    stream = BytesIO()
    sf.write(stream, samples, 44_100, format="WAV")
    return stream.getvalue()


def test_fused_analyze_raises_allow_to_step_up_on_replay() -> None:
    with TestClient(
        create_app(
            Settings(),
            FakeRuntime(),
            replay_service=FakeReplay(),
        )
    ) as api:
        response = api.post(
            "/api/v1/fused-analyze",
            files={
                "file": (
                    "stereo.wav",
                    stereo_wav_payload(),
                    "audio/wav",
                )
            },
        )

    assert response.status_code == 200
    body = response.json()
    assert body["b0_prevention_decision"] == "ALLOW"
    assert body["fusion_decision"] == "STEP_UP_REQUIRED"
    assert body["sensitive_action_allowed"] is False
    assert body["evidence"]["replay_score"] == 0.95
    assert body["evidence"]["replay_available"] is True
    assert "REPLAY_SUSPECTED" in body["evidence"]["reasons"]

from datetime import UTC, datetime, timedelta

from app.schemas.verification import VerificationRecord, VerificationStatus


class FusionVerificationWorkflow:
    def record_analysis(self, context) -> None:
        pass

    def create_for_analysis(self, analysis_id, request_id):
        return None

    def create_for_fusion_step_up(self, analysis_id, fusion_policy_version, request_id):
        now = datetime.now(UTC)
        return VerificationRecord(
            verification_id="fusion-verification-001",
            analysis_id=analysis_id,
            session_id="fusion-test-session",
            requested_for_decision="STEP_UP_REQUIRED",
            status=VerificationStatus.PENDING,
            created_at=now,
            expires_at=now + timedelta(minutes=5),
            provider="local-demo-v1",
        )


def test_fused_analyze_creates_verification_when_fusion_escalates_allow() -> None:
    with TestClient(
        create_app(
            Settings(),
            FakeRuntime(),
            verification_workflow=FusionVerificationWorkflow(),
            replay_service=FakeReplay(),
        )
    ) as api:
        response = api.post(
            "/api/v1/fused-analyze",
            files={
                "file": (
                    "stereo.wav",
                    stereo_wav_payload(),
                    "audio/wav",
                )
            },
        )

    assert response.status_code == 200
    body = response.json()
    assert body["b0_prevention_decision"] == "ALLOW"
    assert body["fusion_decision"] == "STEP_UP_REQUIRED"
    assert body["sensitive_action_allowed"] is False
    assert body["verification"]["status"] == "PENDING"
    assert body["verification"]["requested_for_decision"] == "STEP_UP_REQUIRED"


def test_fused_analyze_without_independent_replay_keeps_verification_null() -> None:
    with TestClient(
        create_app(
            Settings(),
            FakeRuntime(),
        )
    ) as api:
        response = api.post(
            "/api/v1/fused-analyze",
            files={
                "file": (
                    "stereo.wav",
                    stereo_wav_payload(),
                    "audio/wav",
                )
            },
        )

    assert response.status_code == 200
    body = response.json()
    assert body["b0_prevention_decision"] == "ALLOW"
    assert body["fusion_decision"] == "ALLOW"
    assert body["sensitive_action_allowed"] is True
    assert body["verification"] is None


def test_fused_analysis_cannot_use_another_accounts_speaker_profile(tmp_path) -> None:
    settings = Settings(
        account_database_path=tmp_path / "accounts.sqlite3",
        speaker_profile_database_path=tmp_path / "speaker_profiles.sqlite3",
        auth_cookie_secure=False,
    )
    profile_store = SpeakerProfileStore(settings.speaker_profile_database_path)
    verifier = FakeSpeakerVerifier()
    app = create_app(
        settings,
        FakeRuntime(),
        speaker_verification_service=verifier,
        speaker_profile_store=profile_store,
    )
    embedding = np.ones(192, dtype=np.float32)
    embedding /= np.linalg.norm(embedding)

    with TestClient(app) as api:
        account_a = api.post(
            "/api/v1/auth/register",
            json={"email": "a@example.com", "password": "correct horse battery staple"},
            headers={"Origin": "http://localhost:3000"},
        )
        assert account_a.status_code == 201
        profile_store.save(
            SpeakerProfile("shared", embedding, 3),
            model_sha256=verifier.model_sha256,
            account_id=account_a.json()["account_id"],
        )
        api.cookies.clear()
        account_b = api.post(
            "/api/v1/auth/register",
            json={"email": "b@example.com", "password": "correct horse battery staple"},
            headers={"Origin": "http://localhost:3000"},
        )
        assert account_b.status_code == 201
        response = api.post(
            "/api/v1/fused-analyze?speaker_id=shared",
            files={"file": ("stereo.wav", stereo_wav_payload(), "audio/wav")},
        )

    assert response.status_code == 404
    assert response.json()["detail"] == "Speaker profile was not found."


def test_fused_analysis_with_speaker_requires_authenticated_account(tmp_path) -> None:
    settings = Settings(
        account_database_path=tmp_path / "accounts.sqlite3",
        speaker_profile_database_path=tmp_path / "speaker_profiles.sqlite3",
        auth_cookie_secure=False,
    )
    app = create_app(
        settings,
        FakeRuntime(),
        speaker_verification_service=FakeSpeakerVerifier(),
        speaker_profile_store=SpeakerProfileStore(settings.speaker_profile_database_path),
    )

    with TestClient(app) as api:
        response = api.post(
            "/api/v1/fused-analyze?speaker_id=shared",
            files={"file": ("stereo.wav", stereo_wav_payload(), "audio/wav")},
        )

    assert response.status_code == 401
    assert response.json()["detail"] == "Authentication required."
