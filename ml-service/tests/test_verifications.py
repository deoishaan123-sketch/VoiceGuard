from __future__ import annotations

import logging
from datetime import UTC, datetime, timedelta
from io import BytesIO

import numpy as np
import soundfile as sf
from fastapi.testclient import TestClient

from app.main import create_app
from app.schemas.analysis import AntiSpoofOutput, VADModelInfo, VADSegment
from app.services.verification import InMemoryDemoVerificationProvider, VerificationWorkflow
from app.settings import Settings


class FakeVAD:
    metadata = VADModelInfo(model_id="test-vad", model_version="1", execution_device="cpu")

    def detect(self, waveform: np.ndarray, sample_rate: int) -> list[VADSegment]:
        return [VADSegment(start_seconds=0, end_seconds=waveform.size / sample_rate)]


class ScoredRuntime:
    ready = True
    error = None
    manifest_version = "test-manifest"
    model_version = "test-version"
    execution_device = "cpu"
    diagnostic = None
    vad = FakeVAD()
    def __init__(self, spoof_probability: float) -> None:
        self._spoof_probability = spoof_probability
        self.status = {
            "status": "ready",
            "model_ready": True,
            "model_name": "test-aasist",
            "model_version": "test-version",
            "execution_device": "cpu",
            "detail": None,
        }

    def warmup(self) -> None:
        pass

    def predict(self, _: np.ndarray) -> AntiSpoofOutput:
        return AntiSpoofOutput(
            model_id="test-aasist",
            model_version="test-version",
            model_sha256="afd7146dbec5b89f96e7a473d646af2e247ced2a0b51af8606ddfc1a3b342845",
            execution_device="cpu",
            score_direction="class 0 = spoof",
            raw_logits=[1.0, 0.0],
            spoof_probability=self._spoof_probability,
            bonafide_probability=1 - self._spoof_probability,
            windows_analysed=1,
        )


class MutableClock:
    def __init__(self) -> None:
        self.now = datetime(2026, 9, 25, tzinfo=UTC)

    def __call__(self) -> datetime:
        return self.now


def wav_payload(seconds: float = 5.0) -> bytes:
    samples = np.sin(np.linspace(0, seconds * 440 * 2 * np.pi, round(seconds * 16_000), dtype=np.float32)) * 0.1
    stream = BytesIO()
    sf.write(stream, samples, 16_000, format="WAV")
    return stream.getvalue()


def client(score: float, workflow: VerificationWorkflow | None = None, **settings_values) -> TestClient:
    settings = Settings(**settings_values)
    return TestClient(create_app(settings, ScoredRuntime(score), workflow))


def analyze(api: TestClient) -> dict:
    response = api.post("/api/v1/analyze", files={"file": ("sample.wav", wav_payload(), "audio/wav")})
    assert response.status_code == 200
    return response.json()


def test_verification_routes_rate_limit_configured_clients() -> None:
    with client(
        0.99,
        verification_rate_limit_per_window=1,
        api_rate_limit_window_seconds=60,
    ) as api:
        result = analyze(api)
        first = api.post(
            "/api/v1/verifications",
            json={"analysis_id": result["analysis_id"]},
        )
        second = api.post(
            "/api/v1/verifications",
            json={"analysis_id": result["analysis_id"]},
        )

    assert first.status_code == 201
    assert second.status_code == 429
    assert second.headers["retry-after"]


def test_verification_routes_require_configured_api_key() -> None:
    with client(0.99, api_auth_token="test-api-key") as api:
        missing = api.post(
            "/api/v1/verifications",
            json={"analysis_id": "not-authorized"},
        )
    assert missing.status_code == 401


def test_allow_does_not_create_verification() -> None:
    with client(0.7) as api:
        result = analyze(api)
        created = api.post("/api/v1/verifications", json={"analysis_id": result["analysis_id"]})
    assert result["prevention_decision"] == "ALLOW"
    assert result["verification"] is None
    assert created.status_code == 409


def test_step_up_automatically_creates_pending_verification_without_changing_analysis_fields() -> None:
    with client(0.99) as api:
        result = analyze(api)
    verification = result["verification"]
    assert result["prevention_decision"] == "STEP_UP_REQUIRED"
    assert result["risk_action"] == "WARN_STEP_UP"
    assert result["sensitive_action_allowed"] is False
    assert verification["status"] == "PENDING"
    assert verification["provider"] == "local-demo-v1"
    assert verification["sensitive_action_allowed"] is False


def test_blocked_analysis_can_create_pending_verification_without_rewriting_block() -> None:
    with client(0.999) as api:
        result = analyze(api)
        created = api.post("/api/v1/verifications", json={"analysis_id": result["analysis_id"]})
        verification_id = created.json()["verification_id"]
        completed = api.post(f"/api/v1/verifications/{verification_id}/complete", json={"outcome": "PASSED"})
    assert result["prevention_decision"] == "BLOCKED"
    assert result["sensitive_action_allowed"] is False
    assert result["verification"] is None
    assert created.status_code == 201
    assert created.json()["status"] == "PENDING"
    assert completed.status_code == 200
    assert completed.json()["sensitive_action_allowed"] is True
    assert result["prevention_decision"] == "BLOCKED"
    assert result["sensitive_action_allowed"] is False


def test_pending_can_pass_and_original_prevention_decision_remains_unchanged() -> None:
    with client(0.99) as api:
        result = analyze(api)
        verification_id = result["verification"]["verification_id"]
        completed = api.post(f"/api/v1/verifications/{verification_id}/complete", json={"outcome": "PASSED"})
        original = api.get(f"/api/v1/verifications/{verification_id}")
    assert result["prevention_decision"] == "STEP_UP_REQUIRED"
    assert result["sensitive_action_allowed"] is False
    assert completed.status_code == 200
    assert completed.json()["status"] == "PASSED"
    assert completed.json()["sensitive_action_allowed"] is True
    assert original.json()["status"] == "PASSED"


def test_pending_can_fail_and_terminal_transition_is_rejected() -> None:
    with client(0.99) as api:
        verification_id = analyze(api)["verification"]["verification_id"]
        failed = api.post(f"/api/v1/verifications/{verification_id}/complete", json={"outcome": "FAILED"})
        rejected = api.post(f"/api/v1/verifications/{verification_id}/complete", json={"outcome": "PASSED"})
    assert failed.status_code == 200
    assert failed.json()["status"] == "FAILED"
    assert failed.json()["sensitive_action_allowed"] is False
    assert rejected.status_code == 409


def test_pending_becomes_expired_and_cannot_be_passed() -> None:
    clock = MutableClock()
    provider = InMemoryDemoVerificationProvider(ttl_seconds=1, clock=clock)
    workflow = VerificationWorkflow(ttl_seconds=1, provider=provider)
    with client(0.99, workflow, verification_ttl_seconds=1) as api:
        verification_id = analyze(api)["verification"]["verification_id"]
        clock.now += timedelta(seconds=1)
        expired = api.get(f"/api/v1/verifications/{verification_id}")
        rejected = api.post(f"/api/v1/verifications/{verification_id}/complete", json={"outcome": "PASSED"})
    assert expired.status_code == 200
    assert expired.json()["status"] == "EXPIRED"
    assert expired.json()["sensitive_action_allowed"] is False
    assert rejected.status_code == 409


def test_verification_audit_events_exclude_sensitive_values(caplog) -> None:
    caplog.set_level(logging.INFO, logger="voxguard.api")
    with client(0.99) as api:
        result = analyze(api)
        verification_id = result["verification"]["verification_id"]
        completed = api.post(f"/api/v1/verifications/{verification_id}/complete", json={"outcome": "PASSED"})
    assert completed.status_code == 200
    events = [record.getMessage() for record in caplog.records if "verification_" in record.getMessage()]
    assert any("verification_created" in event for event in events)
    assert any("verification_completed" in event for event in events)
    joined = "\n".join(events)
    for forbidden in ("sample.wav", "payload", "otp", "challenge", "transcript", "raw request"):
        assert forbidden not in joined.lower()


def test_external_callback_requires_authenticated_configured_seam() -> None:
    with client(0.99, external_verification_callback_token="test-callback-token") as api:
        verification_id = analyze(api)["verification"]["verification_id"]
        unauthenticated = api.post(
            f"/api/v1/verifications/{verification_id}/external-callback", json={"outcome": "PASSED"}
        )
        authenticated = api.post(
            f"/api/v1/verifications/{verification_id}/external-callback",
            json={"outcome": "PASSED"},
            headers={"X-VoxGuard-Verification-Callback-Token": "test-callback-token"},
        )
    assert unauthenticated.status_code == 401
    assert authenticated.status_code == 200
    assert authenticated.json()["status"] == "PASSED"


def test_external_callback_is_disabled_without_configured_secret() -> None:
    with client(0.99) as api:
        verification_id = analyze(api)["verification"]["verification_id"]
        disabled = api.post(
            f"/api/v1/verifications/{verification_id}/external-callback",
            json={"outcome": "PASSED"},
            headers={"X-VoxGuard-Verification-Callback-Token": "any-value"},
        )
    assert disabled.status_code == 503
