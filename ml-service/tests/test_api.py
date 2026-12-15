import logging
from io import BytesIO
from time import sleep
from typing import ClassVar

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

from app.inference.antispoof import AASISTL
from app.main import create_app
from app.schemas.analysis import AntiSpoofOutput, VADModelInfo, VADSegment
from app.security import API_KEY_HEADER
from app.settings import Settings
from app.utils.logging import SAFE_IDENTIFIER_PATTERN, safe_request_id


class FakeVAD:
    metadata = VADModelInfo(model_id="test-vad", model_version="1", execution_device="cpu")

    def detect(self, waveform: np.ndarray, sample_rate: int) -> list[VADSegment]:
        return [VADSegment(start_seconds=0, end_seconds=waveform.size / sample_rate)]


class FakeRuntime:
    ready = True
    error = None
    manifest_version = "test-manifest"
    model_version = "test-version"
    execution_device = "cpu"
    diagnostic = None
    vad = FakeVAD()
    status: ClassVar[dict[str, str | bool | None]] = {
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
            model_id="test-aasist", model_version="test-version",
            model_sha256="afd7146dbec5b89f96e7a473d646af2e247ced2a0b51af8606ddfc1a3b342845",
            execution_device="cpu",
            score_direction="class 0 = spoof", raw_logits=[1.0, 0.0],
            spoof_probability=0.731059, bonafide_probability=0.268941, windows_analysed=1,
        )


class ScoredRuntime(FakeRuntime):
    def __init__(self, spoof_probability: float) -> None:
        self._spoof_probability = spoof_probability

    def predict(self, waveform: np.ndarray) -> AntiSpoofOutput:
        return super().predict(waveform).model_copy(
            update={
                "spoof_probability": self._spoof_probability,
                "bonafide_probability": 1 - self._spoof_probability,
            }
        )


def wav_payload(seconds: float = 5.0) -> bytes:
    samples = np.sin(
        np.linspace(0, seconds * 440 * 2 * np.pi, round(seconds * 16_000), dtype=np.float32)
    ) * 0.1
    stream = BytesIO()
    sf.write(stream, samples, 16_000, format="WAV")
    return stream.getvalue()


def client() -> TestClient:
    return TestClient(create_app(Settings(), FakeRuntime()))


@pytest.mark.parametrize("origin", ["http://localhost:3000", "http://127.0.0.1:3000"])
def test_cors_preflight_allows_local_prototype_origins(origin: str) -> None:
    with client() as api:
        response = api.options(
            "/api/v1/analyze",
            headers={
                "Origin": origin,
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "Content-Type, X-Session-ID",
            },
        )

    assert response.status_code == 200
    assert response.headers["access-control-allow-origin"] == origin
    assert "POST" in response.headers["access-control-allow-methods"]
    allowed_headers = response.headers["access-control-allow-headers"].lower()
    assert "x-session-id" in allowed_headers
    assert "x-voxguard-api-key" in allowed_headers


def test_cors_preflight_allows_speaker_deletion(tmp_path) -> None:
    settings = Settings(
        account_database_path=tmp_path / "accounts.sqlite3",
        verification_database_path=tmp_path / "verifications.sqlite3",
        speaker_profile_database_path=tmp_path / "speaker-profiles.sqlite3",
    )
    with TestClient(create_app(settings, FakeRuntime())) as api:
        response = api.options(
            "/api/v1/speakers/alice",
            headers={
                "Origin": "http://localhost:5173",
                "Access-Control-Request-Method": "DELETE",
            },
        )

    assert response.status_code == 200
    assert "DELETE" in response.headers["access-control-allow-methods"]


def test_cors_origins_include_both_local_frontend_ports() -> None:
    assert Settings().allow_origins == (
        "http://127.0.0.1:5173",
        "http://localhost:5173",
        "http://127.0.0.1:3000",
        "http://localhost:3000",
    )


def test_analyze_route_rate_limits_configured_clients() -> None:
    settings = Settings(
        analyze_rate_limit_per_window=1,
        api_rate_limit_window_seconds=60,
    )
    with TestClient(create_app(settings, FakeRuntime())) as api:
        first = api.post(
            "/api/v1/analyze",
            files={"file": ("sample.wav", wav_payload(), "audio/wav")},
        )
        second = api.post(
            "/api/v1/analyze",
            files={"file": ("sample.wav", wav_payload(), "audio/wav")},
        )

    assert first.status_code == 200
    assert second.status_code == 429
    assert second.headers["retry-after"]


def test_protected_analyze_route_requires_configured_api_key() -> None:
    settings = Settings(api_auth_token="test-api-key")
    with TestClient(create_app(settings, FakeRuntime())) as api:
        public_health = api.get("/api/v1/health")
        missing = api.post(
            "/api/v1/analyze",
            files={"file": ("sample.wav", wav_payload(), "audio/wav")},
        )
        valid = api.post(
            "/api/v1/analyze",
            files={"file": ("sample.wav", wav_payload(), "audio/wav")},
            headers={API_KEY_HEADER: "test-api-key"},
        )

    assert public_health.status_code == 200
    assert missing.status_code == 401
    assert valid.status_code == 200


def test_health_and_ready_expose_model_status() -> None:
    with client() as api:
        health = api.get("/api/v1/health")
        ready = api.get("/api/v1/ready")
    assert health.status_code == 200
    assert health.json()["model_ready"] is True
    assert ready.status_code == 200


def test_readiness_exposes_only_safe_deployment_metadata() -> None:
    with client() as api:
        response = api.get("/api/v1/readiness")

    assert response.status_code == 200
    body = response.json()
    assert body["service_status"] == "READY"
    assert body["api_version"] == "v1"
    assert body["deployed_model_sha256"] == "afd7146dbec5b89f96e7a473d646af2e247ced2a0b51af8606ddfc1a3b342845"
    assert body["deployed_model_version"].startswith("sih26104/b0@")
    assert body["manifest_verified"] is True
    assert body["risk_policy_version"] == "sih26104-b0-dev-v1.0.0"
    assert body["minimum_voiced_samples"] == 24_000
    assert body["timestamp"]
    serialized = str(body).lower()
    for forbidden in ("token", "secret", "credential", "environment", "risk_policy_config_path"):
        assert forbidden not in serialized


def test_ready_is_503_when_models_are_not_loaded() -> None:
    runtime = FakeRuntime()
    runtime.ready = False
    runtime.status = {**runtime.status, "status": "setup_required", "model_ready": False}
    with TestClient(create_app(Settings(), runtime)) as api:
        response = api.get("/api/v1/ready")
    assert response.status_code == 503
    assert response.json()["model_ready"] is False


def test_analyze_returns_requested_summary_and_auditable_evidence() -> None:
    with client() as api:
        response = api.post(
            "/api/v1/analyze",
            files={"file": ("sample.wav", wav_payload(), "audio/wav")},
            headers={"X-Request-ID": "request-123", "X-Session-ID": "session-123"},
        )
    assert response.status_code == 200
    body = response.json()
    assert response.headers["x-request-id"] == "request-123"
    assert body["request_id"] == "request-123"
    assert body["session_id"] == "session-123"
    assert body["analysis_id"]
    assert body["antispoof_score"] == body["anti_spoof"]["spoof_probability"]
    assert body["risk_level"] == "LOW"
    assert body["risk_band"] == "LOW_RISK"
    assert body["risk_action"] == "ALLOW_CONTINUE"
    assert body["prevention_decision"] == "ALLOW"
    assert body["sensitive_action_allowed"] is True
    assert body["model_version"] == "test-version"
    assert body["risk"]["level"] == "LOW"
    assert body["risk"]["band"] == "LOW_RISK"
    assert body["recommended_action"].startswith("Allow or continue")
    assert body["evidence"]["model_evidence_available"] is True


@pytest.mark.parametrize(
    ("score", "risk_action", "prevention_decision", "sensitive_action_allowed"),
    [
        (0.99, "WARN_STEP_UP", "STEP_UP_REQUIRED", False),
        (0.999, "BLOCK_OR_REQUIRE_STRONG_VERIFICATION", "BLOCKED", False),
    ],
)
def test_prevention_contract_for_medium_and_high_scores(
    score: float, risk_action: str, prevention_decision: str, sensitive_action_allowed: bool
) -> None:
    with TestClient(create_app(Settings(), ScoredRuntime(score))) as api:
        response = api.post(
            "/api/v1/analyze",
            files={"file": ("sample.wav", wav_payload(), "audio/wav")},
        )
    body = response.json()
    assert body["risk_action"] == risk_action
    assert body["prevention_decision"] == prevention_decision
    assert body["sensitive_action_allowed"] is sensitive_action_allowed


def test_short_audio_keeps_t1p5_rejection_reasons_and_has_no_spoof_score() -> None:
    with client() as api:
        response = api.post(
            "/api/v1/analyze",
            files={"file": ("short.wav", wav_payload(1.0), "audio/wav")},
        )
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "INSUFFICIENT_EVIDENCE"
    assert body["anti_spoof"] is None
    assert body["antispoof_score"] is None
    assert "Provide at least 1.5 seconds" in " ".join(body["reasons"])
    assert body["risk_band"] == "INSUFFICIENT_EVIDENCE"
    assert body["risk_action"] == "REQUEST_NEW_SAMPLE"
    assert body["prevention_decision"] == "REQUEST_NEW_SAMPLE"
    assert body["sensitive_action_allowed"] is False


def test_model_mismatch_preserves_t1p5_acceptance_and_raw_score() -> None:
    class MismatchedRuntime(FakeRuntime):
        def predict(self, waveform: np.ndarray) -> AntiSpoofOutput:
            return super().predict(waveform).model_copy(
                update={"model_sha256": "814331d088032bb4c3fa61cc014789eadeed464209dd094ab3a2dd6ffbdce27a"}
            )

    with TestClient(create_app(Settings(), MismatchedRuntime())) as api:
        response = api.post(
            "/api/v1/analyze",
            files={"file": ("sample.wav", wav_payload(), "audio/wav")},
        )
    body = response.json()
    assert body["status"] == "SUFFICIENT_EVIDENCE"
    assert body["anti_spoof"]["spoof_probability"] == 0.731059
    assert body["antispoof_score"] == 0.731059
    assert body["risk_band"] == "INSUFFICIENT_EVIDENCE"
    assert body["risk_action"] == "POLICY_MODEL_MISMATCH"
    assert body["prevention_decision"] == "HOLD"
    assert body["sensitive_action_allowed"] is False
    assert "RISK_POLICY_MODEL_MISMATCH" in body["warnings"]


def test_decision_audit_event_contains_only_safe_metadata(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, logger="voxguard.api")
    with client() as api:
        response = api.post(
            "/api/v1/analyze",
            files={"file": ("audio-not-for-log.wav", wav_payload(), "audio/wav")},
            headers={"X-Request-ID": "audit-request", "X-Session-ID": "audit-session"},
        )
    event = next(record.getMessage() for record in caplog.records if "prevention_decision" in record.getMessage())
    assert response.status_code == 200
    for field in (
        "request_id=audit-request",
        "session_id=audit-session",
        "analysis_id=",
        "prevention_decision=ALLOW",
        "risk_band=LOW_RISK",
        "risk_action=ALLOW_CONTINUE",
        "policy_version=sih26104-b0-dev-v1.0.0",
        "model_sha256=afd7146dbec5b89f96e7a473d646af2e247ced2a0b51af8606ddfc1a3b342845",
        "result_status=SUFFICIENT_EVIDENCE",
    ):
        assert field in event
    assert "audio-not-for-log.wav" not in event
    assert "payload" not in event


def test_analyze_accepts_exactly_one_aasist_window_of_voiced_audio() -> None:
    settings = Settings()
    duration = AASISTL.window_samples / settings.canonical_sample_rate
    assert settings.min_voiced_duration_seconds == (
        AASISTL.minimum_voiced_samples / settings.canonical_sample_rate
    )
    with TestClient(create_app(settings, FakeRuntime())) as api:
        response = api.post(
            "/api/v1/analyze",
            files={"file": ("one-window.wav", wav_payload(duration), "audio/wav")},
        )
    assert response.status_code == 200
    assert response.json()["quality"]["voiced_duration_seconds"] == duration
    assert response.json()["status"] == "SUFFICIENT_EVIDENCE"


def test_request_id_accepts_safe_client_identifier() -> None:
    assert safe_request_id("request-123_ABC") == "request-123_ABC"


@pytest.mark.parametrize(
    "candidate",
    [None, "", "a" * 65, "request\\r\\ninjected", "request id", "request!"],
)
def test_request_id_replaces_missing_or_unsafe_client_identifier(candidate: str | None) -> None:
    request_id = safe_request_id(candidate)
    assert SAFE_IDENTIFIER_PATTERN.fullmatch(request_id)
    assert request_id != candidate


def test_invalid_audio_returns_safe_error_with_request_id() -> None:
    with client() as api:
        response = api.post(
            "/api/v1/analyze",
            files={"file": ("not-audio.wav", b"not audio", "audio/wav")},
        )
    assert response.status_code == 422
    assert response.json()["detail"] == "The audio could not be safely decoded."
    assert response.json()["request_id"] == response.headers["x-request-id"]


def test_device_selection_reports_cpu_when_cuda_is_disabled(monkeypatch) -> None:
    monkeypatch.setattr("torch.cuda.is_available", lambda: False)
    device, note = AASISTL._select_initial_device()
    assert str(device) == "cpu"
    assert note and "CPU fallback" in note


def test_device_selection_prefers_rtx_5050_when_present(monkeypatch) -> None:
    monkeypatch.setattr("torch.cuda.is_available", lambda: True)
    monkeypatch.setattr("torch.cuda.device_count", lambda: 2)
    monkeypatch.setattr("torch.cuda.get_device_name", lambda index: "Other GPU" if index == 0 else "NVIDIA RTX 5050")
    device, note = AASISTL._select_initial_device()
    assert str(device) == "cuda:1"
    assert note is None


def test_inference_timeout_returns_gateway_timeout() -> None:
    class SlowRuntime(FakeRuntime):
        def predict(self, audio: np.ndarray) -> AntiSpoofOutput:
            sleep(0.03)
            return super().predict(audio)

    settings = Settings(inference_timeout_seconds=0.001)
    with TestClient(create_app(settings, SlowRuntime())) as api:
        response = api.post(
            "/api/v1/analyze", files={"file": ("sample.wav", wav_payload(), "audio/wav")}
        )
    assert response.status_code == 504
    assert response.json()["error"]["code"] == "HTTP_504"
