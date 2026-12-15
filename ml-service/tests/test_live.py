from __future__ import annotations

import base64
import logging
from datetime import UTC, datetime, timedelta
from typing import ClassVar

import pytest
from fastapi.testclient import TestClient

from app.api.routes.live import LIVE_INFERENCE_DISABLED_MESSAGE, build_live_router
from app.main import create_app
from app.schemas.analysis import AntiSpoofOutput, VADSegment
from app.schemas.live import LiveChunkMessage, LiveSessionState
from app.security import API_KEY_HEADER
from app.services.live import (
    DisabledLiveInferenceProvider,
    LiveBackpressureError,
    LiveChunkOrderingError,
    LiveChunkValidationError,
    LiveProviderResult,
    LiveSessionService,
    LiveVoiceEvidence,
    MockLiveInferenceProvider,
)
from app.services.live_b0 import ProductionB0LiveProvider, build_live_inference_provider
from app.settings import Settings

MODEL_SHA = "afd7146dbec5b89f96e7a473d646af2e247ced2a0b51af8606ddfc1a3b342845"
MODEL_VERSION = f"sih26104/b0@{MODEL_SHA}"


class DummyRuntime:
    ready = True
    manifest_version = "test-manifest"
    status: ClassVar[dict[str, object]] = {
        "status": "ready",
        "model_ready": True,
        "model_name": "test-aasist",
        "model_version": MODEL_VERSION,
        "execution_device": "cpu",
        "detail": None,
    }

    def warmup(self) -> None:
        pass


class ProductionVADFake:
    def detect(self, waveform, sample_rate: int) -> list[VADSegment]:
        return [VADSegment(start_seconds=0, end_seconds=waveform.size / sample_rate)]


class ProductionRuntimeFake:
    ready = True
    vad = ProductionVADFake()

    def __init__(self) -> None:
        self.predicted_voiced_samples = 0

    def predict(self, voiced_audio) -> AntiSpoofOutput:
        self.predicted_voiced_samples = voiced_audio.size
        return AntiSpoofOutput(
            model_id="clovaai/aasist:AASIST-L",
            model_version=MODEL_VERSION,
            model_sha256=MODEL_SHA,
            execution_device="cpu",
            score_direction="class 0 = spoof",
            raw_logits=[0.853058, 0.146942],
            spoof_probability=0.853058,
            bonafide_probability=0.146942,
            windows_analysed=1,
        )


def provider() -> MockLiveInferenceProvider:
    return MockLiveInferenceProvider(model_version=MODEL_VERSION, model_sha256=MODEL_SHA)


def chunk(
    *,
    index: int = 0,
    samples: int = 24_000,
    voiced_samples: int | None = None,
    score: float | None = None,
) -> LiveChunkMessage:
    return LiveChunkMessage(
        chunk_index=index,
        audio_base64=base64.b64encode(b"\x00\x00" * samples).decode("ascii"),
        sample_rate=16_000,
        channels=1,
        declared_voiced_samples=samples if voiced_samples is None else voiced_samples,
        mock_spoof_probability=score,
    )


def connected_service() -> tuple[LiveSessionService, str]:
    service = LiveSessionService(Settings(), provider=provider())
    session = service.start("call-123")
    service.connect(session.session_id)
    return service, session.session_id


def test_real_b0_live_provider_is_disabled_by_default() -> None:
    settings = Settings()
    assert settings.live_inference_enabled is False
    assert isinstance(build_live_inference_provider(settings, DummyRuntime()), DisabledLiveInferenceProvider)


def test_real_b0_live_provider_enablement_reuses_runtime_and_ignores_mock_metadata() -> None:
    settings = Settings(live_inference_enabled=True)
    runtime = ProductionRuntimeFake()
    provider = build_live_inference_provider(settings, runtime)
    assert isinstance(provider, ProductionB0LiveProvider)

    service = LiveSessionService(settings, provider=provider)
    session = service.start("call-123")
    service.connect(session.session_id)
    update = service.accept_chunk(session.session_id, chunk(voiced_samples=0))

    assert update.spoof_probability == 0.853058
    assert update.model_sha256 == MODEL_SHA
    assert runtime.predicted_voiced_samples == 24_000


def test_live_session_start_and_insufficient_evidence() -> None:
    service, session_id = connected_service()
    response = service.accept_chunk(session_id, chunk(samples=23_999))

    assert response.session_id == session_id
    assert response.state is LiveSessionState.INSUFFICIENT_EVIDENCE
    assert response.last_analysis_at is None


def test_live_rejects_duplicate_connection_as_backpressure() -> None:
    service = LiveSessionService(Settings(), provider=provider())
    session = service.start("call-123")
    service.connect(session.session_id)

    with pytest.raises(LiveBackpressureError):
        service.connect(session.session_id)


def test_live_rejects_duplicate_chunk_index() -> None:
    service, session_id = connected_service()

    first = chunk(index=0, score=0.90)
    service.accept_chunk(session_id, first)

    with pytest.raises(LiveChunkOrderingError):
        service.accept_chunk(session_id, chunk(index=0, score=0.95))


def test_live_rejects_out_of_order_chunk_index() -> None:
    service, session_id = connected_service()

    service.accept_chunk(session_id, chunk(index=0, score=0.90))
    service.accept_chunk(session_id, chunk(index=2, score=0.95))

    with pytest.raises(LiveChunkOrderingError):
        service.accept_chunk(session_id, chunk(index=1, score=0.99))


def test_mock_live_window_preserves_frozen_policy_mapping() -> None:
    service, session_id = connected_service()
    update = service.accept_chunk(session_id, chunk(score=0.853058))

    assert update.session_id == session_id
    assert update.window_index == 1
    assert update.voiced_duration == 1.5
    assert update.spoof_probability == 0.853058
    assert update.risk_band == "LOW_RISK"
    assert update.risk_action == "ALLOW_CONTINUE"
    assert update.prevention_decision == "ALLOW"
    assert update.model_version == MODEL_VERSION
    assert update.model_sha256 == MODEL_SHA
    assert service.get(session_id).state is LiveSessionState.LOW_RISK


def test_live_temporal_smoothing_uses_rolling_voiced_update_cadence() -> None:
    service, session_id = connected_service()
    first = service.accept_chunk(session_id, chunk(score=0.90))
    second = service.accept_chunk(session_id, chunk(index=1, samples=8_000, score=0.99))

    assert first.smoothed_spoof_probability == 0.90
    assert second.window_index == 2
    assert second.spoof_probability == 0.99
    assert second.smoothed_spoof_probability == pytest.approx(0.954)


def test_live_rejects_malformed_or_oversized_chunks() -> None:
    service, session_id = connected_service()
    malformed = LiveChunkMessage(
        chunk_index=0,
        audio_base64="not base64!",
        sample_rate=16_000,
        channels=1,
    )
    with pytest.raises(LiveChunkValidationError):
        service.accept_chunk(session_id, malformed)

    oversized = chunk(samples=Settings().live_max_chunk_bytes // 2 + 1)
    with pytest.raises(LiveChunkValidationError):
        service.accept_chunk(session_id, oversized)


def test_live_session_disconnect_cleanup_and_expiration() -> None:
    now = datetime(2026, 1, 1, tzinfo=UTC)
    current = [now]
    service = LiveSessionService(Settings(), provider=provider(), clock=lambda: current[0])
    session = service.start("call-123")
    service.connect(session.session_id)
    service.disconnect(session.session_id)
    assert service.get(session.session_id).state is LiveSessionState.STOPPED

    second = service.start("call-456")
    current[0] += timedelta(seconds=Settings().live_session_max_duration_seconds + 1)
    assert service.get(second.session_id).state is LiveSessionState.STOPPED


def test_live_model_identity_mismatch_remains_fail_closed() -> None:
    mismatch = MockLiveInferenceProvider(
        model_version=MODEL_VERSION,
        model_sha256="814331d088032bb4c3fa61cc014789eadeed464209dd094ab3a2dd6ffbdce27a",
    )
    service = LiveSessionService(Settings(), provider=mismatch)
    session = service.start("call-123")
    service.connect(session.session_id)
    update = service.accept_chunk(session.session_id, chunk(score=0.99))

    assert update.risk_action == "POLICY_MODEL_MISMATCH"
    assert update.prevention_decision == "HOLD"


def test_live_provider_failure_fails_safe_without_exposing_payload() -> None:
    class FailingProvider:
        def rolling_evidence(self, rolling_pcm: bytes, payload: bytes, message: LiveChunkMessage):
            return LiveVoiceEvidence(voiced_samples=len(rolling_pcm) // 2, new_voiced_samples=len(payload) // 2, eligible=True)

        def score(self, rolling_pcm: bytes, message: LiveChunkMessage, evidence) -> LiveProviderResult:
            raise RuntimeError("provider failure")

    service = LiveSessionService(Settings(), provider=FailingProvider())
    session = service.start("call-123")
    service.connect(session.session_id)
    result = service.accept_chunk(session.session_id, chunk())

    assert result.state is LiveSessionState.ERROR


def test_live_audit_log_never_contains_chunk_payload(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, logger="voxguard.api")
    service, session_id = connected_service()
    message = chunk(score=0.853058)
    service.accept_chunk(session_id, message)

    event = next(record.getMessage() for record in caplog.records if "live_analysis" in record.getMessage())
    assert message.audio_base64 not in event
    assert "filename" not in event
    assert "transcript" not in event


def test_live_websocket_rejects_duplicate_chunk_index() -> None:
    settings = Settings(live_inference_enabled=True)
    with TestClient(create_app(settings, DummyRuntime(), live_inference_provider=provider())) as api:
        start = api.post("/api/v1/live/start", json={"call_id": "call-ordering"})
        assert start.status_code == 201
        session_id = start.json()["session_id"]

        with api.websocket_connect(f"/api/v1/live/{session_id}") as websocket:
            assert websocket.receive_json()["type"] == "session"

            websocket.send_json(chunk(index=0, score=0.90).model_dump())
            assert websocket.receive_json()["type"] == "analysis"

            websocket.send_json(chunk(index=0, score=0.95).model_dump())
            event = websocket.receive_json()

            assert event["type"] == "error"
            assert event["code"] == "CHUNK_OUT_OF_ORDER"


def test_live_start_route_rate_limits_configured_clients() -> None:
    settings = Settings(
        live_inference_enabled=True,
        live_rate_limit_per_window=1,
        api_rate_limit_window_seconds=60,
    )
    with TestClient(
        create_app(settings, DummyRuntime(), live_inference_provider=provider())
    ) as api:
        first = api.post(
            "/api/v1/live/start",
            json={"call_id": "rate-one"},
        )
        second = api.post(
            "/api/v1/live/start",
            json={"call_id": "rate-two"},
        )

    assert first.status_code == 201
    assert second.status_code == 429
    assert second.headers["retry-after"]


def test_live_routes_require_configured_api_key() -> None:
    settings = Settings(api_auth_token="test-api-key", live_inference_enabled=True)

    with TestClient(
        create_app(settings, DummyRuntime(), live_inference_provider=provider())
    ) as api:
        missing_start = api.post(
            "/api/v1/live/start",
            json={"call_id": "auth-live"},
        )
        assert missing_start.status_code == 401

        started = api.post(
            "/api/v1/live/start",
            json={"call_id": "auth-live"},
            headers={API_KEY_HEADER: "test-api-key"},
        )
        assert started.status_code == 201
        session_id = started.json()["session_id"]

        with pytest.raises(Exception) as closed, api.websocket_connect(
            f"/api/v1/live/{session_id}"
        ) as websocket:
            websocket.receive_json()

        assert getattr(closed.value, "code", None) == 1008


def test_live_websocket_contract_accepts_valid_mock_chunk_and_stops() -> None:
    settings = Settings(live_inference_enabled=True)
    with TestClient(create_app(settings, DummyRuntime(), live_inference_provider=provider())) as api:
        start = api.post("/api/v1/live/start", json={"call_id": "call-123"})
        assert start.status_code == 201
        session_id = start.json()["session_id"]
        with api.websocket_connect(f"/api/v1/live/{session_id}") as websocket:
            assert websocket.receive_json()["type"] == "session"
            websocket.send_json(chunk(score=0.853058).model_dump())
            event = websocket.receive_json()
            assert event["type"] == "analysis"
            assert event["analysis"]["risk_action"] == "ALLOW_CONTINUE"
        stop = api.post("/api/v1/live/stop", json={"session_id": session_id})
    assert stop.status_code == 200
    assert stop.json()["state"] == "STOPPED"


def test_disabled_live_start_and_stop_do_not_call_or_mutate_service() -> None:
    class FailingLiveService:
        def start(self, call_id: str):
            raise AssertionError("disabled live start must not call the service")

        def stop(self, session_id: str):
            raise AssertionError("disabled live stop must not call the service")

    from fastapi import FastAPI

    application = FastAPI()
    application.include_router(
        build_live_router(FailingLiveService(), live_inference_enabled=False)
    )

    with TestClient(application) as api:
        start = api.post("/api/v1/live/start", json={"call_id": "disabled"})
        stop = api.post("/api/v1/live/stop", json={"session_id": "missing"})

    assert start.status_code == 503
    assert start.json()["detail"] == LIVE_INFERENCE_DISABLED_MESSAGE
    assert stop.status_code == 503
    assert stop.json()["detail"] == LIVE_INFERENCE_DISABLED_MESSAGE


def test_disabled_live_websocket_is_rejected_before_acceptance() -> None:
    class FailingLiveService:
        def connect(self, session_id: str):
            raise AssertionError("disabled live websocket must not call the service")

    from fastapi import FastAPI

    application = FastAPI()
    application.include_router(
        build_live_router(FailingLiveService(), live_inference_enabled=False)
    )

    with (
        TestClient(application) as api,
        pytest.raises(Exception) as rejected,
        api.websocket_connect("/api/v1/live/disabled"),
    ):
        pass

    assert rejected.value.status_code == 503
    assert rejected.value.json()["detail"] == LIVE_INFERENCE_DISABLED_MESSAGE
