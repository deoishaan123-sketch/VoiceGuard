"""Mock-only live-call session orchestration; no continuous inference is started here."""

from __future__ import annotations

import base64
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from threading import Lock
from typing import Protocol
from uuid import uuid4

from app.schemas.analysis import AntiSpoofOutput, RiskBand
from app.schemas.live import LiveAnalysisUpdate, LiveChunkMessage, LiveSessionResponse, LiveSessionState
from app.services.risk_policy import (
    RiskPolicyConfig,
    apply_sih26104_policy,
    load_risk_policy,
    prevention_contract_for_action,
)
from app.settings import Settings
from app.utils.logging import log_live_session_event


class LiveSessionNotFoundError(LookupError):
    pass


class LiveSessionStateError(RuntimeError):
    pass


class LiveChunkValidationError(ValueError):
    pass


class LiveBackpressureError(RuntimeError):
    pass


class LiveInferenceUnavailableError(RuntimeError):
    pass


@dataclass(frozen=True)
class LiveProviderResult:
    spoof_probability: float
    model_version: str
    model_sha256: str
    execution_device: str
    raw_logits: list[float]
    windows_analysed: int = 1


@dataclass(frozen=True)
class LiveVoiceEvidence:
    voiced_samples: int
    new_voiced_samples: int
    eligible: bool
    provider_context: object | None = None


class LiveInferenceProvider(Protocol):
    """Future providers own VAD and inference; the session service owns policy and state."""

    def rolling_evidence(
        self, rolling_pcm: bytes, payload: bytes, chunk: LiveChunkMessage
    ) -> LiveVoiceEvidence: ...

    def score(
        self, rolling_pcm: bytes, chunk: LiveChunkMessage, evidence: LiveVoiceEvidence
    ) -> LiveProviderResult: ...


class DisabledLiveInferenceProvider:
    """Production-safe placeholder: accepts the protocol but never performs B0 inference."""

    def rolling_evidence(
        self, rolling_pcm: bytes, payload: bytes, chunk: LiveChunkMessage
    ) -> LiveVoiceEvidence:
        return LiveVoiceEvidence(voiced_samples=0, new_voiced_samples=0, eligible=False)

    def score(
        self, rolling_pcm: bytes, chunk: LiveChunkMessage, evidence: LiveVoiceEvidence
    ) -> LiveProviderResult:
        raise LiveInferenceUnavailableError("Live inference is not enabled.")


class MockLiveInferenceProvider:
    """CPU-only provider for contract tests; it never loads VAD or B0 artifacts."""

    def __init__(self, *, model_version: str, model_sha256: str, default_score: float = 0.5) -> None:
        self._model_version = model_version
        self._model_sha256 = model_sha256
        self._default_score = default_score

    def rolling_evidence(
        self, rolling_pcm: bytes, payload: bytes, chunk: LiveChunkMessage
    ) -> LiveVoiceEvidence:
        return LiveVoiceEvidence(
            voiced_samples=len(rolling_pcm) // 2,
            new_voiced_samples=len(payload) // 2,
            eligible=True,
        )

    def score(
        self, rolling_pcm: bytes, chunk: LiveChunkMessage, evidence: LiveVoiceEvidence
    ) -> LiveProviderResult:
        return LiveProviderResult(
            spoof_probability=(
                chunk.mock_spoof_probability
                if chunk.mock_spoof_probability is not None
                else self._default_score
            ),
            model_version=self._model_version,
            model_sha256=self._model_sha256,
            execution_device="mock",
            raw_logits=[0.0, 0.0],
        )


class LiveChunkOrderingError(Exception):
    """Raised when a live chunk index is duplicated or arrives out of order."""


@dataclass
class _LiveSession:
    session_id: str
    call_id: str
    owner_account_id: str
    started_at: datetime
    expires_at: datetime
    state: LiveSessionState = LiveSessionState.CONNECTED
    last_analysis_at: datetime | None = None
    stopped_at: datetime | None = None
    connected: bool = False
    processing: bool = False
    last_chunk_index: int = -1
    window_index: int = 0
    voiced_samples: int = 0
    total_voiced_samples: int = 0
    last_analysed_voiced_samples: int = 0
    smoothed_score: float | None = None
    chunks: deque[bytes] = field(default_factory=deque)
    buffered_bytes: int = 0


class LiveSessionService:
    """Bounded in-memory live session state with mock-only scoring injection."""

    def __init__(
        self,
        settings: Settings,
        *,
        provider: LiveInferenceProvider | None = None,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self._settings = settings
        self._policy: RiskPolicyConfig = load_risk_policy(settings.risk_policy_config_path)
        self._provider = provider or DisabledLiveInferenceProvider()
        self._clock = clock or (lambda: datetime.now(UTC))
        self._sessions: dict[str, _LiveSession] = {}
        self._lock = Lock()

    def _now(self) -> datetime:
        now = self._clock()
        return now if now.tzinfo else now.replace(tzinfo=UTC)

    @staticmethod
    def _response(session: _LiveSession) -> LiveSessionResponse:
        return LiveSessionResponse(
            session_id=session.session_id,
            call_id=session.call_id,
            started_at=session.started_at,
            state=session.state,
            last_analysis_at=session.last_analysis_at,
        )

    def _expire(self, session: _LiveSession, now: datetime) -> None:
        if session.state is not LiveSessionState.STOPPED and now >= session.expires_at:
            session.state = LiveSessionState.STOPPED
            session.connected = False
            session.stopped_at = now
            session.chunks.clear()
            session.buffered_bytes = 0
            log_live_session_event("live_session_expired", session.session_id, session.call_id, session.state.value)

    def _prune_stopped_sessions(self, now: datetime) -> None:
        retention = timedelta(seconds=self._settings.live_session_retention_seconds)
        expired_ids = [
            session_id
            for session_id, session in self._sessions.items()
            if session.state is LiveSessionState.STOPPED
            and session.stopped_at is not None
            and now - session.stopped_at >= retention
        ]
        for session_id in expired_ids:
            del self._sessions[session_id]

    def _get(self, session_id: str, owner_account_id: str) -> _LiveSession:
        with self._lock:
            try:
                session = self._sessions[session_id]
            except KeyError as error:
                raise LiveSessionNotFoundError("Live session was not found.") from error

            if session.owner_account_id != owner_account_id:
                raise LiveSessionNotFoundError("Live session was not found.")

            self._expire(session, self._now())
            return session

    def start(
    self,
    call_id: str,
    owner_account_id: str,
) -> LiveSessionResponse:
        now = self._now()
        session = _LiveSession(
            session_id=str(uuid4()),
            call_id=call_id,
            owner_account_id=owner_account_id,
            started_at=now,
            expires_at=now + timedelta(seconds=self._settings.live_session_max_duration_seconds),
        )
        with self._lock:
            self._prune_stopped_sessions(now)
            self._sessions[session.session_id] = session
        log_live_session_event("live_session_started", session.session_id, session.call_id, session.state.value)
        return self._response(session)

    def get(self, session_id: str, owner_account_id: str) -> LiveSessionResponse:
        return self._response(self._get(session_id, owner_account_id))

    def connect(
    self,
    session_id: str,
    owner_account_id: str,
) -> LiveSessionResponse:
        session = self._get(session_id, owner_account_id)
        with self._lock:
            if session.state is LiveSessionState.STOPPED:
                raise LiveSessionStateError("Live session is stopped.")
            if session.connected:
                raise LiveBackpressureError("A live connection is already active for this session.")
            session.connected = True
            session.state = LiveSessionState.MONITORING
        log_live_session_event("live_session_connected", session.session_id, session.call_id, session.state.value)
        return self._response(session)

    def stop(
    self,
    session_id: str,
    owner_account_id: str,
) -> LiveSessionResponse:
        session = self._get(session_id,owner_account_id)
        now = self._now()
        with self._lock:
            session.state = LiveSessionState.STOPPED
            session.connected = False
            session.stopped_at = now
            session.chunks.clear()
            session.buffered_bytes = 0
        log_live_session_event("live_session_stopped", session.session_id, session.call_id, session.state.value)
        return self._response(session)

    def disconnect(self, session_id: str, owner_account_id: str) -> None:
        try:
            session = self._get(session_id, owner_account_id)
        except LiveSessionNotFoundError:
            return

        with self._lock:
            if session.state is LiveSessionState.STOPPED:
                return
            session.connected = False

    def _decode_and_validate_chunk(self, chunk: LiveChunkMessage) -> bytes:
        if chunk.type != "audio_chunk":
            raise LiveChunkValidationError("Unsupported live message type.")
        if chunk.sample_rate != self._settings.canonical_sample_rate or chunk.channels != 1:
            raise LiveChunkValidationError("Live chunks must be mono PCM at the canonical sample rate.")
        try:
            payload = base64.b64decode(chunk.audio_base64, validate=True)
        except ValueError as error:
            raise LiveChunkValidationError("Live chunk payload is malformed.") from error
        if not payload or len(payload) > self._settings.live_max_chunk_bytes or len(payload) % 2:
            raise LiveChunkValidationError("Live chunk size is invalid.")
        return payload

    def accept_chunk(
    self,
    session_id: str,
    owner_account_id: str,
    chunk: LiveChunkMessage,
) -> LiveSessionResponse | LiveAnalysisUpdate:
        session = self._get(session_id,owner_account_id)
        payload = self._decode_and_validate_chunk(chunk)
        with self._lock:
            if session.state is LiveSessionState.STOPPED:
                raise LiveSessionStateError("Live session is stopped.")
            if session.processing:
                raise LiveBackpressureError("Live session is processing a prior chunk.")
            if chunk.chunk_index <= session.last_chunk_index:
                raise LiveChunkOrderingError(
                    "Live chunk index must be strictly increasing."
                )
            session.last_chunk_index = chunk.chunk_index
            session.processing = True
        try:
            session.chunks.append(payload)
            session.buffered_bytes += len(payload)
            max_buffer_bytes = int(
                self._settings.live_rolling_buffer_seconds * self._settings.canonical_sample_rate * 2
            )
            while session.chunks and session.buffered_bytes > max_buffer_bytes:
                removed_payload = session.chunks.popleft()
                session.buffered_bytes -= len(removed_payload)

            rolling_pcm = b"".join(session.chunks)
            evidence = self._provider.rolling_evidence(rolling_pcm, payload, chunk)
            if (
                evidence.voiced_samples < 0
                or evidence.new_voiced_samples < 0
                or evidence.voiced_samples > len(rolling_pcm) // 2
                or evidence.new_voiced_samples > len(payload) // 2
            ):
                raise LiveChunkValidationError("Live provider returned invalid voiced-sample evidence.")
            session.voiced_samples = evidence.voiced_samples
            session.total_voiced_samples += evidence.new_voiced_samples

            minimum = self._settings.live_minimum_voiced_samples
            cadence = self._settings.live_update_voiced_samples
            if session.voiced_samples < minimum or not evidence.eligible:
                session.state = LiveSessionState.INSUFFICIENT_EVIDENCE
                return self._response(session)
            if session.window_index and session.total_voiced_samples - session.last_analysed_voiced_samples < cadence:
                session.state = LiveSessionState.MONITORING
                return self._response(session)

            provider_result = self._provider.score(rolling_pcm, chunk, evidence)
            raw_score = provider_result.spoof_probability
            previous = session.smoothed_score
            smoothed = raw_score if previous is None else (
                self._settings.live_smoothing_alpha * raw_score
                + (1 - self._settings.live_smoothing_alpha) * previous
            )
            output = AntiSpoofOutput(
                model_id="clovaai/aasist:AASIST-L",
                model_version=provider_result.model_version,
                model_sha256=provider_result.model_sha256,
                execution_device=provider_result.execution_device,
                score_direction="class 0 = spoof",
                raw_logits=provider_result.raw_logits,
                spoof_probability=smoothed,
                bonafide_probability=1 - smoothed,
                windows_analysed=provider_result.windows_analysed,
            )
            risk = apply_sih26104_policy(output, self._policy)
            prevention_decision, _ = prevention_contract_for_action(risk.action)
            session.window_index += 1
            session.smoothed_score = smoothed
            session.last_analysed_voiced_samples = session.total_voiced_samples
            session.last_analysis_at = self._now()
            session.state = {
                RiskBand.LOW_RISK: LiveSessionState.LOW_RISK,
                RiskBand.MEDIUM_RISK: LiveSessionState.MEDIUM_RISK,
                RiskBand.HIGH_RISK: LiveSessionState.HIGH_RISK,
            }.get(risk.band, LiveSessionState.INSUFFICIENT_EVIDENCE)
            update = LiveAnalysisUpdate(
                timestamp=session.last_analysis_at,
                session_id=session.session_id,
                window_index=session.window_index,
                voiced_duration=session.voiced_samples / self._settings.canonical_sample_rate,
                spoof_probability=raw_score,
                risk_band=risk.band,
                risk_action=risk.action,
                prevention_decision=prevention_decision,
                windows_analysed=provider_result.windows_analysed,
                model_version=provider_result.model_version,
                model_sha256=provider_result.model_sha256,
                execution_device=provider_result.execution_device,
                smoothed_spoof_probability=smoothed,
            )
            log_live_session_event("live_analysis", session.session_id, session.call_id, session.state.value)
            return update
        except LiveInferenceUnavailableError:
            session.state = LiveSessionState.ERROR
            log_live_session_event("live_analysis_unavailable", session.session_id, session.call_id, session.state.value)
            return self._response(session)
        except (RuntimeError, TypeError, ValueError):
            session.state = LiveSessionState.ERROR
            log_live_session_event("live_analysis_failed", session.session_id, session.call_id, session.state.value)
            return self._response(session)
        finally:
            with self._lock:
                session.processing = False
