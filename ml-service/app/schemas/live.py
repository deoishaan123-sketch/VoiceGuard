from __future__ import annotations

from datetime import datetime
from enum import StrEnum

from pydantic import BaseModel, Field

from app.schemas.analysis import PreventionDecision, RiskAction, RiskBand


class LiveSessionState(StrEnum):
    CONNECTED = "CONNECTED"
    MONITORING = "MONITORING"
    INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"
    LOW_RISK = "LOW_RISK"
    MEDIUM_RISK = "MEDIUM_RISK"
    HIGH_RISK = "HIGH_RISK"
    STOPPED = "STOPPED"
    ERROR = "ERROR"


class LiveStartRequest(BaseModel):
    call_id: str = Field(min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_-]+$")


class LiveStopRequest(BaseModel):
    session_id: str = Field(min_length=1, max_length=64)


class LiveSessionResponse(BaseModel):
    session_id: str
    call_id: str
    started_at: datetime
    state: LiveSessionState
    last_analysis_at: datetime | None = None


class LiveChunkMessage(BaseModel):
    """Canonical PCM transport envelope for the live WebSocket contract.

    `declared_voiced_samples` is consumed only by the injected mock provider in
    CPU tests. A future VAD-backed provider must derive voiced samples from the
    PCM payload and must not trust this field.
    """

    type: str = "audio_chunk"
    chunk_index: int = Field(ge=0)
    audio_base64: str = Field(min_length=1, max_length=400_000)
    sample_rate: int = Field(gt=0)
    channels: int = Field(ge=1, le=2)
    declared_voiced_samples: int = Field(default=0, ge=0)
    mock_spoof_probability: float | None = Field(default=None, ge=0, le=1)


class LiveAnalysisUpdate(BaseModel):
    timestamp: datetime
    session_id: str
    window_index: int = Field(ge=1)
    voiced_duration: float = Field(ge=0)
    spoof_probability: float = Field(ge=0, le=1)
    risk_band: RiskBand
    risk_action: RiskAction
    prevention_decision: PreventionDecision
    windows_analysed: int = Field(ge=1)
    model_version: str
    model_sha256: str = Field(pattern=r"^[a-fA-F0-9]{64}$")
    execution_device: str
    smoothed_spoof_probability: float = Field(ge=0, le=1)


class LiveSocketEvent(BaseModel):
    type: str
    session: LiveSessionResponse | None = None
    analysis: LiveAnalysisUpdate | None = None
    code: str | None = None
