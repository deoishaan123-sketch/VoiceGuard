from datetime import datetime
from enum import StrEnum

from pydantic import BaseModel, Field


class AnalysisStatus(StrEnum):
    SUFFICIENT_EVIDENCE = "SUFFICIENT_EVIDENCE"
    INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"
    MODEL_UNAVAILABLE = "MODEL_UNAVAILABLE"


class VADSegment(BaseModel):
    start_seconds: float = Field(ge=0)
    end_seconds: float = Field(gt=0)
    confidence: float | None = Field(default=None, ge=0, le=1)


class VADModelInfo(BaseModel):
    model_id: str
    model_version: str
    model_sha256: str | None = Field(default=None, pattern="^[a-fA-F0-9]{64}$")
    execution_device: str


class PreprocessingFacts(BaseModel):
    original_sample_rate: int = Field(gt=0)
    original_channels: int = Field(gt=0)
    source_duration_seconds: float = Field(ge=0)
    canonical_sample_rate: int = 16_000
    canonical_channels: int = 1
    canonical_samples: int = Field(ge=0)


class QualityAssessment(BaseModel):
    voiced_duration_seconds: float = Field(ge=0)
    silence_ratio: float = Field(ge=0, le=1)
    peak: float = Field(ge=0)
    rms: float = Field(ge=0)
    clipping_ratio: float = Field(ge=0, le=1)
    snr_proxy_db: float | None
    flags: list[str] = Field(default_factory=list)


class AntiSpoofOutput(BaseModel):
    model_id: str
    model_version: str
    model_sha256: str | None = Field(default=None, pattern="^[a-fA-F0-9]{64}$")
    execution_device: str
    inference_precision: str = "fp32"
    runtime_note: str | None = None
    score_direction: str
    raw_logits: list[float]
    spoof_probability: float = Field(ge=0, le=1)
    bonafide_probability: float = Field(ge=0, le=1)
    windows_analysed: int = Field(ge=1)


class ModelManifestInfo(BaseModel):
    version: str
    verified: bool


class ReadinessResponse(BaseModel):
    service_status: str
    api_version: str
    deployed_model_version: str
    deployed_model_sha256: str = Field(pattern="^[a-fA-F0-9]{64}$")
    manifest_verified: bool
    risk_policy_version: str
    minimum_voiced_samples: int = Field(ge=1)
    timestamp: datetime


class RiskLevel(StrEnum):
    """Legacy v1 level names retained for backwards compatibility."""

    LOW = "LOW"
    SUSPICIOUS = "SUSPICIOUS"
    HIGH = "HIGH"
    INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"


class RiskBand(StrEnum):
    LOW_RISK = "LOW_RISK"
    MEDIUM_RISK = "MEDIUM_RISK"
    HIGH_RISK = "HIGH_RISK"
    INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"


class RiskAction(StrEnum):
    ALLOW_CONTINUE = "ALLOW_CONTINUE"
    WARN_STEP_UP = "WARN_STEP_UP"
    BLOCK_OR_REQUIRE_STRONG_VERIFICATION = "BLOCK_OR_REQUIRE_STRONG_VERIFICATION"
    REQUEST_NEW_SAMPLE = "REQUEST_NEW_SAMPLE"
    POLICY_MODEL_MISMATCH = "POLICY_MODEL_MISMATCH"


class PreventionDecision(StrEnum):
    ALLOW = "ALLOW"
    STEP_UP_REQUIRED = "STEP_UP_REQUIRED"
    BLOCKED = "BLOCKED"
    REQUEST_NEW_SAMPLE = "REQUEST_NEW_SAMPLE"
    HOLD = "HOLD"


class RiskAssessment(BaseModel):
    """A deterministic demo policy applied after model inference.

    `model_score` repeats the raw model-derived spoof softmax only to make the separation
    between score and policy explicit. It is not a calibrated fraud probability.
    """

    level: RiskLevel
    band: RiskBand
    action: RiskAction
    model_score: float | None = Field(default=None, ge=0, le=1)
    score_name: str = "aasist_l_spoof_softmax"
    policy_version: str
    policy_rule: str
    policy_notice: str


from app.schemas.verification import VerificationRecord


class AnalysisResponse(BaseModel):
    request_id: str
    session_id: str
    analysis_id: str
    status: AnalysisStatus
    reasons: list[str] = Field(default_factory=list)
    preprocessing: PreprocessingFacts
    vad_segments: list[VADSegment] = Field(default_factory=list)
    vad_model: VADModelInfo | None = None
    quality: QualityAssessment
    anti_spoof: AntiSpoofOutput | None = None
    risk: RiskAssessment
    model_manifest: ModelManifestInfo
    latency_ms: dict[str, float]
    # Stable API-v1 summary fields. Detailed, auditable evidence remains below.
    audio_quality: QualityAssessment
    voiced_duration: float = Field(ge=0)
    antispoof_score: float | None = Field(default=None, ge=0, le=1)
    model_name: str
    model_version: str
    inference_device: str
    risk_level: RiskLevel
    risk_band: RiskBand
    risk_action: RiskAction
    prevention_decision: PreventionDecision
    sensitive_action_allowed: bool
    verification: VerificationRecord | None = None
    recommended_action: str
    evidence: dict[str, object] = Field(default_factory=dict)
    processing_time_ms: float = Field(ge=0)
    warnings: list[str] = Field(default_factory=list)
