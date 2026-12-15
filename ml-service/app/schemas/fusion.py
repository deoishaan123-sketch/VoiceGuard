from __future__ import annotations

from pydantic import BaseModel, Field

from app.schemas.verification import VerificationRecord
from app.services.fusion_policy import FusionDecision, FusionReason


class FusionEvidence(BaseModel):
    policy_version: str
    replay_score: float | None = Field(default=None, ge=0, le=1)
    replay_threshold: float = Field(ge=0, le=1)
    replay_available: bool = False
    speaker_id: str | None = None
    speaker_similarity: float | None = None
    speaker_threshold: float | None = None
    speaker_matched: bool | None = None
    reasons: list[FusionReason] = Field(default_factory=list)


class FusionAnalysisResponse(BaseModel):
    request_id: str
    session_id: str
    analysis_id: str
    b0_prevention_decision: str
    fusion_decision: FusionDecision
    sensitive_action_allowed: bool
    evidence: FusionEvidence
    notice: str
    verification: VerificationRecord | None = None
