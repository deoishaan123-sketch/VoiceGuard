"""Additive schemas for independent step-up verification handoffs."""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum

from pydantic import BaseModel, Field

from app.schemas.analysis import AnalysisStatus, PreventionDecision


class VerificationStatus(StrEnum):
    PENDING = "PENDING"
    PASSED = "PASSED"
    FAILED = "FAILED"
    EXPIRED = "EXPIRED"


class DemoVerificationOutcome(StrEnum):
    """The only outcomes accepted by the clearly labelled local demo provider."""

    PASSED = "PASSED"
    FAILED = "FAILED"


class VerificationRecord(BaseModel):
    """Non-sensitive state returned by the verification handoff."""

    verification_id: str
    analysis_id: str
    session_id: str
    requested_for_decision: PreventionDecision
    status: VerificationStatus
    created_at: datetime
    expires_at: datetime
    provider: str
    result_reason: str | None = None
    # This is a separate downstream handoff result. It never mutates the original
    # analysis response's risk/prevention fields.
    sensitive_action_allowed: bool = False


class CreateVerificationRequest(BaseModel):
    analysis_id: str = Field(min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_-]+$")


class CompleteVerificationRequest(BaseModel):
    outcome: DemoVerificationOutcome


class ExternalCallbackCompletionRequest(BaseModel):
    outcome: DemoVerificationOutcome


class AnalysisVerificationContext(BaseModel):
    """Minimal server-side correlation context; it deliberately contains no audio data."""

    analysis_id: str
    session_id: str
    prevention_decision: PreventionDecision
    policy_version: str
    model_sha256: str | None
    result_status: AnalysisStatus
