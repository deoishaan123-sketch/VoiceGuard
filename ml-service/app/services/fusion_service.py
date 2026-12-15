"""Orchestration wrapper for additive evidence fusion."""

from __future__ import annotations

from app.schemas.analysis import PreventionDecision
from app.services.fusion_policy import FusionResult, fuse_evidence
from app.services.replay_detection import ReplayDetectionResult
from app.services.speaker_verification import SpeakerVerificationResult


class FusionService:
    """Combines independent evidence without modifying their source policies."""

    def evaluate(
        self,
        *,
        b0_decision: PreventionDecision,
        replay_result: ReplayDetectionResult | None = None,
        speaker_result: SpeakerVerificationResult | None = None,
    ) -> FusionResult:
        return fuse_evidence(
            b0_decision=b0_decision,
            replay_status=replay_result.status if replay_result else None,
            replay_score=replay_result.replay_score if replay_result else None,
            speaker_matched=speaker_result.matched if speaker_result else None,
        )
