from types import SimpleNamespace

from app.schemas.analysis import PreventionDecision
from app.services.fusion_policy import FusionDecision
from app.services.fusion_service import FusionService
from app.services.replay_detection import ReplayDetectionStatus


def replay(status, score):
    return SimpleNamespace(status=status, replay_score=score)


def speaker(matched):
    return SimpleNamespace(matched=matched)


def test_fusion_service_forwards_suspected_replay() -> None:
    result = FusionService().evaluate(
        b0_decision=PreventionDecision.ALLOW,
        replay_result=replay(ReplayDetectionStatus.SUFFICIENT_EVIDENCE, 0.99),
    )

    assert result.decision is FusionDecision.STEP_UP_REQUIRED


def test_fusion_service_forwards_speaker_mismatch() -> None:
    result = FusionService().evaluate(
        b0_decision=PreventionDecision.ALLOW,
        speaker_result=speaker(False),
    )

    assert result.decision is FusionDecision.STEP_UP_REQUIRED


def test_fusion_service_preserves_b0_block() -> None:
    result = FusionService().evaluate(
        b0_decision=PreventionDecision.BLOCKED,
        replay_result=replay(ReplayDetectionStatus.SUFFICIENT_EVIDENCE, 0.99),
        speaker_result=speaker(False),
    )

    assert result.decision is FusionDecision.BLOCKED
