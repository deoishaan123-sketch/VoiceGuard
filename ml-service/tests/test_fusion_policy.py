import pytest

from app.schemas.analysis import PreventionDecision
from app.services.fusion_policy import (
    FUSION_POLICY_VERSION,
    REPLAY_DEV_EER_THRESHOLD,
    FusionDecision,
    FusionReason,
    fuse_evidence,
)
from app.services.replay_detection import ReplayDetectionStatus


def test_b0_allow_without_independent_evidence_remains_allow() -> None:
    result = fuse_evidence(b0_decision=PreventionDecision.ALLOW)

    assert result.decision is FusionDecision.ALLOW
    assert result.policy_version == FUSION_POLICY_VERSION
    assert result.reasons == (
        FusionReason.B0_ALLOW,
        FusionReason.INDEPENDENT_EVIDENCE_UNAVAILABLE,
    )


def test_suspected_replay_raises_allow_to_step_up() -> None:
    result = fuse_evidence(
        b0_decision=PreventionDecision.ALLOW,
        replay_status=ReplayDetectionStatus.SUFFICIENT_EVIDENCE,
        replay_score=REPLAY_DEV_EER_THRESHOLD,
    )

    assert result.decision is FusionDecision.STEP_UP_REQUIRED
    assert FusionReason.REPLAY_SUSPECTED in result.reasons


def test_speaker_mismatch_raises_allow_to_step_up() -> None:
    result = fuse_evidence(
        b0_decision=PreventionDecision.ALLOW,
        speaker_matched=False,
    )

    assert result.decision is FusionDecision.STEP_UP_REQUIRED
    assert FusionReason.SPEAKER_MISMATCH in result.reasons


def test_b0_step_up_cannot_be_downgraded() -> None:
    result = fuse_evidence(
        b0_decision=PreventionDecision.STEP_UP_REQUIRED,
        replay_status=ReplayDetectionStatus.SUFFICIENT_EVIDENCE,
        replay_score=0.1,
        speaker_matched=True,
    )

    assert result.decision is FusionDecision.STEP_UP_REQUIRED
    assert result.reasons == (FusionReason.B0_ALREADY_STEP_UP,)


def test_b0_block_cannot_be_downgraded() -> None:
    result = fuse_evidence(
        b0_decision=PreventionDecision.BLOCKED,
        speaker_matched=True,
    )

    assert result.decision is FusionDecision.BLOCKED
    assert result.reasons == (FusionReason.B0_ALREADY_BLOCKED,)


def test_b0_request_new_sample_cannot_be_downgraded() -> None:
    result = fuse_evidence(
        b0_decision=PreventionDecision.REQUEST_NEW_SAMPLE,
        speaker_matched=True,
    )

    assert result.decision is FusionDecision.REQUEST_NEW_SAMPLE
    assert result.reasons == (FusionReason.B0_REQUEST_NEW_SAMPLE,)


def test_b0_hold_cannot_be_downgraded() -> None:
    result = fuse_evidence(
        b0_decision=PreventionDecision.HOLD,
        speaker_matched=True,
    )

    assert result.decision is FusionDecision.HOLD
    assert result.reasons == (FusionReason.B0_HOLD,)


def test_subthreshold_replay_does_not_raise_allow() -> None:
    result = fuse_evidence(
        b0_decision=PreventionDecision.ALLOW,
        replay_status=ReplayDetectionStatus.SUFFICIENT_EVIDENCE,
        replay_score=REPLAY_DEV_EER_THRESHOLD - 1e-6,
    )

    assert result.decision is FusionDecision.ALLOW
    assert FusionReason.REPLAY_SUSPECTED not in result.reasons


def test_replay_score_is_validated() -> None:
    with pytest.raises(ValueError):
        fuse_evidence(
            b0_decision=PreventionDecision.ALLOW,
            replay_score=1.1,
        )


def test_replay_without_sufficient_evidence_does_not_raise_allow() -> None:
    result = fuse_evidence(
        b0_decision=PreventionDecision.ALLOW,
        replay_status=ReplayDetectionStatus.INSUFFICIENT_EVIDENCE,
        replay_score=0.99,
    )

    assert result.decision is FusionDecision.ALLOW
    assert FusionReason.REPLAY_SUSPECTED not in result.reasons
