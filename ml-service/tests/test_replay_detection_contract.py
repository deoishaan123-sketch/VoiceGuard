import pytest

from app.inference.model_registry import ModelUnavailableError
from app.services.replay_detection import (
    BeamformerReplayDetectionService,
    ReplayDetectionResult,
    ReplayDetectionStatus,
    ReplayModelMetadata,
)


def metadata() -> ReplayModelMetadata:
    return ReplayModelMetadata(
        model_id="example/replay-detector",
        model_version="0.0.0",
        artifact_sha256="a" * 64,
        training_data_id="recorded-pa-train-v1",
        training_data_provenance="internal manifest sha256:example",
        evaluation_data_id="recorded-pa-eval-v1",
        evaluation_data_provenance="internal manifest sha256:example",
    )


def test_scored_result_requires_score_semantics_and_model_provenance() -> None:
    result = ReplayDetectionResult(
        status=ReplayDetectionStatus.SUFFICIENT_EVIDENCE,
        replay_score=0.25,
        score_name="replay_probability",
        score_direction="higher means more likely replay",
        model=metadata(),
    )

    assert result.replay_score == 0.25


@pytest.mark.parametrize("status", [
    ReplayDetectionStatus.INSUFFICIENT_EVIDENCE,
    ReplayDetectionStatus.MODEL_UNAVAILABLE,
])
def test_unscored_result_can_report_only_its_status_and_reason(status: ReplayDetectionStatus) -> None:
    result = ReplayDetectionResult(status=status, reason="not evaluated")

    assert result.replay_score is None
    assert result.model is None


def test_scored_result_cannot_omit_provenance() -> None:
    with pytest.raises(ValueError, match="model provenance"):
        ReplayDetectionResult(
            status=ReplayDetectionStatus.SUFFICIENT_EVIDENCE,
            replay_score=0.25,
            score_name="replay_probability",
            score_direction="higher means more likely replay",
        )


def test_unavailable_result_cannot_carry_a_score() -> None:
    with pytest.raises(ValueError, match="must not contain a score"):
        ReplayDetectionResult(
            status=ReplayDetectionStatus.MODEL_UNAVAILABLE,
            replay_score=0.25,
        )


def test_beamformer_service_reports_unavailable_runtime(monkeypatch: pytest.MonkeyPatch) -> None:
    service = BeamformerReplayDetectionService(object())  # type: ignore[arg-type]

    def fail_to_load() -> None:
        raise ModelUnavailableError("checkpoint unavailable")

    monkeypatch.setattr(service._detector, "ensure_loaded", fail_to_load)
    service.warmup()

    assert service.ready is False
    assert service.error == "checkpoint unavailable"
