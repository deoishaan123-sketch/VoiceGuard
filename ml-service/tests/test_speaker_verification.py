from pathlib import Path

import numpy as np
import pytest
import torch

from app.services.speaker_verification import (
    SpeakerVerificationError,
    SpeakerVerificationService,
)


class FakeInput:
    name = "feats"


class FakeOutput:
    name = "embs"


class FakeSession:
    def get_inputs(self):
        return [FakeInput()]

    def get_outputs(self):
        return [FakeOutput()]

    def get_providers(self):
        return ["CPUExecutionProvider"]

    def run(self, names, feeds):
        assert names == ["embs"]
        assert feeds["feats"].ndim == 3
        embedding = np.ones((1, 192), dtype=np.float32)
        return [embedding]


def service(threshold=0.5):
    return SpeakerVerificationService(
        Path("unused.onnx"),
        expected_sha256="",
        threshold=threshold,
        session=FakeSession(),
    )


def test_embedding_contract_and_normalization():
    svc = service()
    embedding = svc.extract_embedding(torch.zeros(1, 32000), 16000)

    assert embedding.shape == (192,)
    assert np.isfinite(embedding).all()
    assert np.isclose(np.linalg.norm(embedding), 1.0)


def test_short_audio_rejected():
    svc = service()

    with pytest.raises(
        SpeakerVerificationError,
        match="Insufficient audio",
    ):
        svc.extract_embedding(torch.zeros(1, 23999), 16000)


def test_enrollment_creates_normalized_profile():
    svc = service()
    profile = svc.enroll(
        "speaker-1",
        [np.ones(192), np.ones(192) * 2],
    )

    assert profile.speaker_id == "speaker-1"
    assert profile.enrollment_utterances == 2
    assert profile.embedding.shape == (192,)
    assert np.isclose(np.linalg.norm(profile.embedding), 1.0)


def test_verification_matches_threshold():
    svc = service(0.5)
    profile = svc.enroll("speaker-1", [np.ones(192)])

    result = svc.verify(
        profile,
        torch.zeros(1, 32000),
        16000,
    )

    assert result.matched is True
    assert result.similarity == pytest.approx(1.0)
    assert result.threshold == pytest.approx(0.5)
    assert result.execution_provider == "CPUExecutionProvider"


def test_zero_vector_rejected():
    with pytest.raises(SpeakerVerificationError, match="zero-norm"):
        SpeakerVerificationService._normalize_embedding(
            np.zeros(192)
        )
