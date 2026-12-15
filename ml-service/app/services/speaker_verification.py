from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
import torchaudio


class SpeakerVerificationError(ValueError):
    pass


@dataclass(frozen=True)
class SpeakerProfile:
    speaker_id: str
    embedding: np.ndarray
    enrollment_utterances: int


@dataclass(frozen=True)
class SpeakerVerificationResult:
    speaker_id: str
    similarity: float
    threshold: float
    matched: bool
    model_sha256: str
    execution_provider: str


class SpeakerVerificationService:
    def __init__(
        self,
        model_path: Path,
        *,
        expected_sha256: str,
        threshold: float,
        sample_rate: int = 16000,
        minimum_samples: int = 24000,
        session=None,
    ) -> None:
        self.model_path = Path(model_path)
        self.expected_sha256 = expected_sha256.lower()
        self.threshold = float(threshold)
        self.sample_rate = int(sample_rate)
        self.minimum_samples = int(minimum_samples)

        if session is None:
            if not self.model_path.exists():
                raise SpeakerVerificationError(
                    f"Speaker model not found: {self.model_path}"
                )

            actual = sha256(self.model_path.read_bytes()).hexdigest().lower()
            if actual != self.expected_sha256:
                raise SpeakerVerificationError(
                    "Speaker model SHA256 mismatch."
                )

            self.model_sha256 = actual
            self.session = ort.InferenceSession(
                str(self.model_path),
                providers=["CPUExecutionProvider"],
            )
        else:
            self.model_sha256 = self.expected_sha256 or "test"
            self.session = session

        inputs = self.session.get_inputs()
        outputs = self.session.get_outputs()

        if len(inputs) != 1 or inputs[0].name != "feats":
            raise SpeakerVerificationError(
                "Unexpected speaker-model input contract."
            )

        if len(outputs) != 1 or outputs[0].name != "embs":
            raise SpeakerVerificationError(
                "Unexpected speaker-model output contract."
            )

    @staticmethod
    def _normalize_embedding(embedding: np.ndarray) -> np.ndarray:
        value = np.asarray(embedding, dtype=np.float64).reshape(-1)
        norm = float(np.linalg.norm(value))

        if norm <= 1e-12 or not np.isfinite(norm):
            raise SpeakerVerificationError(
                "Speaker embedding is invalid or zero-norm."
            )

        value = value / norm

        if not np.isfinite(value).all():
            raise SpeakerVerificationError(
                "Speaker embedding contains non-finite values."
            )

        return value

    def _prepare_waveform(
        self,
        waveform: torch.Tensor,
        sample_rate: int,
    ) -> torch.Tensor:
        if not isinstance(waveform, torch.Tensor):
            raise SpeakerVerificationError(
                "waveform must be a torch.Tensor."
            )

        if waveform.ndim == 1:
            waveform = waveform.unsqueeze(0)

        if waveform.ndim != 2 or waveform.shape[0] < 1:
            raise SpeakerVerificationError(
                "waveform must have shape [channels, samples]."
            )

        waveform = waveform.to(torch.float32)

        if waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0, keepdim=True)

        if sample_rate != self.sample_rate:
            waveform = torchaudio.functional.resample(
                waveform,
                sample_rate,
                self.sample_rate,
            )

        if waveform.shape[1] < self.minimum_samples:
            raise SpeakerVerificationError(
                "Insufficient audio for speaker verification."
            )

        if not torch.isfinite(waveform).all():
            raise SpeakerVerificationError(
                "waveform contains non-finite samples."
            )

        return waveform

    def extract_embedding(
        self,
        waveform: torch.Tensor,
        sample_rate: int,
    ) -> np.ndarray:
        waveform = self._prepare_waveform(waveform, sample_rate)

        feats = torchaudio.compliance.kaldi.fbank(
            waveform,
            num_mel_bins=80,
            frame_length=25,
            frame_shift=10,
            sample_frequency=self.sample_rate,
            window_type="hamming",
            dither=0.0,
            energy_floor=0.0,
            use_energy=False,
        )

        if feats.numel() == 0:
            raise SpeakerVerificationError(
                "No speaker features could be extracted."
            )

        feats = feats - feats.mean(dim=0, keepdim=True)

        raw = self.session.run(
            ["embs"],
            {
                "feats": feats.unsqueeze(0)
                .numpy()
                .astype(np.float32)
            },
        )[0]

        embedding = np.asarray(raw, dtype=np.float64)

        if embedding.ndim != 2 or embedding.shape[0] != 1:
            raise SpeakerVerificationError(
                "Unexpected speaker-model output shape."
            )

        if embedding.shape[1] != 192:
            raise SpeakerVerificationError(
                f"Expected 192-D embedding, got {embedding.shape[1]}."
            )

        return self._normalize_embedding(embedding[0])

    def enroll(
        self,
        speaker_id: str,
        embeddings: Sequence[np.ndarray],
    ) -> SpeakerProfile:
        speaker_id = str(speaker_id).strip()

        if not speaker_id:
            raise SpeakerVerificationError(
                "speaker_id must not be empty."
            )

        if not embeddings:
            raise SpeakerVerificationError(
                "At least one enrollment embedding is required."
            )

        normalized = [
            self._normalize_embedding(embedding)
            for embedding in embeddings
        ]

        reference = np.mean(
            np.stack(normalized, axis=0),
            axis=0,
        )

        reference = self._normalize_embedding(reference)

        return SpeakerProfile(
            speaker_id=speaker_id,
            embedding=reference,
            enrollment_utterances=len(normalized),
        )

    def enroll_from_waveforms(
        self,
        speaker_id: str,
        waveforms: Sequence[tuple[torch.Tensor, int]],
    ) -> SpeakerProfile:
        embeddings = [
            self.extract_embedding(waveform, sample_rate)
            for waveform, sample_rate in waveforms
        ]

        return self.enroll(speaker_id, embeddings)

    def verify(
        self,
        profile: SpeakerProfile,
        waveform: torch.Tensor,
        sample_rate: int,
    ) -> SpeakerVerificationResult:
        query = self.extract_embedding(waveform, sample_rate)

        similarity = float(
            np.dot(
                self._normalize_embedding(profile.embedding),
                query,
            )
        )

        return SpeakerVerificationResult(
            speaker_id=profile.speaker_id,
            similarity=similarity,
            threshold=self.threshold,
            matched=similarity >= self.threshold,
            model_sha256=self.model_sha256,
            execution_provider=self.session.get_providers()[0],
        )
