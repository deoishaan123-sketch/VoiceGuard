"""Inert contract for a future, dedicated replay-detection component.

This module deliberately has no model loading, settings, route, or risk-policy
integration.  Importing it therefore cannot affect the validated B0 path.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import StrEnum
from threading import Lock
from typing import Protocol

import numpy as np

from app.inference.model_registry import ModelRegistry, ModelUnavailableError
from app.inference.replay_beamformer import ReplayBeamformer

_SHA256_PATTERN = re.compile(r"^[a-fA-F0-9]{64}$")


class ReplayDetectionStatus(StrEnum):
    """Availability of an isolated replay-model observation, not a risk decision."""

    SUFFICIENT_EVIDENCE = "SUFFICIENT_EVIDENCE"
    INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"
    MODEL_UNAVAILABLE = "MODEL_UNAVAILABLE"


@dataclass(frozen=True)
class ReplayModelMetadata:
    """Identity and provenance that must accompany a scored replay result."""

    model_id: str
    model_version: str
    artifact_sha256: str
    training_data_id: str
    training_data_provenance: str
    evaluation_data_id: str
    evaluation_data_provenance: str

    def __post_init__(self) -> None:
        required = {
            "model_id": self.model_id,
            "model_version": self.model_version,
            "training_data_id": self.training_data_id,
            "training_data_provenance": self.training_data_provenance,
            "evaluation_data_id": self.evaluation_data_id,
            "evaluation_data_provenance": self.evaluation_data_provenance,
        }
        if any(not value.strip() for value in required.values()):
            raise ValueError("Replay model metadata fields must be non-empty.")
        if not _SHA256_PATTERN.fullmatch(self.artifact_sha256):
            raise ValueError("artifact_sha256 must be a 64-character hexadecimal SHA-256.")


@dataclass(frozen=True)
class ReplayDetectionInput:
    """Canonical multichannel PCM supplied to the replay detector.

    The waveform preserves the spatial channels required by the beamformer.
    It is intentionally the complete normalized recording, rather than B0's
    VAD-concatenated waveform: replay cues can exist outside voiced frames.
    """

    waveform: np.ndarray  # shape: (2, samples), float32
    sample_rate: int  # replay model requires 44,100 Hz
    source_duration_seconds: float


@dataclass(frozen=True)
class ReplayDetectionResult:
    """Raw replay evidence only; this type carries no threshold or risk action."""

    status: ReplayDetectionStatus
    replay_score: float | None = None
    score_name: str | None = None
    score_direction: str | None = None
    model: ReplayModelMetadata | None = None
    reason: str | None = None

    def __post_init__(self) -> None:
        has_score = self.replay_score is not None
        if has_score and not 0.0 <= self.replay_score <= 1.0:
            raise ValueError("replay_score must be in [0, 1].")
        if self.status is ReplayDetectionStatus.SUFFICIENT_EVIDENCE:
            if not (has_score and self.score_name and self.score_direction and self.model):
                raise ValueError("Scored replay evidence requires score semantics and model provenance.")
        elif has_score or self.score_name or self.score_direction or self.model:
            raise ValueError("Unavailable or insufficient replay evidence must not contain a score or model.")


class ReplayDetectionService(Protocol):
    """Port implemented by a future CPU-capable replay detector."""

    def detect(self, audio: ReplayDetectionInput) -> ReplayDetectionResult:
        """Return isolated raw replay evidence without applying risk policy."""

REPLAY_SAMPLE_RATE = 44_100
REPLAY_CHANNELS = 2
REPLAY_WINDOW_SAMPLES = 44_100


class BeamformerReplayDetectionService:
    """Process-lifetime replay detector that returns raw evidence only."""

    def __init__(self, registry: ModelRegistry) -> None:
        self._registry = registry
        self._detector = ReplayBeamformer(registry)
        self._lock = Lock()
        self.ready = False
        self.error: str | None = None
        self._warmup_attempted = False

    @property
    def execution_device(self) -> str:
        return self._detector.execution_device

    @property
    def diagnostic(self) -> str | None:
        return self.error or self._detector.runtime_note

    @property
    def model_version(self) -> str:
        return self._detector.model_version

    def warmup(self) -> None:
        if self._warmup_attempted:
            return

        self._warmup_attempted = True
        try:
            self._detector.ensure_loaded()
            self._detector.warmup()
        except ModelUnavailableError as error:
            self.error = str(error)
            return

        self.ready = True

    @staticmethod
    def _prepare_window(waveform: np.ndarray) -> np.ndarray:
        array = np.asarray(waveform, dtype=np.float32)

        if array.ndim != 2:
            raise ValueError("Replay waveform must be 2-dimensional.")

        if array.shape[0] != REPLAY_CHANNELS:
            raise ValueError(
                f"Replay waveform must have {REPLAY_CHANNELS} channels; got {array.shape[0]}."
            )

        if array.shape[1] <= 0:
            raise ValueError("Replay waveform contains no samples.")

        if not np.isfinite(array).all():
            raise ValueError("Replay waveform contains non-finite values.")

        if array.shape[1] >= REPLAY_WINDOW_SAMPLES:
            return array[:, :REPLAY_WINDOW_SAMPLES].copy()

        padded = np.zeros(
            (REPLAY_CHANNELS, REPLAY_WINDOW_SAMPLES),
            dtype=np.float32,
        )
        padded[:, : array.shape[1]] = array
        return padded

    def detect(self, audio: ReplayDetectionInput) -> ReplayDetectionResult:
        try:
            if audio.sample_rate != REPLAY_SAMPLE_RATE:
                raise ValueError(
                    f"Replay detector requires {REPLAY_SAMPLE_RATE} Hz; "
                    f"received {audio.sample_rate} Hz."
                )

            if float(audio.source_duration_seconds) <= 0:
                raise ValueError("Replay source duration must be positive.")

            window = self._prepare_window(audio.waveform)

            with self._lock:
                output = self._detector.predict_window(window)

            metadata = ReplayModelMetadata(
                model_id="sih26104/replay-beamformer:2ch",
                model_version=self.model_version,
                artifact_sha256=output.model_sha256,
                training_data_id="ReMASC-Core-all-devices",
                training_data_provenance=(
                    "ReMASC Core genuine/replayed classification; "
                    "speech_type 2=genuine, speech_type 3=replayed."
                ),
                evaluation_data_id="ReMASC-Full-Eval-all-devices",
                evaluation_data_provenance=(
                    "Held-out ReMASC Full Eval across all devices; "
                    "validated checkpoint Eval EER 15.50%."
                ),
            )

            return ReplayDetectionResult(
                status=ReplayDetectionStatus.SUFFICIENT_EVIDENCE,
                replay_score=float(output.replay_probability),
                score_name="replay_beamformer_replay_probability",
                score_direction="higher = more replay-like",
                model=metadata,
            )

        except ModelUnavailableError as error:
            return ReplayDetectionResult(
                status=ReplayDetectionStatus.MODEL_UNAVAILABLE,
                reason=str(error),
            )
        except (TypeError, ValueError) as error:
            return ReplayDetectionResult(
                status=ReplayDetectionStatus.INSUFFICIENT_EVIDENCE,
                reason=str(error),
            )
