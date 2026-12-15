from __future__ import annotations

import numpy as np
import torch

from app.inference.model_registry import ModelRegistry, ModelUnavailableError
from app.schemas.analysis import VADModelInfo, VADSegment


class SileroVAD:
    """Offline Silero VAD adapter using a checksum-verified JIT artifact."""

    def __init__(self, registry: ModelRegistry) -> None:
        self._registry = registry
        self._model: torch.jit.ScriptModule | None = None

    def _load(self) -> torch.jit.ScriptModule:
        if self._model is None:
            artifact = self._registry.require_verified("silero_vad_jit")
            try:
                self._model = torch.jit.load(str(artifact.path), map_location="cpu")
                self._model.eval()
            except Exception as error:  # the file was verified but is not a compatible JIT model
                raise ModelUnavailableError("The verified Silero artifact could not be loaded.") from error
        return self._model

    def ensure_loaded(self) -> None:
        """Eagerly load the verified VAD model during service startup."""

        self._load()

    @property
    def metadata(self) -> VADModelInfo:
        """Provenance for structured evidence after the verified JIT model has run."""

        artifact = self._registry.artifact("silero_vad_jit")
        version = str(self._registry.manifest["models"]["silero_vad"]["version"])
        return VADModelInfo(
            model_id="snakers4/silero-vad",
            model_version=version,
            model_sha256=artifact.sha256,
            # Keeping VAD on CPU avoids moving a second model into scarce event-GPU VRAM.
            execution_device="cpu",
        )

    def detect(self, waveform: np.ndarray, sample_rate: int) -> list[VADSegment]:
        if sample_rate != 16_000:
            raise ValueError("VoiceGuard VAD accepts only canonical 16 kHz PCM.")
        try:
            from silero_vad.utils_vad import get_speech_timestamps
        except ImportError as error:
            raise ModelUnavailableError("silero-vad is not installed in the local environment.") from error
        samples = torch.from_numpy(waveform).float()
        timestamps = get_speech_timestamps(
            samples,
            self._load(),
            sampling_rate=sample_rate,
            threshold=0.5,
            min_speech_duration_ms=250,
            min_silence_duration_ms=100,
            speech_pad_ms=30,
            return_seconds=False,
        )
        return [
            VADSegment(
                start_seconds=round(float(segment["start"]) / sample_rate, 5),
                end_seconds=round(float(segment["end"]) / sample_rate, 5),
                confidence=None,
            )
            for segment in timestamps
            if segment["end"] > segment["start"]
        ]
