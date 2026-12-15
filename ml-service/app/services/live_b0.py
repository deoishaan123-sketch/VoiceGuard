"""Disabled-by-default adapter that reuses the process-lifetime B0 runtime for live sessions."""

from __future__ import annotations

import numpy as np

from app.inference.model_registry import ModelUnavailableError
from app.inference.runtime import InferenceRuntime
from app.schemas.live import LiveChunkMessage
from app.services.live import (
    DisabledLiveInferenceProvider,
    LiveInferenceProvider,
    LiveInferenceUnavailableError,
    LiveProviderResult,
    LiveVoiceEvidence,
)
from app.services.quality import assess_quality, extract_voiced_audio
from app.settings import Settings


class ProductionB0LiveProvider:
    """Use the existing VAD and AASIST-L runtime without loading a second model or registry."""

    def __init__(self, runtime: InferenceRuntime, settings: Settings) -> None:
        self._runtime = runtime
        self._settings = settings

    @staticmethod
    def _pcm16_to_waveform(payload: bytes) -> np.ndarray:
        return np.frombuffer(payload, dtype="<i2").astype(np.float32) / 32768.0

    def _extract_voiced(self, payload: bytes) -> np.ndarray:
        if not self._runtime.ready:
            raise LiveInferenceUnavailableError("The production runtime is not ready.")
        waveform = self._pcm16_to_waveform(payload)
        try:
            segments = self._runtime.vad.detect(waveform, self._settings.canonical_sample_rate)
        except (ModelUnavailableError, ValueError, RuntimeError) as error:
            raise LiveInferenceUnavailableError("Live voice activity analysis is unavailable.") from error
        quality = assess_quality(waveform, segments, self._settings.canonical_sample_rate)
        voiced = extract_voiced_audio(waveform, segments, self._settings.canonical_sample_rate)
        if "EXTREME_CLIPPING" in quality.flags or "LOW_SNR_PROXY" in quality.flags:
            return np.empty(0, dtype=np.float32)
        return voiced

    def rolling_evidence(
        self, rolling_pcm: bytes, payload: bytes, chunk: LiveChunkMessage
    ) -> LiveVoiceEvidence:
        """Derive speech evidence from PCM; mock-only client metadata is deliberately ignored."""

        rolling_voiced = self._extract_voiced(rolling_pcm)
        new_voiced = self._extract_voiced(payload)
        return LiveVoiceEvidence(
            voiced_samples=int(rolling_voiced.size),
            new_voiced_samples=int(new_voiced.size),
            eligible=rolling_voiced.size >= self._settings.live_minimum_voiced_samples,
            provider_context=rolling_voiced,
        )

    def score(
        self, rolling_pcm: bytes, chunk: LiveChunkMessage, evidence: LiveVoiceEvidence
    ) -> LiveProviderResult:
        if not isinstance(evidence.provider_context, np.ndarray) or evidence.provider_context.size < self._settings.live_minimum_voiced_samples:
            raise LiveInferenceUnavailableError("Live B0 scoring was requested without eligible voiced evidence.")
        try:
            output = self._runtime.predict(evidence.provider_context)
        except (ModelUnavailableError, ValueError, RuntimeError) as error:
            raise LiveInferenceUnavailableError("Live B0 scoring is unavailable.") from error
        if output.model_sha256 is None:
            raise LiveInferenceUnavailableError("Live B0 model identity is unavailable.")
        return LiveProviderResult(
            spoof_probability=output.spoof_probability,
            model_version=output.model_version,
            model_sha256=output.model_sha256,
            execution_device=output.execution_device,
            raw_logits=output.raw_logits,
            windows_analysed=output.windows_analysed,
        )


def build_live_inference_provider(settings: Settings, runtime: InferenceRuntime) -> LiveInferenceProvider:
    """Keep real B0 live inference opt-in; disabled mode never invokes VAD or B0."""

    if not settings.live_inference_enabled:
        return DisabledLiveInferenceProvider()
    return ProductionB0LiveProvider(runtime, settings)
