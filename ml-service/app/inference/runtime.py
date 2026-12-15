"""Process-lifetime model runtime kept outside individual API requests."""

from __future__ import annotations

from threading import Lock

import numpy as np

from app.inference.antispoof import AASISTL
from app.inference.model_registry import ModelRegistry, ModelUnavailableError
from app.inference.vad import SileroVAD
from app.schemas.analysis import AntiSpoofOutput


class InferenceRuntime:
    """Owns one verified VAD/detector pair and eagerly loads them at startup."""

    def __init__(
        self,
        registry: ModelRegistry,
        *,
        max_windows: int = 3,
        min_window_hop_samples: int = 16_000,
    ) -> None:
        self.registry = registry
        self.vad = SileroVAD(registry)
        self.detector = AASISTL(
            registry,
            max_windows=max_windows,
            min_window_hop_samples=min_window_hop_samples,
        )
        self.ready = False
        self.error: str | None = None
        self._warmup_attempted = False
        # A timed-out worker may keep running in the background. This lock prevents a
        # second request from competing for GPU memory until that worker actually ends.
        self._inference_lock = Lock()

    @property
    def execution_device(self) -> str:
        return self.detector.execution_device

    @property
    def manifest_version(self) -> str:
        try:
            return self.registry.version
        except ModelUnavailableError:
            return "unknown"

    @property
    def model_version(self) -> str:
        try:
            return str(self.registry.manifest["models"]["aasist_l"]["version"])
        except (KeyError, ModelUnavailableError):
            return "unknown"

    @property
    def diagnostic(self) -> str | None:
        """Expose a useful local-runtime diagnostic without marking a working CPU fallback unhealthy."""

        return self.error or self.detector.runtime_note

    def warmup(self) -> None:
        """Load and CUDA-warm verified local artifacts without hiding startup failures."""

        if self._warmup_attempted:
            return
        self._warmup_attempted = True
        try:
            self.vad.ensure_loaded()
            self.detector.ensure_loaded()
            self.detector.warmup()
        except ModelUnavailableError as error:
            self.error = str(error)
            return
        self.ready = True

    @property
    def status(self) -> dict[str, str | bool | None]:
        return {
            "status": "ready" if self.ready else "setup_required",
            "model_ready": self.ready,
            "model_name": "clovaai/aasist:AASIST-L",
            "model_version": self.model_version,
            "execution_device": self.execution_device,
            "detail": self.diagnostic,
        }

    def predict(self, voiced_audio: np.ndarray) -> AntiSpoofOutput:
        """Run one detector request at a time to bound GPU/CPU memory use."""

        with self._inference_lock:
            return self.detector.predict(voiced_audio)
