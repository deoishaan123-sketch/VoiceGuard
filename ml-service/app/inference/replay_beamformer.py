from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass

import numpy as np
import torch

from app.inference.model_registry import ModelRegistry, ModelUnavailableError
from app.inference.replay_beamformer_arch import AudioDeepFakeDetectionModel


@dataclass(frozen=True)
class ReplayModelOutput:
    replay_probability: float
    genuine_probability: float
    raw_logits: tuple[float, float]
    execution_device: str
    inference_precision: str
    model_sha256: str


class ReplayBeamformer:
    """Verified 2-channel ReMASC beamformer replay model."""

    sample_rate = 44_100
    channels = 2
    window_samples = 44_100
    n_fft = 2048
    hop_length = 1024
    hidden_dim = 64

    def __init__(self, registry: ModelRegistry) -> None:
        self._registry = registry
        self._model: torch.nn.Module | None = None
        self._device, self._runtime_note = self._select_initial_device()
        self._checkpoint_sha256: str | None = None
        self._autocast_enabled = False

    @staticmethod
    def _select_initial_device() -> tuple[torch.device, str | None]:
        try:
            if torch.cuda.is_available():
                for index in range(torch.cuda.device_count()):
                    if "RTX 5050" in torch.cuda.get_device_name(index).upper():
                        return torch.device(f"cuda:{index}"), None
                return torch.device("cuda:0"), None
        except (RuntimeError, OSError) as error:
            return torch.device("cpu"), f"CUDA availability check failed; CPU fallback is active: {error}"
        return torch.device("cpu"), "CUDA is unavailable; CPU fallback is active."

    @property
    def execution_device(self) -> str:
        return str(self._device)

    @property
    def runtime_note(self) -> str | None:
        return self._runtime_note

    @property
    def inference_precision(self) -> str:
        return "fp32"

    @property
    def model_version(self) -> str:
        try:
            return str(self._registry.manifest["models"]["replay_beamformer_2ch_v1"]["version"])
        except (KeyError, ModelUnavailableError):
            return "unknown"

    def _build_model(self, device: torch.device) -> torch.nn.Module:
        model = AudioDeepFakeDetectionModel(
            input_channels=self.channels,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            fs=self.sample_rate,
        )
        return model.to(device).eval()

    def _load(self) -> torch.nn.Module:
        if self._model is not None:
            return self._model

        artifact = self._registry.require_verified("replay_beamformer_2ch_v1")
        try:
            checkpoint = torch.load(
                artifact.path,
                map_location="cpu",
                weights_only=False,
            )
            if not isinstance(checkpoint, dict) or not isinstance(checkpoint.get("model_state"), dict):
                raise TypeError("Replay checkpoint does not contain a model_state dictionary.")

            model = self._build_model(self._device)
            model.load_state_dict({(key.removeprefix("model.")): value for key, value in checkpoint["model_state"].items()}, strict=True)
            self._model = model
            self._checkpoint_sha256 = artifact.sha256
            return model
        except (KeyError, RuntimeError, ValueError, OSError, TypeError) as error:
            if self._device.type != "cuda":
                raise ModelUnavailableError(
                    f"The approved replay checkpoint could not initialise on CPU: {error}"
                ) from error

            self._device = torch.device("cpu")
            self._runtime_note = f"CUDA failed; CPU fallback is active: {error}"
            try:
                model = self._build_model(self._device)
                model.load_state_dict({(key.removeprefix("model.")): value for key, value in checkpoint["model_state"].items()}, strict=True)
                self._model = model
                self._checkpoint_sha256 = artifact.sha256
                return model
            except (RuntimeError, OSError, KeyError, TypeError) as cpu_error:
                raise ModelUnavailableError(
                    f"Replay model failed on CUDA ({error}) and CPU fallback ({cpu_error})."
                ) from cpu_error

    def ensure_loaded(self) -> None:
        self._load()

    def warmup(self) -> None:
        waveform = np.zeros(
            (self.channels, self.window_samples),
            dtype=np.float32,
        )
        self.predict_window(waveform)

    def predict_window(self, waveform: np.ndarray) -> ReplayModelOutput:
        array = np.asarray(waveform, dtype=np.float32)

        if array.ndim != 2 or array.shape[0] != self.channels:
            raise ValueError(
                f"Replay model expects waveform shape ({self.channels}, samples); got {array.shape}."
            )
        if array.shape[1] != self.window_samples:
            raise ValueError(
                f"Replay model expects exactly {self.window_samples} samples; got {array.shape[1]}."
            )

        if not np.isfinite(array).all():
            raise ValueError("Replay waveform contains non-finite values.")

        peak = float(np.max(np.abs(array)))
        if peak > 0.0:
            array = array / peak

        model = self._load()

        tensor = torch.from_numpy(array).unsqueeze(0).to(
            self._device,
            non_blocking=self._device.type == "cuda",
        )

        try:
            autocast = (
                torch.autocast(device_type="cuda", dtype=torch.float16)
                if self._autocast_enabled
                else nullcontext()
            )
            with torch.inference_mode(), autocast:
                logits, _, _ = model(tensor)

            if self._device.type == "cuda":
                torch.cuda.synchronize()

        except RuntimeError as cuda_error:
            if self._device.type != "cuda":
                raise ModelUnavailableError(
                    f"Replay inference failed on CPU: {cuda_error}"
                ) from cuda_error

            self._device = torch.device("cpu")
            self._runtime_note = f"CUDA failed; CPU fallback is active: {cuda_error}"
            model = model.to(self._device).eval()
            tensor = tensor.to(self._device)

            try:
                with torch.inference_mode():
                    logits, _, _ = model(tensor)
            except RuntimeError as cpu_error:
                raise ModelUnavailableError(
                    f"Replay inference failed on CUDA ({cuda_error}) and CPU fallback ({cpu_error})."
                ) from cpu_error

        probabilities = torch.softmax(logits.float(), dim=1)[0].cpu().numpy()

        return ReplayModelOutput(
            replay_probability=float(probabilities[1]),
            genuine_probability=float(probabilities[0]),
            raw_logits=(float(logits[0, 0].cpu()), float(logits[0, 1].cpu())),
            execution_device=self.execution_device,
            inference_precision=self.inference_precision,
            model_sha256=self._checkpoint_sha256 or "unknown",
        )
