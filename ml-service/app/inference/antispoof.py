from __future__ import annotations

import importlib
import math
import sys
from contextlib import nullcontext

import numpy as np
import torch

from app.inference.model_registry import ModelRegistry, ModelUnavailableError
from app.schemas.analysis import AntiSpoofOutput


class AASISTL:
    """AASIST-L adapter that only loads a source-pinned, checksum-verified checkpoint."""

    window_samples = 64_600
    minimum_voiced_samples = 24_000

    def __init__(
        self,
        registry: ModelRegistry,
        *,
        max_windows: int = 3,
        min_window_hop_samples: int = 16_000,
    ) -> None:
        if max_windows < 1:
            raise ValueError("max_windows must be at least one.")
        if min_window_hop_samples < 1:
            raise ValueError("min_window_hop_samples must be at least one.")
        self._registry = registry
        manifest_max_windows = int(registry.manifest["models"]["aasist_l"].get("max_windows", 3))
        self._max_windows = min(max_windows, manifest_max_windows)
        self._min_window_hop_samples = min_window_hop_samples
        self._model: torch.nn.Module | None = None
        self._device, self._runtime_note = self._select_initial_device()
        self._checkpoint_sha256: str | None = None
        self._autocast_enabled = self._device.type == "cuda"
        self._inference_precision = "fp16_autocast" if self._autocast_enabled else "fp32"

    @staticmethod
    def _select_initial_device() -> tuple[torch.device, str | None]:
        """Prefer CUDA, while keeping a diagnostic CPU fallback for local development."""

        try:
            if torch.cuda.is_available():
                # Prefer the demo GPU explicitly when a machine exposes multiple CUDA devices.
                for index in range(torch.cuda.device_count()):
                    if "RTX 5050" in torch.cuda.get_device_name(index).upper():
                        return torch.device(f"cuda:{index}"), None
                return torch.device("cuda:0"), None
        except (RuntimeError, OSError) as error:  # A broken CUDA runtime must not prevent CPU inference.
            return torch.device("cpu"), f"CUDA availability check failed; CPU fallback is active: {error}"
        return torch.device("cpu"), "CUDA is unavailable in this PyTorch runtime; CPU fallback is active."

    def _build_model(
        self, module: object, configuration: dict[str, object], state: object, device: torch.device
    ) -> torch.nn.Module:
        model = module.Model(configuration)  # type: ignore[attr-defined]
        model.load_state_dict(state, strict=True)  # type: ignore[arg-type]
        return model.to(device).eval()

    def _activate_cpu_fallback(self, reason: Exception | str) -> None:
        """Move the verified model to CPU after an unrecoverable CUDA load/inference failure."""

        self._device = torch.device("cpu")
        self._autocast_enabled = False
        self._inference_precision = "fp32"
        self._runtime_note = f"CUDA failed; CPU fallback is active: {reason}"
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _load(self) -> torch.nn.Module:
        if self._model is not None:
            return self._model
        artifact = self._registry.require_verified("aasist_l_checkpoint")
        source_root = self._registry.require_source_checkout("aasist_source").path
        model_file = source_root / "models" / "AASIST.py"
        if not model_file.is_file():
            raise ModelUnavailableError("Approved AASIST source is not present locally.")
        if str(source_root) not in sys.path:
            sys.path.insert(0, str(source_root))
        try:
            module = importlib.import_module("models.AASIST")
            configuration = self._registry.manifest["models"]["aasist_l"]["architecture"]
            # Keep checkpoint deserialization on host memory. It avoids a second GPU copy while
            # loading and preserves the verified `weights_only` boundary.
            state = torch.load(artifact.path, map_location="cpu", weights_only=True)
        except (ImportError, KeyError, RuntimeError, ValueError, AttributeError, OSError) as error:
            raise ModelUnavailableError(
                f"The approved AASIST-L source/checkpoint pair could not initialise: {error}"
            ) from error
        try:
            self._model = self._build_model(module, configuration, state, self._device)
        except (RuntimeError, OSError) as cuda_error:
            if self._device.type != "cuda":
                raise ModelUnavailableError(
                    f"The approved AASIST-L model could not be loaded on CPU: {cuda_error}"
                ) from cuda_error
            self._activate_cpu_fallback(cuda_error)
            try:
                self._model = self._build_model(module, configuration, state, self._device)
            except (RuntimeError, OSError) as cpu_error:
                raise ModelUnavailableError(
                    f"AASIST-L failed to load on CUDA ({cuda_error}) and CPU fallback ({cpu_error})."
                ) from cpu_error
        self._checkpoint_sha256 = artifact.sha256
        return self._model

    @property
    def execution_device(self) -> str:
        """Device selected from the locally installed PyTorch runtime."""

        return str(self._device)

    @property
    def runtime_note(self) -> str | None:
        return self._runtime_note

    def ensure_loaded(self) -> None:
        """Eagerly load the verified checkpoint during service startup."""

        self._load()

    def warmup(self) -> None:
        """Run one valid inference window so CUDA's first-forward cost happens at startup."""

        # Reuse `predict` so warm-up has precisely the same inference-mode, autocast,
        # and CUDA-to-CPU fallback behavior as a real request. The result is discarded.
        self.predict(np.zeros(self.window_samples, dtype=np.float32))

    def _forward_window(self, model: torch.nn.Module, window: np.ndarray) -> torch.Tensor:
        """Sequential reference helper retained for numerical regression tests."""

        return self._forward_windows(model, window[np.newaxis, :]).squeeze(0)

    def _forward_windows(self, model: torch.nn.Module, windows: np.ndarray) -> torch.Tensor:
        """Run one or more fixed-length windows in a single model forward pass."""

        tensor = torch.from_numpy(windows.astype(np.float32, copy=False))
        tensor = tensor.to(self._device, non_blocking=self._device.type == "cuda")
        autocast = (
            torch.autocast(device_type="cuda", dtype=torch.float16)
            if self._autocast_enabled
            else nullcontext()
        )
        with torch.inference_mode(), autocast:
            _, logits = model(tensor)
        return logits.float().cpu()

    def _predict_windows(self, model: torch.nn.Module, starts: np.ndarray, voiced_audio: np.ndarray) -> torch.Tensor:
        windows = np.stack([voiced_audio[start : start + self.window_samples] for start in starts])
        return self._forward_windows(model, windows).mean(dim=0)

    def _select_window_starts(self, voiced_audio_samples: int) -> np.ndarray:
        """Select well-separated, valid model windows without spending work on near-duplicates."""

        if voiced_audio_samples < self.window_samples:
            raise ValueError("Voiced audio is shorter than one AASIST-L inference window.")
        available = voiced_audio_samples - self.window_samples
        if available < self._min_window_hop_samples:
            return np.array([0], dtype=int)
        num_windows = min(1 + available // self._min_window_hop_samples, self._max_windows)
        return np.linspace(0, available, num=num_windows, dtype=int)

    def _prepare_voiced_audio(self, voiced_audio: np.ndarray) -> np.ndarray:
        """Admit at least 1.5 s of voiced audio and deterministically tile one short model window."""

        if voiced_audio.size < self.minimum_voiced_samples:
            raise ValueError("Voiced audio is shorter than the 1.5-second AASIST-L minimum.")
        if voiced_audio.size >= self.window_samples:
            return voiced_audio
        repeats = math.ceil(self.window_samples / voiced_audio.size)
        return np.tile(voiced_audio, repeats)[: self.window_samples]

    def predict(self, voiced_audio: np.ndarray) -> AntiSpoofOutput:
        model_audio = self._prepare_voiced_audio(voiced_audio)
        starts = self._select_window_starts(model_audio.size)
        model = self._load()
        try:
            averaged_logits = self._predict_windows(model, starts, model_audio)
        except RuntimeError as cuda_error:
            if self._device.type != "cuda":
                raise ModelUnavailableError(f"AASIST-L inference failed on CPU: {cuda_error}") from cuda_error
            # A model can load successfully but still fail later because of a CUDA driver, kernel,
            # or memory error. Retry all windows on CPU so evidence is never partially aggregated.
            self._activate_cpu_fallback(cuda_error)
            try:
                model = model.to(self._device).eval()
                averaged_logits = self._predict_windows(model, starts, model_audio)
            except RuntimeError as cpu_error:
                raise ModelUnavailableError(
                    f"AASIST-L inference failed on CUDA ({cuda_error}) and CPU fallback ({cpu_error})."
                ) from cpu_error
        probabilities = torch.softmax(averaged_logits, dim=0).numpy()
        # The official ASVspoof training labels map index 0 to spoof and index 1 to bonafide.
        return AntiSpoofOutput(
            model_id="clovaai/aasist:AASIST-L",
            model_version=str(self._registry.manifest["models"]["aasist_l"]["version"]),
            model_sha256=self._checkpoint_sha256,
            execution_device=self.execution_device,
            inference_precision=self._inference_precision,
            runtime_note=self.runtime_note,
            score_direction="softmax class 0 = spoof; class 1 = bonafide; presentation only until calibrated",
            raw_logits=[round(float(item), 6) for item in averaged_logits.detach().cpu().tolist()],
            spoof_probability=round(float(probabilities[0]), 6),
            bonafide_probability=round(float(probabilities[1]), 6),
            windows_analysed=int(starts.size),
        )
