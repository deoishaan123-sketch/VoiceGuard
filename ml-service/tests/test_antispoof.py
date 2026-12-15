import numpy as np
import pytest
import torch

from app.inference.antispoof import AASISTL
from app.inference.model_registry import ModelRegistry
from app.settings import PROJECT_ROOT, Settings


def detector_for_windowing(*, max_windows: int = 3, min_window_hop_samples: int = 16_000) -> AASISTL:
    registry = ModelRegistry(PROJECT_ROOT / "models" / "MODEL_MANIFEST.json", PROJECT_ROOT / "models")
    return AASISTL(registry, max_windows=max_windows, min_window_hop_samples=min_window_hop_samples)


@pytest.mark.parametrize(
    ("audio_samples", "expected_starts"),
    [
        (64_600, [0]),
        (64_601, [0]),
        (64_768, [0]),
        (80_600, [0, 16_000]),
        (96_600, [0, 16_000, 32_000]),
    ],
)
def test_window_selection_uses_meaningfully_separated_valid_windows(
    audio_samples: int, expected_starts: list[int]
) -> None:
    detector = detector_for_windowing()
    starts = detector._select_window_starts(audio_samples)

    assert starts.tolist() == expected_starts
    assert starts.size <= 3
    assert all(0 <= start and start + detector.window_samples <= audio_samples for start in starts)
    assert all(hop >= 16_000 for hop in np.diff(starts))


def test_window_selection_rejects_audio_shorter_than_one_window() -> None:
    with pytest.raises(ValueError, match="shorter than one AASIST-L"):
        detector_for_windowing()._select_window_starts(64_599)


def test_short_audio_policy_uses_a_1_5_second_minimum() -> None:
    assert AASISTL.minimum_voiced_samples == 24_000
    assert Settings().min_voiced_duration_seconds == 1.5
    with pytest.raises(ValueError, match="1.5-second"):
        detector_for_windowing()._prepare_voiced_audio(np.zeros(23_999, dtype=np.float32))


def test_short_audio_policy_tiles_eligible_audio_deterministically() -> None:
    source = np.arange(24_000, dtype=np.float32)
    prepared = detector_for_windowing()._prepare_voiced_audio(source)

    assert prepared.shape == (64_600,)
    np.testing.assert_array_equal(prepared[:24_000], source)
    np.testing.assert_array_equal(prepared[24_000:48_000], source)
    assert prepared[-1] == source[(64_600 - 1) % source.size]


def test_window_selection_respects_configured_maximum() -> None:
    detector = detector_for_windowing(max_windows=2)
    starts = detector._select_window_starts(128_600)

    assert starts.tolist() == [0, 64_000]
    assert starts.size == 2


class RecordingBatchModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.batch_shapes: list[tuple[int, ...]] = []

    def forward(self, audio: torch.Tensor) -> tuple[None, torch.Tensor]:
        self.batch_shapes.append(tuple(audio.shape))
        logits = torch.stack((audio.mean(dim=1), audio.amax(dim=1)), dim=1)
        return None, logits


def bare_detector(device: str = "cpu") -> AASISTL:
    detector = object.__new__(AASISTL)
    detector._device = torch.device(device)
    detector._autocast_enabled = device == "cuda"
    detector._inference_precision = "fp16_autocast" if device == "cuda" else "fp32"
    return detector


@pytest.mark.parametrize("window_count", [1, 2, 3])
def test_batched_cpu_inference_sends_all_windows_in_one_forward_pass(window_count: int) -> None:
    detector = bare_detector()
    model = RecordingBatchModel()
    audio = np.linspace(-0.25, 0.5, window_count * AASISTL.window_samples, dtype=np.float32)
    starts = np.arange(window_count) * AASISTL.window_samples

    logits = detector._predict_windows(model, starts, audio)

    assert model.batch_shapes == [(window_count, AASISTL.window_samples)]
    assert logits.shape == (2,)


def test_batched_logits_match_sequential_reference_with_strict_tolerance() -> None:
    detector = bare_detector()
    model = RecordingBatchModel()
    audio = np.linspace(-0.25, 0.5, 96_600, dtype=np.float32)
    starts = np.array([0, 16_000, 32_000])

    sequential_logits = torch.stack(
        [detector._forward_window(model, audio[start : start + detector.window_samples]) for start in starts]
    ).mean(dim=0)
    batched_logits = detector._predict_windows(model, starts, audio)

    torch.testing.assert_close(batched_logits, sequential_logits, rtol=0, atol=0.005)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable in this PyTorch runtime")
def test_batched_cuda_inference_sends_all_windows_in_one_forward_pass() -> None:
    detector = bare_detector("cuda")
    model = RecordingBatchModel().to("cuda")
    audio = np.linspace(-0.25, 0.5, 96_600, dtype=np.float32)

    logits = detector._predict_windows(model, np.array([0, 16_000, 32_000]), audio)

    assert model.batch_shapes == [(3, AASISTL.window_samples)]
    assert logits.shape == (2,)


def test_cuda_inference_failure_retries_the_complete_batch_on_cpu(monkeypatch) -> None:
    """A CUDA failure must not leave a partial multi-window aggregate behind."""

    detector = bare_detector("cuda")
    registry = ModelRegistry(PROJECT_ROOT / "models" / "MODEL_MANIFEST.json", PROJECT_ROOT / "models")
    detector._registry = registry
    detector._max_windows = 3
    detector._min_window_hop_samples = 16_000
    detector._checkpoint_sha256 = "0" * 64
    detector._runtime_note = None
    model = RecordingBatchModel()
    calls: list[tuple[str, tuple[int, ...]]] = []

    monkeypatch.setattr(detector, "_load", lambda: model)

    def fail_on_cuda_then_return_logits(_model: torch.nn.Module, windows: np.ndarray) -> torch.Tensor:
        calls.append((detector._device.type, tuple(windows.shape)))
        if detector._device.type == "cuda":
            raise RuntimeError("simulated CUDA failure")
        return torch.tensor([[0.25, 0.75]], dtype=torch.float32).repeat(windows.shape[0], 1)

    monkeypatch.setattr(detector, "_forward_windows", fail_on_cuda_then_return_logits)

    result = detector.predict(np.zeros(96_600, dtype=np.float32))

    assert calls == [
        ("cuda", (3, AASISTL.window_samples)),
        ("cpu", (3, AASISTL.window_samples)),
    ]
    assert result.execution_device == "cpu"
    assert result.inference_precision == "fp32"
    assert result.windows_analysed == 3
    assert result.runtime_note and "CPU fallback is active" in result.runtime_note


def test_verified_aasist_l_produces_real_two_class_evidence() -> None:
    """Exercise the pinned checkpoint rather than fabricating a detector response."""

    registry = ModelRegistry(PROJECT_ROOT / "models" / "MODEL_MANIFEST.json", PROJECT_ROOT / "models")
    detector = AASISTL(registry)
    result = detector.predict(np.zeros(detector.window_samples, dtype=np.float32))

    assert result.model_id == "clovaai/aasist:AASIST-L"
    assert result.model_sha256 == registry.require_verified("aasist_l_checkpoint").sha256
    assert result.windows_analysed == 1
    assert len(result.raw_logits) == 2
    assert abs(result.spoof_probability + result.bonafide_probability - 1) <= 1e-6
    assert result.execution_device in {"cpu", "cuda:0"}


def test_warmup_uses_one_valid_zero_window(monkeypatch) -> None:
    detector = object.__new__(AASISTL)
    captured: list[np.ndarray] = []

    monkeypatch.setattr(detector, "predict", lambda audio: captured.append(audio))
    detector.warmup()

    assert len(captured) == 1
    assert captured[0].shape == (AASISTL.window_samples,)
    assert captured[0].dtype == np.float32
    assert not captured[0].any()
