from io import BytesIO

import numpy as np
import pytest
import soundfile as sf

from app.services.audio_normalize import (
    AudioDecodeError,
    FFmpegUnavailableError,
    decode_and_normalize,
    resolve_ffmpeg_executable,
)


def test_normalizer_returns_exactly_16khz_mono_pcm() -> None:
    source = np.column_stack(
        [
            np.linspace(-0.2, 0.2, 8_000, dtype=np.float32),
            np.linspace(0.2, -0.2, 8_000, dtype=np.float32),
        ]
    )
    payload = BytesIO()
    sf.write(payload, source, 8_000, format="WAV", subtype="FLOAT")

    normalized = decode_and_normalize(
        payload.getvalue(),
        "stereo-8khz.wav",
        target_sample_rate=16_000,
        maximum_duration_seconds=45,
        ffmpeg_path="ffmpeg-not-required-for-wav",
    )

    assert normalized.waveform.dtype == np.float32
    assert normalized.facts.original_channels == 2
    assert normalized.facts.canonical_sample_rate == 16_000
    assert normalized.facts.canonical_channels == 1
    assert normalized.waveform.size == 16_000


def test_normalizer_rejects_invalid_audio_payload() -> None:
    with pytest.raises(AudioDecodeError):
        decode_and_normalize(
            b"not an audio file",
            "invalid.wav",
            target_sample_rate=16_000,
            maximum_duration_seconds=45,
            ffmpeg_path="ffmpeg-not-required-for-wav",
        )


def test_ffmpeg_configuration_reports_actionable_error_when_unavailable(monkeypatch) -> None:
    monkeypatch.setattr("app.services.audio_normalize.shutil.which", lambda _: None)
    with pytest.raises(FFmpegUnavailableError, match="VOXGUARD_LOCAL_FFMPEG_PATH"):
        resolve_ffmpeg_executable("ffmpeg-not-installed")


def test_ffmpeg_configuration_uses_resolved_path(monkeypatch) -> None:
    monkeypatch.setattr("app.services.audio_normalize.shutil.which", lambda _: "C:/tools/ffmpeg.exe")
    assert resolve_ffmpeg_executable("ffmpeg") == "C:/tools/ffmpeg.exe"
