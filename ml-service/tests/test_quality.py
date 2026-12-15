import numpy as np

from app.schemas.analysis import VADSegment
from app.services.quality import assess_quality, extract_voiced_audio


def test_extract_voiced_audio_uses_vad_boundaries() -> None:
    waveform = np.arange(100, dtype=np.float32)
    segments = [
        VADSegment(start_seconds=0.01, end_seconds=0.03),
        VADSegment(start_seconds=0.05, end_seconds=0.06),
    ]
    voiced = extract_voiced_audio(waveform, segments, sample_rate=1_000)
    assert voiced.tolist() == list(range(10, 30)) + list(range(50, 60))


def test_quality_flags_absent_speech_without_classifying_it() -> None:
    quality = assess_quality(np.zeros(16_000, dtype=np.float32), [], sample_rate=16_000)
    assert quality.voiced_duration_seconds == 0
    assert quality.silence_ratio == 1
    assert "NO_SPEECH_DETECTED" in quality.flags
    assert "EXTREME_CLIPPING" not in quality.flags
