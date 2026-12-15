from __future__ import annotations

import math

import numpy as np

from app.schemas.analysis import QualityAssessment, VADSegment


def extract_voiced_audio(waveform: np.ndarray, segments: list[VADSegment], sample_rate: int) -> np.ndarray:
    pieces = [
        waveform[max(0, round(segment.start_seconds * sample_rate)) : min(waveform.size, round(segment.end_seconds * sample_rate))]
        for segment in segments
    ]
    return np.concatenate([piece for piece in pieces if piece.size]) if any(piece.size for piece in pieces) else np.empty(0, dtype=np.float32)


def assess_quality(waveform: np.ndarray, segments: list[VADSegment], sample_rate: int) -> QualityAssessment:
    """Return observable quality facts only; thresholds are gates, not fraud labels."""

    peak = float(np.max(np.abs(waveform))) if waveform.size else 0.0
    rms = float(np.sqrt(np.mean(np.square(waveform)))) if waveform.size else 0.0
    clipping_ratio = float(np.mean(np.abs(waveform) >= 0.99)) if waveform.size else 0.0
    voiced = extract_voiced_audio(waveform, segments, sample_rate)
    voiced_duration = voiced.size / sample_rate
    silence_ratio = max(0.0, min(1.0, 1 - (voiced.size / waveform.size))) if waveform.size else 1.0

    speech_rms = float(np.sqrt(np.mean(np.square(voiced)))) if voiced.size else 0.0
    mask = np.ones(waveform.size, dtype=bool)
    for segment in segments:
        mask[round(segment.start_seconds * sample_rate) : round(segment.end_seconds * sample_rate)] = False
    noise = waveform[mask]
    noise_rms = float(np.sqrt(np.mean(np.square(noise)))) if noise.size else 0.0
    snr_proxy = 20 * math.log10(speech_rms / max(noise_rms, 1e-8)) if speech_rms and noise_rms else None

    flags: list[str] = []
    if not segments:
        flags.append("NO_SPEECH_DETECTED")
    if clipping_ratio >= 0.05:
        flags.append("EXTREME_CLIPPING")
    if snr_proxy is not None and snr_proxy < 6:
        flags.append("LOW_SNR_PROXY")
    return QualityAssessment(
        voiced_duration_seconds=round(voiced_duration, 5),
        silence_ratio=round(silence_ratio, 5),
        peak=round(peak, 6),
        rms=round(rms, 6),
        clipping_ratio=round(clipping_ratio, 6),
        snr_proxy_db=round(snr_proxy, 3) if snr_proxy is not None else None,
        flags=flags,
    )
