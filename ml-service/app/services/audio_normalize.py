from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torchaudio.functional as audio_functional

from app.schemas.analysis import PreprocessingFacts

# Formats that are commonly produced by browsers/mobile devices and require FFmpeg when
# libsndfile cannot decode them. Invalid WAV/FLAC uploads should remain generic decode errors.
FFMPEG_FALLBACK_SUFFIXES = {".webm", ".mp3", ".m4a", ".aac", ".ogg"}


class AudioDecodeError(ValueError):
    """Raised when a media payload cannot safely be decoded to canonical PCM."""


class FFmpegUnavailableError(AudioDecodeError):
    """Raised when a compressed format needs FFmpeg but no configured executable is usable."""


class AudioDurationError(ValueError):
    """Raised when decoded media falls outside the configured duration envelope."""


@dataclass(frozen=True)
class NormalizedAudio:
    waveform: np.ndarray
    facts: PreprocessingFacts


def _read_with_soundfile(path: Path) -> tuple[np.ndarray, int]:
    try:
        audio, sample_rate = sf.read(path, always_2d=True, dtype="float32")
    except RuntimeError as error:
        raise AudioDecodeError(str(error)) from error
    if audio.size == 0 or sample_rate <= 0:
        raise AudioDecodeError("The file contains no decodable audio.")
    return audio, sample_rate


def resolve_ffmpeg_executable(configured_path: str) -> str:
    """Resolve the explicitly configured FFmpeg executable without downloading anything."""

    configured = Path(configured_path).expanduser()
    if configured.is_file():
        return str(configured.resolve())
    resolved = shutil.which(configured_path)
    if resolved:
        return resolved
    raise FFmpegUnavailableError(
        "FFmpeg is required to decode this audio format. Install a trusted FFmpeg distribution and "
        "set VOXGUARD_LOCAL_FFMPEG_PATH to its executable path, or add FFmpeg to PATH."
    )


def _decode_with_ffmpeg(source: Path, destination: Path, ffmpeg_path: str) -> None:
    command = [
        resolve_ffmpeg_executable(ffmpeg_path),
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(source),
        "-map",
        "a:0",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-f",
        "wav",
        "-y",
        str(destination),
    ]
    try:
        completed = subprocess.run(command, capture_output=True, text=True, timeout=20, check=False)
    except FileNotFoundError as error:
        raise FFmpegUnavailableError(
            "FFmpeg is required to decode this audio format. Install a trusted FFmpeg distribution and "
            "set VOXGUARD_LOCAL_FFMPEG_PATH to its executable path, or add FFmpeg to PATH."
        ) from error
    except subprocess.TimeoutExpired as error:
        raise AudioDecodeError("Audio decoding exceeded the local time limit.") from error
    if completed.returncode != 0:
        raise AudioDecodeError("FFmpeg could not decode the selected audio file.")


def decode_and_normalize(
    payload: bytes,
    filename: str,
    *,
    target_sample_rate: int,
    maximum_duration_seconds: float,
    ffmpeg_path: str,
) -> NormalizedAudio:
    """Decode untrusted media then return exactly 16 kHz, mono float32 PCM.

    `soundfile` handles lossless formats directly; FFmpeg is invoked without a shell only for
    browser-recorded or compressed formats. The original upload always remains a temporary file.
    """

    suffix = Path(filename).suffix.lower() or ".bin"
    source_path: Path | None = None
    wav_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(prefix="voxguard-", suffix=suffix, delete=False) as source_file:
            source_file.write(payload)
            source_path = Path(source_file.name)
        try:
            audio, sample_rate = _read_with_soundfile(source_path)
        except AudioDecodeError:
            if suffix not in FFMPEG_FALLBACK_SUFFIXES:
                raise
            with tempfile.NamedTemporaryFile(prefix="voxguard-normalized-", suffix=".wav", delete=False) as wav_file:
                wav_path = Path(wav_file.name)
            _decode_with_ffmpeg(source_path, wav_path, ffmpeg_path)
            audio, sample_rate = _read_with_soundfile(wav_path)

        original_channels = int(audio.shape[1])
        source_duration = float(audio.shape[0] / sample_rate)
        if source_duration <= 0:
            raise AudioDecodeError("The file contains no audio duration.")
        if source_duration > maximum_duration_seconds:
            raise AudioDurationError(f"Audio exceeds the {maximum_duration_seconds:g}-second limit.")

        mono = np.mean(audio, axis=1, dtype=np.float32)
        if not np.isfinite(mono).all():
            raise AudioDecodeError("Decoded audio contains invalid samples.")
        mono = np.clip(mono, -1.0, 1.0)
        if sample_rate != target_sample_rate:
            signal = torch.from_numpy(mono).unsqueeze(0)
            mono = audio_functional.resample(signal, sample_rate, target_sample_rate).squeeze(0).numpy()
        facts = PreprocessingFacts(
            original_sample_rate=sample_rate,
            original_channels=original_channels,
            source_duration_seconds=round(source_duration, 5),
            canonical_sample_rate=target_sample_rate,
            canonical_channels=1,
            canonical_samples=int(mono.size),
        )
        return NormalizedAudio(waveform=mono.astype(np.float32, copy=False), facts=facts)
    finally:
        for path in (source_path, wav_path):
            if path:
                try:
                    os.remove(path)
                except FileNotFoundError:
                    pass
