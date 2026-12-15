from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torchaudio.functional as audio_functional


class ReplayAudioDecodeError(ValueError):
    """Raised when replay audio cannot be decoded or normalized safely."""


class ReplayAudioDurationError(ValueError):
    """Raised when replay audio exceeds the configured duration limit."""


class ReplayAudioChannelsError(ValueError):
    """Raised when the source does not provide the required two channels."""


FFMPEG_FALLBACK_SUFFIXES = {".webm", ".mp3", ".m4a", ".aac", ".ogg"}


def _read_with_soundfile(path: Path) -> tuple[np.ndarray, int]:
    try:
        audio, sample_rate = sf.read(path, always_2d=True, dtype="float32")
    except RuntimeError as error:
        raise ReplayAudioDecodeError(str(error)) from error

    if audio.size == 0 or sample_rate <= 0:
        raise ReplayAudioDecodeError("The file contains no decodable audio.")

    return audio, sample_rate


def _resolve_ffmpeg(path: str) -> str:
    configured = Path(path).expanduser()
    if configured.is_file():
        return str(configured.resolve())

    resolved = shutil.which(path)
    if resolved:
        return resolved

    raise ReplayAudioDecodeError(
        "FFmpeg is required to decode this replay audio format."
    )


def _decode_with_ffmpeg(
    source: Path,
    destination: Path,
    ffmpeg_path: str,
) -> None:
    command = [
        _resolve_ffmpeg(ffmpeg_path),
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(source),
        "-map",
        "a:0",
        "-f",
        "wav",
        "-y",
        str(destination),
    ]

    try:
        completed = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
    except subprocess.TimeoutExpired as error:
        raise ReplayAudioDecodeError(
            "Replay audio decoding exceeded the local time limit."
        ) from error

    if completed.returncode != 0:
        raise ReplayAudioDecodeError(
            "FFmpeg could not decode the replay audio file."
        )


def decode_replay_audio(
    payload: bytes,
    filename: str,
    *,
    target_sample_rate: int = 44_100,
    required_channels: int = 2,
    maximum_duration_seconds: float = 45.0,
    ffmpeg_path: str = "ffmpeg",
) -> tuple[np.ndarray, float]:
    """Decode replay audio while preserving the required two-channel signal.

    Returns:
        waveform: float32 array shaped (2, samples), preserving channel order.
        duration_seconds: decoded source duration before resampling.
    """

    if required_channels != 2:
        raise ValueError("The replay beamformer currently requires exactly 2 channels.")

    suffix = Path(filename).suffix.lower() or ".bin"
    source_path: Path | None = None
    wav_path: Path | None = None

    try:
        with tempfile.NamedTemporaryFile(
            prefix="voxguard-replay-",
            suffix=suffix,
            delete=False,
        ) as source_file:
            source_file.write(payload)
            source_path = Path(source_file.name)

        try:
            audio, sample_rate = _read_with_soundfile(source_path)
        except ReplayAudioDecodeError:
            if suffix not in FFMPEG_FALLBACK_SUFFIXES:
                raise

            with tempfile.NamedTemporaryFile(
                prefix="voxguard-replay-decoded-",
                suffix=".wav",
                delete=False,
            ) as wav_file:
                wav_path = Path(wav_file.name)

            _decode_with_ffmpeg(source_path, wav_path, ffmpeg_path)
            audio, sample_rate = _read_with_soundfile(wav_path)

        if audio.shape[1] != required_channels:
            raise ReplayAudioChannelsError(
                f"Replay inference requires exactly {required_channels} channels; "
                f"the upload contains {audio.shape[1]}."
            )

        duration_seconds = float(audio.shape[0] / sample_rate)

        if duration_seconds <= 0:
            raise ReplayAudioDecodeError("The file contains no audio duration.")

        if duration_seconds > maximum_duration_seconds:
            raise ReplayAudioDurationError(
                f"Audio exceeds the {maximum_duration_seconds:g}-second limit."
            )

        channels = np.asarray(audio.T, dtype=np.float32)

        if not np.isfinite(channels).all():
            raise ReplayAudioDecodeError(
                "Decoded replay audio contains invalid samples."
            )

        channels = np.clip(channels, -1.0, 1.0)

        if sample_rate != target_sample_rate:
            tensor = torch.from_numpy(channels)
            channels = (
                audio_functional.resample(
                    tensor,
                    sample_rate,
                    target_sample_rate,
                )
                .numpy()
                .astype(np.float32, copy=False)
            )

        return channels, duration_seconds

    finally:
        for path in (source_path, wav_path):
            if path:
                try:
                    os.remove(path)
                except FileNotFoundError:
                    pass
