"""Build and validate a deterministic ASVspoof2019 LA DEV stress set.

This is data-preparation infrastructure only. It reads the LA development CM
protocol/audio and writes transformed audio solely below robustness/generated_audio.
It never imports or invokes AASIST, VAD, training code, or an evaluation split.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SCRIPT_PATH = Path(__file__).resolve()
ROBUSTNESS_ROOT = SCRIPT_PATH.parents[1]
EXPERIMENT_ROOT = ROBUSTNESS_ROOT.parent
PROJECT_ROOT = EXPERIMENT_ROOT.parents[1]
DEFAULT_CONFIG = ROBUSTNESS_ROOT / "configs" / "dev_stress_config.json"
VALID_LABELS = {"bonafide", "spoof"}
TARGET_SAMPLE_RATE = 16_000


@dataclass(frozen=True)
class SourceItem:
    utterance_id: str
    speaker_id: str
    attack_family: str | None
    ground_truth_label: str
    audio_path: Path


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_config(path: Path) -> dict[str, Any]:
    try:
        config = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"Invalid configuration: {path}") from error
    if not isinstance(config, dict):
        raise TypeError("Configuration must be a JSON object.")
    required = {"seed", "source", "selection", "noise", "codec", "short", "output"}
    if missing := required.difference(config):
        raise ValueError(f"Configuration is missing: {sorted(missing)}")
    if config["source"].get("split") != "dev":
        raise ValueError("Only ASVspoof2019 LA DEV is permitted for this stress-set builder.")
    return config


def _resolve(config_path: Path, configured_path: str) -> Path:
    return (config_path.parent / configured_path).resolve()


def _load_dev_protocol(protocol_path: Path, audio_root: Path) -> list[SourceItem]:
    """Read only the official LA DEV protocol (never the eval protocol)."""

    if "eval" in str(protocol_path).lower() or "eval" in str(audio_root).lower():
        raise ValueError("Refusing any path that references an ASVspoof evaluation split.")
    if not protocol_path.is_file() or not audio_root.is_dir():
        raise FileNotFoundError("Official LA DEV protocol or FLAC directory is missing.")
    items: list[SourceItem] = []
    for line_number, line in enumerate(protocol_path.read_text(encoding="utf-8").splitlines(), start=1):
        fields = line.split()
        if len(fields) != 5 or fields[4] not in VALID_LABELS:
            raise ValueError(f"Malformed DEV protocol row {line_number}: {line!r}")
        speaker_id, utterance_id, _unused, attack, label = fields
        attack_family = None if attack == "-" else attack
        if label == "bonafide" and attack_family is not None:
            raise ValueError(f"Bonafide DEV row unexpectedly has attack metadata: {line!r}")
        items.append(SourceItem(utterance_id, speaker_id, attack_family, label, audio_root / f"{utterance_id}.flac"))
    if len({item.utterance_id for item in items}) != len(items):
        raise ValueError("DEV protocol has duplicate utterance IDs.")
    return items


def _soundfile() -> tuple[Any, Any]:
    try:
        import numpy as np
        import soundfile as sf
    except ImportError as error:
        raise RuntimeError("This builder requires the existing ml-service SoundFile/Numpy environment.") from error
    return np, sf


def _is_long_enough(item: SourceItem, samples: int, sf: Any) -> bool:
    info = sf.info(item.audio_path)
    return info.samplerate == TARGET_SAMPLE_RATE and info.frames >= samples and info.channels == 1


def _pick_eligible(candidates: list[SourceItem], required_samples: int, rng: random.Random, sf: Any) -> SourceItem:
    ordered = sorted(candidates, key=lambda item: item.utterance_id)
    rng.shuffle(ordered)
    for item in ordered:
        if _is_long_enough(item, required_samples, sf):
            return item
    raise RuntimeError("No selected DEV candidate has the required two-second mono 16 kHz duration.")


def select_sources(items: list[SourceItem], config: dict[str, Any], sf: Any) -> list[SourceItem]:
    """Select six bonafide and one sample from each DEV attack family across speakers."""

    seed = int(config["seed"])
    required_samples = int(max(config["short"]["durations_seconds"]) * TARGET_SAMPLE_RATE)
    speakers = sorted({item.speaker_id for item in items})
    rng = random.Random(seed)
    rng.shuffle(speakers)
    bonafide_count = int(config["selection"]["bonafide_count"])
    if bonafide_count < 2 or bonafide_count > len(speakers):
        raise ValueError("selection.bonafide_count must select multiple available speakers.")
    selected: list[SourceItem] = []
    for speaker_id in speakers[:bonafide_count]:
        selected.append(_pick_eligible(
            [item for item in items if item.speaker_id == speaker_id and item.ground_truth_label == "bonafide"],
            required_samples, rng, sf,
        ))
    families = sorted({item.attack_family for item in items if item.ground_truth_label == "spoof" and item.attack_family})
    expected_families = list(config["selection"]["attack_families"])
    if families != expected_families:
        raise ValueError(f"DEV attack-family metadata differs from configured expectation: {families}")
    for index, family in enumerate(families):
        preferred_speaker = speakers[(bonafide_count + index) % len(speakers)]
        candidates = [item for item in items if item.attack_family == family and item.speaker_id == preferred_speaker]
        if not candidates:
            candidates = [item for item in items if item.attack_family == family]
        selected.append(_pick_eligible(candidates, required_samples, rng, sf))
    if len({item.utterance_id for item in selected}) != len(selected):
        raise RuntimeError("Selection unexpectedly contains duplicate source utterances.")
    return selected


def _relative_to_manifest(path: Path, manifest_directory: Path) -> str:
    return Path(os.path.relpath(path.resolve(), manifest_directory.resolve())).as_posix()


def _base_row(item: SourceItem, manifest_dir: Path, source_sha: str) -> dict[str, Any]:
    source_path = _relative_to_manifest(item.audio_path, manifest_dir)
    return {
        "source_utterance_id": item.utterance_id,
        "ground_truth_label": item.ground_truth_label,
        "attack_family": item.attack_family,
        "speaker_id": item.speaker_id,
        "dataset_name": "ASVspoof2019 LA",
        "split": "dev",
        "device": None,
        "environment": None,
        "source_audio_path": source_path,
        "source_sha256": source_sha,
    }


def _write_audio(path: Path, data: Any, sample_rate: int, sf: Any, *, format_name: str | None = None, subtype: str | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    kwargs: dict[str, Any] = {"subtype": subtype or "PCM_16"}
    if format_name:
        kwargs["format"] = format_name
    sf.write(path, data, sample_rate, **kwargs)
    info = sf.info(path)
    if info.samplerate != sample_rate or info.frames != len(data) or info.channels != 1:
        raise RuntimeError(f"Generated audio failed readability validation: {path}")


def _read_mono(item: SourceItem, sf: Any) -> tuple[Any, int]:
    waveform, rate = sf.read(item.audio_path, dtype="float32", always_2d=False)
    if rate != TARGET_SAMPLE_RATE or getattr(waveform, "ndim", 1) != 1:
        raise ValueError(f"Expected mono 16 kHz LA DEV audio: {item.audio_path}")
    return waveform, rate


def _variant_seed(base_seed: int, utterance_id: str, transform_id: str) -> int:
    text = f"{base_seed}:{utterance_id}:{transform_id}".encode()
    return int.from_bytes(hashlib.sha256(text).digest()[:8], "big")


def _short_window(waveform: Any, target_samples: int, np: Any, frame_samples: int) -> tuple[Any, int]:
    """Choose a deterministic highest-energy contiguous window as a voiced-content proxy."""

    if waveform.size < target_samples:
        raise ValueError("Source waveform is too short for the requested short condition.")
    starts = list(range(0, waveform.size - target_samples + 1, frame_samples))
    if starts[-1] != waveform.size - target_samples:
        starts.append(waveform.size - target_samples)
    energy = np.square(waveform, dtype=np.float64)
    prefix = np.concatenate(([0.0], np.cumsum(energy, dtype=np.float64)))
    best_start = max(starts, key=lambda start: (float(prefix[start + target_samples] - prefix[start]), -start))
    return waveform[best_start : best_start + target_samples], int(best_start)


def _add_noise(waveform: Any, snr_db: float, seed: int, np: Any) -> tuple[Any, dict[str, float | int]]:
    signal_rms = float(np.sqrt(np.mean(np.square(waveform, dtype=np.float64))))
    if signal_rms <= 0:
        raise ValueError("Cannot add SNR-controlled noise to a silent source waveform.")
    noise = np.random.default_rng(seed).standard_normal(waveform.size).astype(np.float32)
    noise_rms = float(np.sqrt(np.mean(np.square(noise, dtype=np.float64))))
    scaled_noise = noise * (signal_rms / (10 ** (snr_db / 20)) / noise_rms)
    mixed = waveform + scaled_noise
    peak = float(np.max(np.abs(mixed)))
    peak_scale = min(1.0, 0.99 / peak) if peak else 1.0
    mixed = (mixed * peak_scale).astype(np.float32)
    achieved_snr = 20 * math.log10(signal_rms / float(np.sqrt(np.mean(np.square(scaled_noise, dtype=np.float64)))))
    return mixed, {"snr_db_requested": snr_db, "snr_db_achieved_pre_quantization": achieved_snr, "noise_seed": seed, "peak_before_scale": peak, "peak_scale": peak_scale, "peak_limit": 0.99}


def _write_manifest(path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows), encoding="utf-8", newline="\n")


def _validate_manifest(path: Path, sf: Any) -> dict[str, Any]:
    seen: set[tuple[str, str, str]] = set()
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    for row in rows:
        key = (row["source_utterance_id"], row["condition"], row["transform_id"])
        if key in seen:
            raise ValueError(f"Duplicate source/condition/transform ID in {path}: {key}")
        seen.add(key)
        if row["ground_truth_label"] not in VALID_LABELS:
            raise ValueError(f"Invalid label in {path}: {row['ground_truth_label']}")
        audio_path = (path.parent / row["audio_path"]).resolve()
        if not audio_path.is_file():
            raise FileNotFoundError(f"Manifest audio is missing: {audio_path}")
        info = sf.info(audio_path)
        if info.frames <= 0 or info.samplerate <= 0:
            raise ValueError(f"Manifest audio is unreadable: {audio_path}")
        if row["condition"] == "CLEAN" and row["audio_path"] != row["source_audio_path"]:
            raise ValueError("CLEAN rows must reference the original source path without copying it.")
        if row["source_sha256"] != _sha256((path.parent / row["source_audio_path"]).resolve()):
            raise ValueError(f"Source SHA256 mismatch in {path}: {row['source_utterance_id']}")
        if row["transformed_sha256"] != _sha256(audio_path):
            raise ValueError(f"Transformed SHA256 mismatch in {path}: {row['utterance_id']}")
    return {"manifest": str(path), "rows": len(rows), "sha256": _sha256(path)}


def _validate_manifests(paths: list[Path], sf: Any) -> list[dict[str, Any]]:
    """Validate each manifest and the required source/condition/transform uniqueness globally."""

    reports = [_validate_manifest(path, sf) for path in paths]
    seen: set[tuple[str, str, str]] = set()
    for path in paths:
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            key = (row["source_utterance_id"], row["condition"], row["transform_id"])
            if key in seen:
                raise ValueError(f"Duplicate source/condition/transform ID across manifests: {key}")
            seen.add(key)
    return reports


def build(config_path: Path) -> dict[str, Any]:
    config = _read_config(config_path)
    np, sf = _soundfile()
    source_root = _resolve(config_path, config["source"]["root"])
    protocol_path = source_root / config["source"]["dev_protocol"]
    audio_root = source_root / config["source"]["dev_audio_directory"]
    generated_root = _resolve(config_path, config["output"]["generated_audio_root"])
    manifest_dir = _resolve(config_path, config["output"]["manifest_root"])
    manifest_dir.mkdir(parents=True, exist_ok=True)
    sources = select_sources(_load_dev_protocol(protocol_path, audio_root), config, sf)
    source_hashes = {item.utterance_id: _sha256(item.audio_path) for item in sources}
    manifests: dict[str, list[dict[str, Any]]] = {"clean": [], "noise": [], "codec": [], "short": []}
    for item in sources:
        waveform, rate = _read_mono(item, sf)
        base = _base_row(item, manifest_dir, source_hashes[item.utterance_id])
        source_relative = base["source_audio_path"]
        manifests["clean"].append({
            **base, "utterance_id": item.utterance_id, "audio_path": source_relative,
            "transformed_audio_path": source_relative, "transformed_sha256": source_hashes[item.utterance_id],
            "condition": "CLEAN", "transform_id": "original", "notes": "Original official LA DEV FLAC; unchanged.",
            "transformation_parameters": {"operation": "identity", "seed": int(config["seed"])},
        })
        for snr_db in config["noise"]["snr_db"]:
            transform_id = f"gaussian_snr_{int(snr_db)}db"
            seed = _variant_seed(int(config["seed"]), item.utterance_id, transform_id)
            noisy, parameters = _add_noise(waveform, float(snr_db), seed, np)
            target = generated_root / "noise" / f"{item.utterance_id}__{transform_id}.wav"
            _write_audio(target, noisy, rate, sf)
            relative = _relative_to_manifest(target, manifest_dir)
            manifests["noise"].append({
                **base, "utterance_id": f"{item.utterance_id}__{transform_id}", "audio_path": relative,
                "transformed_audio_path": relative, "transformed_sha256": _sha256(target), "condition": "NOISE",
                "transform_id": transform_id, "notes": "Deterministic Gaussian background-noise stress variant.",
                "transformation_parameters": {"operation": "additive_gaussian_noise", **parameters},
            })
        codec = config["codec"]
        if codec.get("enabled"):
            if codec["format"] not in sf.available_formats() or codec["subtype"] not in sf.available_subtypes(codec["format"]):
                raise RuntimeError("Configured local codec capability is unavailable.")
            transform_id = str(codec["transform_id"])
            target = generated_root / "codec" / f"{item.utterance_id}__{transform_id}.{codec['extension']}"
            _write_audio(target, waveform, rate, sf, format_name=codec["format"], subtype=codec["subtype"])
            relative = _relative_to_manifest(target, manifest_dir)
            manifests["codec"].append({
                **base, "utterance_id": f"{item.utterance_id}__{transform_id}", "audio_path": relative,
                "transformed_audio_path": relative, "transformed_sha256": _sha256(target), "condition": "CODEC",
                "transform_id": transform_id, "notes": "Local libsndfile WAV mu-law encode/decode stress variant.",
                "transformation_parameters": {"operation": "encode_wav_mulaw", "format": codec["format"], "subtype": codec["subtype"], "library": f"soundfile {sf.__version__}"},
            })
        for duration in config["short"]["durations_seconds"]:
            target_samples = round(float(duration) * rate)
            transform_id = f"energy_window_{duration:.1f}s"
            shortened, start_sample = _short_window(waveform, target_samples, np, int(config["short"]["energy_frame_samples"]))
            target = generated_root / "short" / f"{item.utterance_id}__{transform_id}.wav"
            _write_audio(target, shortened, rate, sf)
            relative = _relative_to_manifest(target, manifest_dir)
            manifests["short"].append({
                **base, "utterance_id": f"{item.utterance_id}__{transform_id}", "audio_path": relative,
                "transformed_audio_path": relative, "transformed_sha256": _sha256(target), "condition": "SHORT",
                "transform_id": transform_id, "notes": "Highest-energy contiguous waveform window; this is a deterministic voiced-content proxy, not a VAD measurement.",
                "transformation_parameters": {"operation": "highest_energy_window", "target_duration_seconds": target_samples / rate, "resulting_samples": target_samples, "resulting_duration_seconds": target_samples / rate, "start_sample": start_sample, "energy_frame_samples": int(config["short"]["energy_frame_samples"]), "selection_seed": int(config["seed"])},
            })
    manifest_paths = {name: manifest_dir / f"dev_stress_{name}.jsonl" for name in manifests}
    for name, rows in manifests.items():
        _write_manifest(manifest_paths[name], rows)
    validation = _validate_manifests(list(manifest_paths.values()), sf)
    return {
        "source_utterances": len(sources),
        "class_counts": dict(sorted(Counter(item.ground_truth_label for item in sources).items())),
        "speaker_count": len({item.speaker_id for item in sources}),
        "attack_family_counts": dict(sorted(Counter(item.attack_family or "bonafide" for item in sources).items())),
        "condition_counts": {name.upper(): len(rows) for name, rows in manifests.items()},
        "generated_audio_count": sum(len(rows) for name, rows in manifests.items() if name != "clean"),
        "codec_available": bool(config["codec"].get("enabled")),
        "validation": validation,
    }


def validate(config_path: Path) -> dict[str, Any]:
    config = _read_config(config_path)
    _np, sf = _soundfile()
    manifest_dir = _resolve(config_path, config["output"]["manifest_root"])
    paths = [manifest_dir / f"dev_stress_{name}.jsonl" for name in ("clean", "noise", "codec", "short")]
    return {"validation": _validate_manifests(paths, sf)}


def main() -> int:
    parser = argparse.ArgumentParser(description="Build deterministic ASVspoof2019 LA DEV robustness stress manifests.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--build", action="store_true", help="Build transformed DEV-only audio, manifests, and validate them.")
    mode.add_argument("--validate", action="store_true", help="Validate existing manifests/audio only.")
    args = parser.parse_args()
    report = build(args.config.resolve()) if args.build else validate(args.config.resolve())
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileNotFoundError, OSError, RuntimeError, TypeError, ValueError) as error:
        print(f"DEV stress-set build aborted: {error}", file=sys.stderr)
        raise SystemExit(2) from error
