"""Build a deterministic LA DEV-only duration stress set without model inference."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any


ROBUSTNESS_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROBUSTNESS_ROOT / "configs" / "duration_stress_config.json"
TARGET_SAMPLE_RATE = 16_000
VALID_LABELS = {"bonafide", "spoof"}


@dataclass(frozen=True)
class SourceItem:
    utterance_id: str
    speaker_id: str
    attack_family: str | None
    ground_truth_label: str
    audio_path: Path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_config(path: Path) -> dict[str, Any]:
    try:
        config = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"Invalid duration-stress configuration: {path}") from error
    if not isinstance(config, dict):
        raise TypeError("Configuration must be a JSON object.")
    if config.get("source", {}).get("split") != "dev":
        raise ValueError("Duration stress data may use ASVspoof2019 LA DEV only.")
    if config.get("frozen_checkpoint_sha256") != "3d286968f17aaeedb9c89f6f8cafc07be1881dddb0f72153b704cf812e420985":
        raise ValueError("Configuration must identify the declared frozen checkpoint SHA256.")
    return config


def resolve(config_path: Path, value: str) -> Path:
    return (config_path.parent / value).resolve()


def soundfile_dependencies() -> tuple[Any, Any]:
    try:
        import numpy as np
        import soundfile as sf
    except ImportError as error:
        raise RuntimeError("Use the existing ml-service environment with Numpy and SoundFile installed.") from error
    return np, sf


def load_dev_items(protocol: Path, audio_directory: Path) -> list[SourceItem]:
    """Read only the official LA DEV CM protocol and its DEV FLAC directory."""

    if "eval" in str(protocol).lower() or "eval" in str(audio_directory).lower():
        raise ValueError("Refusing any ASVspoof evaluation path.")
    if not protocol.is_file() or not audio_directory.is_dir():
        raise FileNotFoundError("LA DEV protocol or DEV FLAC directory is unavailable.")
    items: list[SourceItem] = []
    for number, line in enumerate(protocol.read_text(encoding="utf-8").splitlines(), start=1):
        fields = line.split()
        if len(fields) != 5 or fields[4] not in VALID_LABELS:
            raise ValueError(f"Malformed LA DEV protocol row {number}: {line!r}")
        speaker, utterance, _unused, attack, label = fields
        attack_family = None if attack == "-" else attack
        if label == "bonafide" and attack_family is not None:
            raise ValueError(f"Unexpected bonafide attack family at protocol row {number}.")
        items.append(SourceItem(utterance, speaker, attack_family, label, audio_directory / f"{utterance}.flac"))
    return items


def rank(seed: int, *parts: str) -> str:
    return hashlib.sha256(":".join((str(seed), *parts)).encode()).hexdigest()


def long_enough(item: SourceItem, minimum_samples: int, sf: Any) -> bool:
    info = sf.info(item.audio_path)
    return info.samplerate == TARGET_SAMPLE_RATE and info.channels == 1 and info.frames >= minimum_samples


def stratified_select(
    candidates: list[SourceItem],
    count: int,
    seed: int,
    category: str,
    minimum_samples: int,
    sf: Any,
) -> list[SourceItem]:
    """Round-robin speakers, then use a fixed hash rank within each speaker."""

    pools: dict[str, list[SourceItem]] = defaultdict(list)
    for item in candidates:
        pools[item.speaker_id].append(item)
    speakers = sorted(pools, key=lambda speaker: rank(seed, category, "speaker", speaker))
    for speaker in speakers:
        pools[speaker].sort(key=lambda item: rank(seed, category, item.utterance_id))
    selected: list[SourceItem] = []
    indices = {speaker: 0 for speaker in speakers}
    while len(selected) < count:
        progressed = False
        for speaker in speakers:
            pool = pools[speaker]
            while indices[speaker] < len(pool):
                item = pool[indices[speaker]]
                indices[speaker] += 1
                if long_enough(item, minimum_samples, sf):
                    selected.append(item)
                    progressed = True
                    break
            if len(selected) == count:
                return selected
        if not progressed:
            break
    raise RuntimeError(f"Only {len(selected)} eligible {category} sources were available; need {count}.")


def select_sources(items: list[SourceItem], config: dict[str, Any], sf: Any) -> list[SourceItem]:
    durations = [float(value) for value in config["durations_seconds"]]
    minimum_samples = round(max(durations) * TARGET_SAMPLE_RATE)
    seed = int(config["seed"])
    bonafide_count = int(config["selection"]["bonafide_count"])
    per_attack_count = int(config["selection"]["spoof_per_attack_family"])
    selected = stratified_select(
        [item for item in items if item.ground_truth_label == "bonafide"],
        bonafide_count,
        seed,
        "bonafide",
        minimum_samples,
        sf,
    )
    expected_families = list(config["selection"]["attack_families"])
    available_families = sorted({item.attack_family for item in items if item.attack_family})
    if available_families != expected_families:
        raise ValueError(f"Unexpected DEV attack families: {available_families}")
    for family in expected_families:
        selected.extend(stratified_select(
            [item for item in items if item.ground_truth_label == "spoof" and item.attack_family == family],
            per_attack_count,
            seed,
            family,
            minimum_samples,
            sf,
        ))
    if len({item.utterance_id for item in selected}) != len(selected):
        raise RuntimeError("Selected source IDs are not unique.")
    return selected


def highest_energy_window(waveform: Any, target_samples: int, np: Any, frame_samples: int) -> tuple[Any, int]:
    """Same highest-energy contiguous-window method as build_dev_stress_set.py."""

    if waveform.size < target_samples:
        raise ValueError("Selected source is shorter than a requested generated duration.")
    starts = list(range(0, waveform.size - target_samples + 1, frame_samples))
    if starts[-1] != waveform.size - target_samples:
        starts.append(waveform.size - target_samples)
    energy = np.square(waveform, dtype=np.float64)
    prefix = np.concatenate(([0.0], np.cumsum(energy, dtype=np.float64)))
    start = max(starts, key=lambda value: (float(prefix[value + target_samples] - prefix[value]), -value))
    return waveform[start : start + target_samples], int(start)


def variant_seed(base_seed: int, utterance_id: str, transform_id: str) -> int:
    return int.from_bytes(hashlib.sha256(f"{base_seed}:{utterance_id}:{transform_id}".encode()).digest()[:8], "big")


def relative_path(path: Path, base: Path) -> str:
    return Path(os.path.relpath(path.resolve(), base.resolve())).as_posix()


def write_audio(path: Path, waveform: Any, sample_rate: int, sf: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, waveform, sample_rate, subtype="PCM_16")
    info = sf.info(path)
    if info.samplerate != sample_rate or info.channels != 1 or info.frames != waveform.size:
        raise RuntimeError(f"Generated audio is not readable with its expected format: {path}")


def write_manifest(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows), encoding="utf-8", newline="\n")


def validate_manifest(path: Path, sf: Any) -> dict[str, Any]:
    seen: set[tuple[str, str, str]] = set()
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    duration_counts: Counter[str] = Counter()
    for row in rows:
        key = (row["source_utterance_id"], row["condition"], row["transform_id"])
        if key in seen:
            raise ValueError(f"Duplicate source/condition/transform tuple: {key}")
        seen.add(key)
        if row["ground_truth_label"] not in VALID_LABELS or row["split"] != "dev":
            raise ValueError(f"Invalid label or non-DEV row: {row.get('utterance_id')}")
        audio_path = (path.parent / row["audio_path"]).resolve()
        source_path = (path.parent / row["source_audio_path"]).resolve()
        if not audio_path.is_file() or not source_path.is_file():
            raise FileNotFoundError(f"Missing source/generated audio for {row['utterance_id']}")
        info = sf.info(audio_path)
        parameters = row["transformation_parameters"]
        if info.samplerate != TARGET_SAMPLE_RATE or info.channels != 1 or info.frames != parameters["generated_samples"]:
            raise ValueError(f"Generated duration/readability mismatch: {row['utterance_id']}")
        if parameters["generated_duration_seconds"] != info.frames / info.samplerate:
            raise ValueError(f"Generated duration metadata mismatch: {row['utterance_id']}")
        if sha256(source_path) != row["source_sha256"] or sha256(audio_path) != row["generated_sha256"]:
            raise ValueError(f"Hash mismatch: {row['utterance_id']}")
        duration_counts[f"{parameters['target_duration_seconds']:.2f}"] += 1
    return {"rows": len(rows), "duration_counts": dict(sorted(duration_counts.items())), "manifest_sha256": sha256(path)}


def build(config_path: Path) -> dict[str, Any]:
    config = read_config(config_path)
    np, sf = soundfile_dependencies()
    source_root = resolve(config_path, config["source"]["root"])
    protocol = source_root / config["source"]["dev_protocol"]
    audio_directory = source_root / config["source"]["dev_audio_directory"]
    generated_root = resolve(config_path, config["output"]["generated_audio_root"])
    manifest_path = resolve(config_path, config["output"]["manifest"])
    sources = select_sources(load_dev_items(protocol, audio_directory), config, sf)
    rows: list[dict[str, Any]] = []
    for item in sources:
        waveform, sample_rate = sf.read(item.audio_path, dtype="float32", always_2d=False)
        if sample_rate != TARGET_SAMPLE_RATE or waveform.ndim != 1:
            raise ValueError(f"Expected mono 16 kHz DEV audio: {item.audio_path}")
        source_hash = sha256(item.audio_path)
        source_relative = relative_path(item.audio_path, manifest_path.parent)
        for duration in [float(value) for value in config["durations_seconds"]]:
            samples = round(duration * sample_rate)
            transform_id = f"energy_window_{duration:.2f}s"
            generated, start_sample = highest_energy_window(
                waveform, samples, np, int(config["energy_frame_samples"])
            )
            target = generated_root / f"{item.utterance_id}__{transform_id}.wav"
            write_audio(target, generated, sample_rate, sf)
            generated_relative = relative_path(target, manifest_path.parent)
            seed = variant_seed(int(config["seed"]), item.utterance_id, transform_id)
            rows.append({
                "utterance_id": f"{item.utterance_id}__{transform_id}",
                "source_utterance_id": item.utterance_id,
                "audio_path": generated_relative,
                "source_audio_path": source_relative,
                "generated_audio_path": generated_relative,
                "ground_truth_label": item.ground_truth_label,
                "condition": "DURATION_STRESS",
                "transform_id": transform_id,
                "attack_family": item.attack_family,
                "speaker_id": item.speaker_id,
                "dataset_name": "ASVspoof2019 LA",
                "split": "dev",
                "device": None,
                "environment": None,
                "source_sha256": source_hash,
                "generated_sha256": sha256(target),
                "notes": "DEV-only deterministic highest-energy contiguous-window duration stress variant; no VAD or model was run.",
                "transformation_parameters": {
                    "operation": "highest_energy_window",
                    "target_duration_seconds": duration,
                    "generated_duration_seconds": samples / sample_rate,
                    "generated_samples": samples,
                    "selected_start_sample": start_sample,
                    "energy_frame_samples": int(config["energy_frame_samples"]),
                    "deterministic_seed": seed,
                    "selection_seed": int(config["seed"]),
                },
            })
    rows.sort(key=lambda row: (row["source_utterance_id"], row["transform_id"]))
    write_manifest(manifest_path, rows)
    validation = validate_manifest(manifest_path, sf)
    return {
        "selected_source_count": len(sources),
        "class_counts": dict(sorted(Counter(item.ground_truth_label for item in sources).items())),
        "speaker_count": len({item.speaker_id for item in sources}),
        "attack_family_counts": dict(sorted(Counter(item.attack_family or "bonafide" for item in sources).items())),
        "generated_file_count": len(rows),
        "validation": validation,
    }


def validate(config_path: Path) -> dict[str, Any]:
    config = read_config(config_path)
    _np, sf = soundfile_dependencies()
    manifest_path = resolve(config_path, config["output"]["manifest"])
    return {"validation": validate_manifest(manifest_path, sf)}


def main() -> int:
    parser = argparse.ArgumentParser(description="Build or validate deterministic ASVspoof2019 LA DEV duration stress data.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--build", action="store_true", help="Build DEV-only transformed audio and manifest, then validate.")
    group.add_argument("--validate", action="store_true", help="Validate existing duration-stress artifacts only.")
    args = parser.parse_args()
    report = build(args.config.resolve()) if args.build else validate(args.config.resolve())
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileNotFoundError, OSError, RuntimeError, TypeError, ValueError) as error:
        print(f"Duration-stress build aborted: {error}", file=sys.stderr)
        raise SystemExit(2) from error
