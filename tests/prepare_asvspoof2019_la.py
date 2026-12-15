"""Build a VoxGuard evaluation manifest from the official ASVspoof 2019 LA release.

This script consumes only the official CM protocol files and unchanged FLAC files. It never
creates labels, new splits, or audio. Development trials are recorded as ``calibration`` and
official evaluation trials as ``held_out``; no calibration fit is performed here.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import soundfile as sf

OFFICIAL_SOURCE = "https://doi.org/10.7488/ds/2555"
LICENSE_REFERENCE = "https://opendatacommons.org/licenses/by/1.0/"
DATASET_NAME = "ASVspoof 2019 Logical Access (LA), official release v1"
PROTOCOL_NAMES = {
    "dev": "ASVspoof2019.LA.cm.dev.trl.txt",
    "eval": "ASVspoof2019.LA.cm.eval.trl.txt",
}
MANIFEST_SPLITS = {"dev": "calibration", "eval": "held_out"}


@dataclass(frozen=True)
class ProtocolTrial:
    speaker_id: str
    utterance_id: str
    attack_id: str
    label: str
    official_split: str
    protocol_file: str


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _decode_flac(path: Path) -> None:
    """Read every frame so a valid magic value cannot mask corrupt audio."""

    try:
        with sf.SoundFile(path) as audio:
            for _frames in audio.blocks(blocksize=65_536, dtype="int16", always_2d=True):
                pass
    except (OSError, RuntimeError, ValueError) as error:
        raise ValueError(f"unreadable or corrupt FLAC: {path}") from error


def parse_protocol(path: Path, official_split: str) -> list[ProtocolTrial]:
    """Parse the documented five-field official LA CM protocol format."""

    trials: list[ProtocolTrial] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        fields = line.split()
        if len(fields) != 5:
            raise ValueError(f"{path.name}:{line_number} does not contain five official protocol fields.")
        speaker_id, utterance_id, _environment_id, attack_id, label = fields
        if label not in {"bonafide", "spoof"}:
            raise ValueError(f"{path.name}:{line_number} has an invalid official label: {label}")
        if label == "bonafide" and attack_id != "-":
            raise ValueError(f"{path.name}:{line_number} gives an attack ID for a bonafide trial.")
        if label == "spoof" and not attack_id.startswith("A"):
            raise ValueError(f"{path.name}:{line_number} has an invalid spoof attack ID: {attack_id}")
        trials.append(ProtocolTrial(speaker_id, utterance_id, attack_id, label, official_split, path.name))
    return trials


def _audio_path(dataset_root: Path, trial: ProtocolTrial) -> Path:
    partition = f"ASVspoof2019_LA_{trial.official_split}"
    return dataset_root / partition / "flac" / f"{trial.utterance_id}.flac"


def _record(dataset_root: Path, trial: ProtocolTrial) -> tuple[dict[str, Any], str | None]:
    audio_path = _audio_path(dataset_root, trial)
    if not audio_path.is_file():
        return {}, f"missing file: {audio_path}"
    try:
        _decode_flac(audio_path)
    except ValueError as error:
        return {}, str(error)
    relative_path = audio_path.relative_to(dataset_root).as_posix()
    record: dict[str, Any] = {
        "id": trial.utterance_id,
        "path": relative_path,
        "sha256": sha256_file(audio_path),
        "label": trial.label,
        "category": "genuine" if trial.label == "bonafide" else "synthetic",
        "split": MANIFEST_SPLITS[trial.official_split],
        "source": DATASET_NAME,
        "license_or_consent": f"ODC-By 1.0; {LICENSE_REFERENCE}",
        "speaker_id": trial.speaker_id,
        "dataset": "ASVspoof2019-LA",
        "condition": "LA",
        "official_split": trial.official_split,
        "protocol_file": trial.protocol_file,
    }
    if trial.label == "spoof":
        record["attack_id"] = trial.attack_id
    return record, None


def _overlap(values_by_split: dict[str, set[str]]) -> dict[str, list[str]]:
    split_names = sorted(values_by_split)
    overlaps: dict[str, list[str]] = {}
    for index, left in enumerate(split_names):
        for right in split_names[index + 1 :]:
            shared = sorted(values_by_split[left] & values_by_split[right])
            if shared:
                overlaps[f"{left}__{right}"] = shared
    return overlaps


def build_manifest(dataset_root: Path, output_path: Path) -> dict[str, Any]:
    """Validate official dev/eval files and write the manifest plus leakage summary."""

    dataset_root = dataset_root.resolve()
    protocol_root = dataset_root / "ASVspoof2019_LA_cm_protocols"
    trials: list[ProtocolTrial] = []
    protocol_hashes: dict[str, str] = {}
    for split, protocol_name in PROTOCOL_NAMES.items():
        protocol_path = protocol_root / protocol_name
        if not protocol_path.is_file():
            raise FileNotFoundError(f"Official protocol is missing: {protocol_path}")
        trials.extend(parse_protocol(protocol_path, split))
        protocol_hashes[protocol_name] = sha256_file(protocol_path)

    records: list[dict[str, Any]] = []
    errors: list[str] = []
    for trial in trials:
        record, error = _record(dataset_root, trial)
        if error:
            errors.append(error)
        else:
            records.append(record)
    if errors:
        raise ValueError(f"Manifest generation stopped; {len(errors)} invalid files. First error: {errors[0]}")
    if len({record["id"] for record in records}) != len(records):
        raise ValueError("Official protocol contains duplicate utterance IDs across selected splits.")

    by_split: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        by_split[str(record["split"])].append(record)
    speakers_by_split = {
        split: {str(record["speaker_id"]) for record in split_records}
        for split, split_records in by_split.items()
    }
    attacks_by_split = {
        split: {str(record["attack_id"]) for record in split_records if "attack_id" in record}
        for split, split_records in by_split.items()
    }
    hashes: dict[str, list[str]] = defaultdict(list)
    for record in records:
        hashes[str(record["sha256"])].append(str(record["id"]))
    duplicate_hashes = {digest: identifiers for digest, identifiers in hashes.items() if len(identifiers) > 1}
    if duplicate_hashes:
        first_hash, first_identifiers = next(iter(duplicate_hashes.items()))
        raise ValueError(
            "Official selected partitions contain duplicate audio hashes: "
            f"{first_hash} for {', '.join(first_identifiers)}"
        )
    speaker_overlap = _overlap(speakers_by_split)
    if speaker_overlap:
        first_splits, first_speakers = next(iter(speaker_overlap.items()))
        raise ValueError(
            "Speaker leakage between official splits: "
            f"{first_splits} shares {', '.join(first_speakers)}"
        )
    output_path = output_path.resolve()
    dataset_root_relative = Path(os.path.relpath(dataset_root, output_path.parent)).as_posix()
    manifest = {
        "manifest_version": "1.0",
        "dataset_root": dataset_root_relative,
        "provenance": {
            "dataset": DATASET_NAME,
            "official_source": OFFICIAL_SOURCE,
            "license": "ODC-By 1.0",
            "license_reference": LICENSE_REFERENCE,
            "selection": "Official LA development and evaluation partitions only; training partition excluded.",
            "protocol_sha256": protocol_hashes,
        },
        "items": records,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return {
        "total_files": len(records),
        "bonafide_count": sum(record["label"] == "bonafide" for record in records),
        "spoof_count": sum(record["label"] == "spoof" for record in records),
        "split_counts": {split: len(split_records) for split, split_records in sorted(by_split.items())},
        "speaker_counts": {split: len(speakers) for split, speakers in sorted(speakers_by_split.items())},
        "attack_counts": {
            split: dict(sorted(Counter(str(record["attack_id"]) for record in split_records if "attack_id" in record).items()))
            for split, split_records in sorted(by_split.items())
        },
        "missing_or_corrupt_files": 0,
        "duplicate_hashes": duplicate_hashes,
        "speaker_overlap_between_splits": speaker_overlap,
        "attack_overlap_between_splits": _overlap(attacks_by_split),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset_root", type=Path, help="Official extracted ASVspoof2019_root/LA directory")
    parser.add_argument("--output", type=Path, default=Path("tests/manifests/asvspoof2019-la.json"))
    parser.add_argument("--summary", type=Path, default=Path("tests/reports/asvspoof2019-la-preparation.json"))
    args = parser.parse_args()

    summary = build_manifest(args.dataset_root, args.output)
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    args.summary.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileNotFoundError, ValueError) as error:
        raise SystemExit(f"Dataset preparation aborted: {error}") from error
