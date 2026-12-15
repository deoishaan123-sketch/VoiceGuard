"""Manifest-driven, direct-runtime evaluation foundation.

The evaluator never calls the HTTP API and does not apply production risk policy. It retains the
source manifest label/metadata and records raw AASIST spoof scores (softmax index 0). Each file
uses the existing detector, including its selected-window GPU batching; cross-file batching is not
introduced because VAD produces variable-length voiced audio.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from app.inference.runtime import InferenceRuntime
    from app.settings import Settings

LABEL_TO_INT = {"bonafide": 0, "spoof": 1}
ALLOWED_CATEGORIES = {"genuine", "synthetic", "replay", "noisy", "compressed", "short"}
ALLOWED_SPLITS = {"development", "dev", "calibration", "held_out", "eval"}
REQUIRED_ITEM_FIELDS = {"id", "path", "sha256", "label", "category", "split", "source", "license_or_consent"}


class NoEvaluationDataError(ValueError):
    """Raised when a manifest has no items and therefore cannot produce metrics."""


@dataclass(frozen=True)
class EvaluationItem:
    id: str
    path: str
    sha256: str
    label: str
    category: str
    split: str
    source: str
    license_or_consent: str
    speaker_id: str | None = None
    attack_id: str | None = None
    attack_type: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class EvaluationManifest:
    path: Path
    dataset_root: Path
    items: tuple[EvaluationItem, ...]


@dataclass(frozen=True)
class PredictionRecord:
    item_id: str
    label: str
    split: str
    metadata: dict[str, Any]
    status: str
    spoof_score: float | None
    bonafide_score: float | None
    windows_analysed: int | None
    execution_device: str | None
    latency_ms: float

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _require_string(item: dict[str, Any], field_name: str) -> str:
    value = item.get(field_name)
    if not isinstance(value, str) or not value:
        raise ValueError(f"Manifest item '{item.get('id', '<unknown>')}' has an invalid {field_name}.")
    return value


def _parse_item(raw_item: object, identifiers: set[str]) -> EvaluationItem:
    if not isinstance(raw_item, dict):
        raise TypeError("Each manifest item must be an object.")
    missing = REQUIRED_ITEM_FIELDS - raw_item.keys()
    if missing:
        raise ValueError(f"Manifest item is missing: {', '.join(sorted(missing))}")
    item_id = _require_string(raw_item, "id")
    if item_id in identifiers:
        raise ValueError(f"Duplicate evaluation id: {item_id}")
    identifiers.add(item_id)
    label = _require_string(raw_item, "label")
    if label not in LABEL_TO_INT:
        raise ValueError(f"Invalid label for {item_id}: expected bonafide or spoof.")
    category = _require_string(raw_item, "category")
    if category not in ALLOWED_CATEGORIES:
        raise ValueError(f"Invalid category for {item_id}: {category}")
    split = _require_string(raw_item, "split")
    if split not in ALLOWED_SPLITS:
        raise ValueError(f"Invalid split for {item_id}: {split}")
    sha256 = _require_string(raw_item, "sha256")
    if len(sha256) != 64 or any(character not in "0123456789abcdefABCDEF" for character in sha256):
        raise ValueError(f"Invalid SHA-256 for {item_id}.")
    path = _require_string(raw_item, "path")
    if Path(path).is_absolute():
        raise ValueError(f"Evaluation path for {item_id} must be relative.")
    optional_fields = {"speaker_id", "attack_id", "attack_type"}
    for field_name in optional_fields:
        if field_name in raw_item and raw_item[field_name] is not None and not isinstance(raw_item[field_name], str):
            raise ValueError(f"Manifest item '{item_id}' has an invalid {field_name}.")
    known_fields = REQUIRED_ITEM_FIELDS | optional_fields
    return EvaluationItem(
        id=item_id,
        path=path,
        sha256=sha256,
        label=label,
        category=category,
        split=split,
        source=_require_string(raw_item, "source"),
        license_or_consent=_require_string(raw_item, "license_or_consent"),
        speaker_id=raw_item.get("speaker_id"),
        attack_id=raw_item.get("attack_id"),
        attack_type=raw_item.get("attack_type"),
        metadata={key: value for key, value in raw_item.items() if key not in known_fields},
    )


def load_manifest(path: Path) -> EvaluationManifest:
    """Load and validate a labelled evaluation manifest without accessing audio or models."""

    try:
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
    except (FileNotFoundError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"Evaluation manifest is missing or invalid: {path}") from error
    if not isinstance(payload, dict) or payload.get("manifest_version") != "1.0":
        raise ValueError("Manifest must declare manifest_version '1.0'.")
    items = payload.get("items")
    if not isinstance(items, list):
        raise TypeError("Manifest must contain an items array.")
    dataset_root_value = payload.get("dataset_root")
    if dataset_root_value is not None and (not isinstance(dataset_root_value, str) or not dataset_root_value):
        raise ValueError("Manifest dataset_root must be a non-empty relative path when provided.")
    if dataset_root_value is not None and Path(dataset_root_value).is_absolute():
        raise ValueError("Manifest dataset_root must be relative when provided.")
    manifest_path = path.resolve()
    dataset_root = (
        (manifest_path.parent / dataset_root_value).resolve()
        if dataset_root_value is not None
        else manifest_path.parent.parent.resolve()
    )
    identifiers: set[str] = set()
    return EvaluationManifest(
        path=manifest_path,
        dataset_root=dataset_root,
        items=tuple(_parse_item(item, identifiers) for item in items),
    )


def ensure_evaluation_data(manifest: EvaluationManifest) -> None:
    if not manifest.items:
        raise NoEvaluationDataError("NO EVALUATION DATA AVAILABLE")


class OfflineEvaluationRunner:
    """Run labelled files directly through canonical normalisation, VAD, and AASIST-L."""

    def __init__(self, settings: Settings | None = None, runtime: InferenceRuntime | None = None) -> None:
        self._settings = settings
        self._runtime = runtime

    def _audio_path(self, item: EvaluationItem, manifest: EvaluationManifest) -> Path:
        dataset_root = manifest.dataset_root
        audio_path = (dataset_root / item.path).resolve()
        if not audio_path.is_relative_to(dataset_root):
            raise ValueError(f"Evaluation path escapes the dataset root: {item.id}")
        return audio_path

    def run(self, manifest: EvaluationManifest) -> list[PredictionRecord]:
        ensure_evaluation_data(manifest)
        if self._settings is None or self._runtime is None:
            raise RuntimeError("Offline evaluation requires configured Settings and InferenceRuntime.")
        if not self._runtime.ready:
            raise RuntimeError("Offline evaluation runtime is not ready.")

        # Imported lazily so manifest validation and no-data CLI handling do not require the
        # production package or model dependencies to be loaded.
        from app.services.audio_normalize import decode_and_normalize
        from app.services.quality import extract_voiced_audio

        records: list[PredictionRecord] = []
        for item in manifest.items:
            audio_path = self._audio_path(item, manifest)
            if not audio_path.is_file():
                raise FileNotFoundError(f"Missing evaluation audio: {audio_path}")
            if sha256_file(audio_path).lower() != item.sha256.lower():
                raise ValueError(f"SHA-256 mismatch for {item.id}; inference was not started.")
            started = perf_counter()
            normalized = decode_and_normalize(
                audio_path.read_bytes(),
                audio_path.name,
                target_sample_rate=self._settings.canonical_sample_rate,
                maximum_duration_seconds=self._settings.max_source_duration_seconds,
                ffmpeg_path=self._settings.local_ffmpeg_path,
            )
            segments = self._runtime.vad.detect(normalized.waveform, self._settings.canonical_sample_rate)
            voiced_audio = extract_voiced_audio(
                normalized.waveform, segments, self._settings.canonical_sample_rate
            )
            metadata = {
                "category": item.category,
                "source": item.source,
                "license_or_consent": item.license_or_consent,
                "speaker_id": item.speaker_id,
                "attack_id": item.attack_id,
                "attack_type": item.attack_type,
                **item.metadata,
            }
            if voiced_audio.size < self._runtime.detector.window_samples:
                records.append(
                    PredictionRecord(
                        item_id=item.id,
                        label=item.label,
                        split=item.split,
                        metadata=metadata,
                        status="insufficient_voiced_audio",
                        spoof_score=None,
                        bonafide_score=None,
                        windows_analysed=None,
                        execution_device=self._runtime.execution_device,
                        latency_ms=round((perf_counter() - started) * 1000, 3),
                    )
                )
                continue
            output = self._runtime.predict(voiced_audio)
            records.append(
                PredictionRecord(
                    item_id=item.id,
                    label=item.label,
                    split=item.split,
                    metadata=metadata,
                    status="scored",
                    spoof_score=output.spoof_probability,
                    bonafide_score=output.bonafide_probability,
                    windows_analysed=output.windows_analysed,
                    execution_device=output.execution_device,
                    latency_ms=round((perf_counter() - started) * 1000, 3),
                )
            )
        return records


def scored_labels_and_scores(records: Iterable[PredictionRecord]) -> tuple[list[int], list[float]]:
    """Extract spoof-positive labels/scores and reject a run with no model evidence."""

    scored = [record for record in records if record.status == "scored" and record.spoof_score is not None]
    if not scored:
        raise NoEvaluationDataError("NO SCORED EVALUATION DATA AVAILABLE")
    return [LABEL_TO_INT[record.label] for record in scored], [float(record.spoof_score) for record in scored]
