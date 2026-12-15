"""Temporary Phase 3D paired, same-recording padding experiment.

Short VAD-extracted audio cannot be accepted directly by AASIST-L.  Its reference therefore uses
the leading, naturally available 64,600-sample window of the *same original recording*.  This is
not a native voiced-audio score: it includes the recording's non-voiced regions and is retained
only as a clearly limited, paired experimental reference.
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
ML_SERVICE_ROOT = ROOT / "ml-service"
MANIFEST_PATH = ROOT / "tests" / "manifests" / "asvspoof2019-la.json"
OUTPUT_PATH = ROOT / "tests" / "evaluation" / "results" / "phase3d_paired_native_vs_padded.json"
SAMPLE_RATE = 16_000
WINDOW_SAMPLES = 64_600
SAMPLES_PER_LABEL = 100
CALIBRATION_SPLITS = {"calibration", "dev"}


def zero_pad_short_voiced_audio(voiced_audio: np.ndarray, *, window_samples: int = WINDOW_SAMPLES) -> np.ndarray:
    """Append float32 zeros to a short signal, preserving it once and only once."""

    source = np.asarray(voiced_audio, dtype=np.float32)
    if source.ndim != 1:
        raise ValueError("Voiced audio must be one-dimensional.")
    if source.size >= window_samples:
        raise ValueError("Only audio shorter than one AASIST-L window may be padded.")
    padded = np.zeros(window_samples, dtype=np.float32)
    padded[: source.size] = source
    return padded


def build_paired_record(
    *,
    item_id: str,
    label: str,
    voiced_samples: int,
    padded_output: Any,
    reference_output: Any,
) -> dict[str, Any]:
    """Keep both condition scores under one item ID so comparisons cannot cross recordings."""

    padded_score = float(padded_output.spoof_probability)
    reference_score = float(reference_output.spoof_probability)
    delta = padded_score - reference_score
    return {
        "item_id": item_id,
        "padded_item_id": item_id,
        "reference_item_id": item_id,
        "label": label,
        "voiced_duration_seconds": round(voiced_samples / SAMPLE_RATE, 6),
        "padded_spoof_probability": padded_score,
        "reference_spoof_probability": reference_score,
        "padded_input_samples": WINDOW_SAMPLES,
        "padded_minus_reference_delta": round(delta, 6),
        "absolute_score_delta": round(abs(delta), 6),
        "padded_raw_logits": padded_output.raw_logits,
        "reference_raw_logits": reference_output.raw_logits,
        "reference_condition": "leading_natural_original_waveform_window",
        "reference_input_samples": WINDOW_SAMPLES,
        "execution_device": padded_output.execution_device,
        "inference_precision": padded_output.inference_precision,
        "model_checkpoint_sha256": padded_output.model_sha256,
    }


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_audio_and_voiced(item: Any, manifest: Any, vad: Any) -> tuple[np.ndarray, np.ndarray]:
    audio_path = (manifest.dataset_root / item.path).resolve()
    if not audio_path.is_relative_to(manifest.dataset_root) or not audio_path.is_file():
        raise FileNotFoundError(f"Missing or unsafe manifest audio path: {item.id}")
    waveform, sample_rate = sf.read(str(audio_path), dtype="float32", always_2d=False)
    waveform = np.mean(waveform, axis=1, dtype=np.float32) if waveform.ndim > 1 else waveform
    waveform = np.asarray(waveform, dtype=np.float32)
    if sample_rate != SAMPLE_RATE:
        raise ValueError(f"Unexpected sample rate for {item.id}: {sample_rate}")

    from app.services.quality import extract_voiced_audio

    voiced_audio = extract_voiced_audio(waveform, vad.detect(waveform, SAMPLE_RATE), SAMPLE_RATE)
    return waveform, voiced_audio


def _select_paired_samples(manifest: Any, vad: Any) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Select short-voiced, same-recording pairs with a natural reference window available."""

    selected: list[dict[str, Any]] = []
    excluded_without_reference: dict[str, int] = defaultdict(int)
    for label in ("bonafide", "spoof"):
        label_selected: list[dict[str, Any]] = []
        candidates = sorted(
            (item for item in manifest.items if item.label == label and item.split in CALIBRATION_SPLITS),
            key=lambda item: item.id,
        )
        for item in candidates:
            waveform, voiced_audio = _read_audio_and_voiced(item, manifest, vad)
            if voiced_audio.size >= WINDOW_SAMPLES:
                continue
            if waveform.size < WINDOW_SAMPLES:
                excluded_without_reference[label] += 1
                continue
            label_selected.append({"item": item, "waveform": waveform, "voiced_audio": voiced_audio})
            if len(label_selected) == SAMPLES_PER_LABEL:
                break
        if len(label_selected) != SAMPLES_PER_LABEL:
            raise RuntimeError(
                f"Calibration split has only {len(label_selected)} short {label} recordings with a natural reference "
                f"window; {SAMPLES_PER_LABEL} are required."
            )
        selected.extend(label_selected)
    return selected, dict(excluded_without_reference)


def _condition_metrics(records: list[dict[str, Any]], score_key: str) -> dict[str, Any]:
    labels = [1 if record["label"] == "spoof" else 0 for record in records]
    scores = [float(record[score_key]) for record in records]
    if len(set(labels)) != 2:
        return {"status": "unavailable", "reason": "Both classes are required for ROC-AUC/EER."}

    from evaluation.metrics import eer, roc_auc

    eer_value, eer_threshold = eer(labels, scores)
    return {
        "status": "experimental_subset_only",
        "score_direction": "AASIST softmax class 0 = spoof-positive",
        "roc_auc": round(roc_auc(labels, scores), 6),
        "eer": round(eer_value, 6),
        "eer_threshold": round(eer_threshold, 6),
        "notice": "Not production performance; selected calibration subset only.",
    }


def _two_sided_sign_test_p_value(deltas: np.ndarray) -> float | None:
    nonzero = deltas[~np.isclose(deltas, 0.0)]
    if not nonzero.size:
        return None
    smaller_tail = min(int(np.sum(nonzero > 0)), int(np.sum(nonzero < 0)))
    probability = sum(math.comb(nonzero.size, index) for index in range(smaller_tail + 1)) / 2**nonzero.size
    return min(1.0, float(2 * probability))


def _paired_statistics(records: list[dict[str, Any]]) -> dict[str, dict[str, float | int | None]]:
    summary: dict[str, dict[str, float | int | None]] = {}
    for label in ("bonafide", "spoof"):
        rows = [record for record in records if record["label"] == label]
        padded = np.asarray([record["padded_spoof_probability"] for record in rows], dtype=float)
        reference = np.asarray([record["reference_spoof_probability"] for record in rows], dtype=float)
        deltas = padded - reference
        absolute_deltas = np.abs(deltas)
        summary[label] = {
            "count": len(rows),
            "mean_padded_score": round(float(np.mean(padded)), 6),
            "median_padded_score": round(float(np.median(padded)), 6),
            "mean_reference_score": round(float(np.mean(reference)), 6),
            "median_reference_score": round(float(np.median(reference)), 6),
            "mean_signed_delta": round(float(np.mean(deltas)), 6),
            "median_signed_delta": round(float(np.median(deltas)), 6),
            "mean_absolute_delta": round(float(np.mean(absolute_deltas)), 6),
            "median_absolute_delta": round(float(np.median(absolute_deltas)), 6),
            "positive_delta_count": int(np.sum(deltas > 0)),
            "negative_delta_count": int(np.sum(deltas < 0)),
            "zero_delta_count": int(np.sum(np.isclose(deltas, 0.0))),
            "two_sided_sign_test_p_value": _two_sided_sign_test_p_value(deltas),
        }
    return summary


def main() -> int:
    sys.path.insert(0, str(ML_SERVICE_ROOT))
    sys.path.insert(0, str(ROOT / "tests"))
    from app.inference.antispoof import AASISTL
    from app.inference.model_registry import ModelRegistry
    from app.inference.vad import SileroVAD
    from app.settings import get_settings
    from evaluation.offline_runner import load_manifest

    settings = get_settings()
    manifest = load_manifest(MANIFEST_PATH)
    registry = ModelRegistry(settings.model_manifest_path, settings.model_root)
    vad = SileroVAD(registry)
    detector = AASISTL(
        registry,
        max_windows=settings.max_inference_windows,
        min_window_hop_samples=settings.min_window_hop_samples,
    )
    vad.ensure_loaded()
    detector.ensure_loaded()
    selected, excluded_without_reference = _select_paired_samples(manifest, vad)

    records: list[dict[str, Any]] = []
    for index, entry in enumerate(selected, start=1):
        item = entry["item"]
        voiced_audio = entry["voiced_audio"]
        padded = zero_pad_short_voiced_audio(voiced_audio)
        # The short VAD-concatenated waveform has no valid AASIST-L window.  The reference is
        # a real, leading 64,600-sample window from this same recording, never repeated or padded.
        reference = entry["waveform"][:WINDOW_SAMPLES]
        padded_output = detector.predict(padded)
        reference_output = detector.predict(reference)
        records.append(
            build_paired_record(
                item_id=item.id,
                label=item.label,
                voiced_samples=voiced_audio.size,
                padded_output=padded_output,
                reference_output=reference_output,
            )
        )
        print(f"Scored paired record {index}/{len(selected)}: {item.id}")

    paired_statistics = _paired_statistics(records)
    result = {
        "experiment": "Phase 3D paired native/reference vs zero-padded short-voiced audio",
        "experimental": True,
        "generated_at": datetime.now(UTC).isoformat(),
        "notice": (
            "This temporary helper does not modify production inference, thresholds, calibration, settings, or policy. "
            "All metrics are experimental subset results, not production performance."
        ),
        "manifest": {"path": str(MANIFEST_PATH.relative_to(ROOT)), "sha256": _sha256_file(MANIFEST_PATH)},
        "selection": {
            "split": "calibration",
            "samples_per_label": SAMPLES_PER_LABEL,
            "criteria": "VAD-extracted voiced audio < 64,600 samples and original waveform >= 64,600 samples.",
        },
        "reference_limitation": (
            "AASIST-L rejects each short VAD-extracted voiced waveform. The paired reference is the leading "
            "naturally available 64,600-sample original-waveform window from the same recording, so it includes "
            "non-voiced audio and is not a native voiced-audio score."
        ),
        "runtime": {
            "execution_device": records[0]["execution_device"],
            "inference_precision": records[0]["inference_precision"],
            "model_checkpoint_sha256": registry.artifact("aasist_l_checkpoint").sha256,
        },
        "summary": {
            "selected_counts": {label: sum(record["label"] == label for record in records) for label in ("bonafide", "spoof")},
            "paired_comparisons_completed": len(records),
            "unavailable_reference_count": 0,
            "unavailable_reference_reason": "None among selected records; selection required a natural 64,600-sample reference window.",
            "short_candidates_excluded_without_natural_reference_window": excluded_without_reference,
            "paired_score_statistics": paired_statistics,
            "padded_metrics": _condition_metrics(records, "padded_spoof_probability"),
            "reference_metrics": _condition_metrics(records, "reference_spoof_probability"),
        },
        "records": records,
    }
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"Wrote {OUTPUT_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
