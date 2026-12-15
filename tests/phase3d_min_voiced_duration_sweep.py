"""Read-only Phase 3D diagnostic for the AASIST-L minimum voiced-duration gate.

This experiment deliberately does not pad, repeat, or otherwise transform short voiced audio.
Consequently, thresholds below AASIST-L's 64,600-sample input requirement can increase VAD
coverage, but cannot create additional native model scores.
"""

from __future__ import annotations

import hashlib
import json
import sys
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
ML_SERVICE_ROOT = ROOT / "ml-service"
MANIFEST_PATH = ROOT / "tests" / "manifests" / "asvspoof2019-la.json"
OUTPUT_PATH = ROOT / "tests" / "evaluation" / "results" / "phase3d_min_voiced_duration_sweep.json"
SAMPLE_RATE = 16_000
WINDOW_SAMPLES = 64_600
SAMPLE_PER_LABEL = 500
THRESHOLDS_SECONDS = (0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0375)


def threshold_samples(seconds: float) -> int:
    """Translate an exact 16 kHz duration gate into a minimum sample count."""

    return round(seconds * SAMPLE_RATE)


def coverage_summary(records: list[dict[str, Any]], minimum_samples: int) -> dict[str, Any]:
    """Compute label-specific VAD coverage without running model inference."""

    labels = ("bonafide", "spoof")
    per_label: dict[str, dict[str, float | int]] = {}
    total_covered = 0
    for label in labels:
        rows = [record for record in records if record["label"] == label]
        covered = sum(int(record["voiced_samples"]) >= minimum_samples for record in rows)
        total = len(rows)
        total_covered += covered
        coverage_percentage = (covered / total * 100) if total else 0.0
        per_label[label] = {
            "total_samples": total,
            "samples_meeting_threshold": covered,
            "coverage_percentage": round(coverage_percentage, 3),
            "rejected_insufficient_percentage": round(100 - coverage_percentage, 3),
        }
    total = len(records)
    bonafide_coverage = float(per_label["bonafide"]["coverage_percentage"])
    spoof_coverage = float(per_label["spoof"]["coverage_percentage"])
    return {
        "per_label": per_label,
        "overall_coverage_percentage": round(total_covered / total * 100, 3) if total else 0.0,
        "bonafide_to_spoof_coverage_ratio": round(bonafide_coverage / spoof_coverage, 6)
        if spoof_coverage
        else None,
        "bonafide_minus_spoof_coverage_percentage_points": round(bonafide_coverage - spoof_coverage, 3),
    }


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_voiced_audio(item: Any, manifest: Any, vad: Any) -> tuple[np.ndarray, float, int]:
    audio_path = (manifest.dataset_root / item.path).resolve()
    if not audio_path.is_relative_to(manifest.dataset_root) or not audio_path.is_file():
        raise FileNotFoundError(f"Missing or unsafe manifest audio path: {item.id}")
    waveform, sample_rate = sf.read(str(audio_path), dtype="float32", always_2d=False)
    waveform = np.mean(waveform, axis=1, dtype=np.float32) if waveform.ndim > 1 else waveform
    waveform = np.asarray(waveform, dtype=np.float32)
    if sample_rate != SAMPLE_RATE:
        raise ValueError(f"Unexpected sample rate for {item.id}: {sample_rate}")

    from app.services.quality import extract_voiced_audio

    segments = vad.detect(waveform, SAMPLE_RATE)
    return extract_voiced_audio(waveform, segments, SAMPLE_RATE), waveform.size / SAMPLE_RATE, len(segments)


def _metric_summary(scored: list[dict[str, Any]]) -> dict[str, Any]:
    labels = [1 if record["label"] == "spoof" else 0 for record in scored]
    scores = [float(record["spoof_probability"]) for record in scored]
    counts = Counter(record["label"] for record in scored)
    if len(set(labels)) != 2:
        return {
            "status": "unavailable",
            "reason": "Both classes are required for ROC-AUC/EER.",
            "bonafide_count_scored": counts["bonafide"],
            "spoof_count_scored": counts["spoof"],
        }

    from evaluation.metrics import eer, roc_auc

    eer_value, eer_threshold = eer(labels, scores)
    return {
        "status": "covered_subset_diagnostic",
        "score_direction": "AASIST softmax class 0 = spoof-positive",
        "roc_auc": round(roc_auc(labels, scores), 6),
        "eer": round(eer_value, 6),
        "eer_threshold": round(eer_threshold, 6),
        "bonafide_count_scored": counts["bonafide"],
        "spoof_count_scored": counts["spoof"],
        "notice": "Covered-subset diagnostic only; not full-dataset or production performance.",
    }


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
    selected = []
    for label in ("bonafide", "spoof"):
        calibration_items = [item for item in manifest.items if item.label == label and item.split == "calibration"]
        if len(calibration_items) < SAMPLE_PER_LABEL:
            raise RuntimeError(f"Calibration manifest lacks {SAMPLE_PER_LABEL} {label} items.")
        selected.extend(calibration_items[:SAMPLE_PER_LABEL])

    registry = ModelRegistry(settings.model_manifest_path, settings.model_root)
    vad = SileroVAD(registry)
    detector = AASISTL(
        registry,
        max_windows=settings.max_inference_windows,
        min_window_hop_samples=settings.min_window_hop_samples,
    )
    vad.ensure_loaded()
    detector.ensure_loaded()

    records: list[dict[str, Any]] = []
    for index, item in enumerate(selected, start=1):
        voiced_audio, original_duration, segment_count = _read_voiced_audio(item, manifest, vad)
        record: dict[str, Any] = {
            "item_id": item.id,
            "label": item.label,
            "voiced_samples": int(voiced_audio.size),
            "voiced_duration_seconds": round(voiced_audio.size / SAMPLE_RATE, 6),
            "original_duration_seconds": round(original_duration, 6),
            "vad_segment_count": segment_count,
        }
        if voiced_audio.size >= WINDOW_SAMPLES:
            output = detector.predict(voiced_audio)
            record.update(
                {
                    "native_scored": True,
                    "spoof_probability": output.spoof_probability,
                    "bonafide_probability": output.bonafide_probability,
                    "raw_logits": output.raw_logits,
                    "execution_device": output.execution_device,
                    "inference_precision": output.inference_precision,
                    "model_checkpoint_sha256": output.model_sha256,
                }
            )
        else:
            record["native_scored"] = False
        records.append(record)
        if index % 100 == 0:
            print(f"VAD processed {index}/{len(selected)}")

    threshold_results = []
    for seconds in THRESHOLDS_SECONDS:
        minimum_samples = threshold_samples(seconds)
        coverage = coverage_summary(records, minimum_samples)
        scoreable = [
            record for record in records if record["voiced_samples"] >= minimum_samples and record["native_scored"]
        ]
        unscored_covered = [
            record for record in records if record["voiced_samples"] >= minimum_samples and not record["native_scored"]
        ]
        threshold_results.append(
            {
                "minimum_voiced_duration_seconds": seconds,
                "minimum_voiced_samples": minimum_samples,
                **coverage,
                "native_model_scoreable_subset": _metric_summary(scoreable),
                "covered_but_unscored_count": len(unscored_covered),
                "covered_but_unscored_reason": (
                    "AASIST-L requires a fixed 64,600-sample native input; no padding or repetition was used."
                    if unscored_covered
                    else None
                ),
            }
        )

    result = {
        "experiment": "Phase 3D AASIST-L minimum voiced-duration threshold sweep",
        "experimental": True,
        "generated_at": datetime.now(UTC).isoformat(),
        "notice": (
            "Read-only covered-subset diagnostic. Production evidence gates, padding behaviour, thresholds, "
            "calibration, and policy were not changed."
        ),
        "scope": {
            "split": "calibration",
            "selection": "First 500 manifest-order items per label; deterministic 1,000-record subset.",
            "samples_per_label": SAMPLE_PER_LABEL,
        },
        "manifest": {"path": str(MANIFEST_PATH.relative_to(ROOT)), "sha256": _sha256_file(MANIFEST_PATH)},
        "model_input_constraint": {
            "minimum_native_samples": WINDOW_SAMPLES,
            "minimum_native_seconds": WINDOW_SAMPLES / SAMPLE_RATE,
            "short_audio_handling": "No zero-padding, repetition, or artificial extension."
        },
        "runtime": {
            "execution_device": detector.execution_device,
            "model_checkpoint_sha256": registry.artifact("aasist_l_checkpoint").sha256,
        },
        "threshold_results": threshold_results,
        "records": records,
    }
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"Wrote {OUTPUT_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
