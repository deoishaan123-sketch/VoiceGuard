"""Read-only covered-subset diagnostic of the current AASIST-L multi-window aggregation."""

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
import torch

ROOT = Path(__file__).resolve().parents[1]
ML_SERVICE_ROOT = ROOT / "ml-service"
MANIFEST_PATH = ROOT / "tests" / "manifests" / "asvspoof2019-la.json"
OUTPUT_PATH = ROOT / "tests" / "evaluation" / "results" / "phase3e_window_diagnostic.json"
SAMPLE_RATE = 16_000
WINDOW_SAMPLES = 64_600
SAMPLES_PER_LABEL = 500
SUBSTANTIAL_DISAGREEMENT_SPREAD = 0.2


def window_score_summary(scores: list[float]) -> dict[str, float | int]:
    """Summarise spoof scores from exactly the windows selected by the production adapter."""

    values = np.asarray(scores, dtype=float)
    if values.ndim != 1 or not values.size:
        raise ValueError("At least one window score is required.")
    return {
        "number_selected_windows": int(values.size),
        "mean_spoof_probability": round(float(np.mean(values)), 6),
        "median_spoof_probability": round(float(np.median(values)), 6),
        "min_spoof_probability": round(float(np.min(values)), 6),
        "max_spoof_probability": round(float(np.max(values)), 6),
        "standard_deviation": round(float(np.std(values)), 6),
        "max_minus_min_spread": round(float(np.ptp(values)), 6),
    }


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_voiced_audio(item: Any, manifest: Any, vad: Any) -> tuple[np.ndarray, float]:
    audio_path = (manifest.dataset_root / item.path).resolve()
    if not audio_path.is_relative_to(manifest.dataset_root) or not audio_path.is_file():
        raise FileNotFoundError(f"Missing or unsafe manifest audio path: {item.id}")
    waveform, sample_rate = sf.read(str(audio_path), dtype="float32", always_2d=False)
    waveform = np.mean(waveform, axis=1, dtype=np.float32) if waveform.ndim > 1 else waveform
    waveform = np.asarray(waveform, dtype=np.float32)
    if sample_rate != SAMPLE_RATE:
        raise ValueError(f"Unexpected sample rate for {item.id}: {sample_rate}")
    from app.services.quality import extract_voiced_audio

    voiced = extract_voiced_audio(waveform, vad.detect(waveform, SAMPLE_RATE), SAMPLE_RATE)
    return voiced, waveform.size / SAMPLE_RATE


def _window_scores(detector: Any, voiced_audio: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Expose existing selected windows only; this does not alter selection or model inference."""

    starts = detector._select_window_starts(voiced_audio.size)
    windows = np.stack([voiced_audio[start : start + detector.window_samples] for start in starts])
    logits = detector._forward_windows(detector._load(), windows)
    probabilities = torch.softmax(logits, dim=1)[:, 0].numpy()
    return starts, probabilities


def _metrics(records: list[dict[str, Any]], score_key: str) -> dict[str, Any]:
    labels = [1 if record["label"] == "spoof" else 0 for record in records]
    scores = [float(record[score_key]) for record in records]
    counts = Counter(record["label"] for record in records)
    if len(set(labels)) != 2:
        return {"status": "unavailable", "reason": "Both classes are required for ROC-AUC/EER."}
    from evaluation.metrics import eer, roc_auc

    eer_value, eer_threshold = eer(labels, scores)
    return {
        "status": "covered_subset_diagnostic",
        "score_direction": "AASIST softmax class 0 = spoof-positive",
        "roc_auc": round(roc_auc(labels, scores), 6),
        "eer": round(eer_value, 6),
        "eer_threshold": round(eer_threshold, 6),
        "bonafide_count": counts["bonafide"],
        "spoof_count": counts["spoof"],
        "notice": "Covered-subset diagnostic only; not full-dataset or production performance.",
    }


def _label_summary(records: list[dict[str, Any]], label: str) -> dict[str, float | int]:
    rows = [record for record in records if record["label"] == label]
    window_counts = np.asarray([record["number_selected_windows"] for record in rows], dtype=float)
    spreads = np.asarray([record["max_minus_min_spread"] for record in rows], dtype=float)
    return {
        "number_of_recordings": len(rows),
        "mean_window_count": round(float(np.mean(window_counts)), 6),
        "median_window_count": round(float(np.median(window_counts)), 6),
        "mean_score_spread": round(float(np.mean(spreads)), 6),
        "median_score_spread": round(float(np.median(spreads)), 6),
        "p90_score_spread": round(float(np.percentile(spreads, 90)), 6),
        "p95_score_spread": round(float(np.percentile(spreads, 95)), 6),
        "substantial_disagreement_percentage": round(
            float(np.mean(spreads >= SUBSTANTIAL_DISAGREEMENT_SPREAD) * 100), 3
        ),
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
        if len(calibration_items) < SAMPLES_PER_LABEL:
            raise RuntimeError(f"Calibration manifest lacks {SAMPLES_PER_LABEL} {label} items.")
        selected.extend(calibration_items[:SAMPLES_PER_LABEL])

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
        voiced_audio, original_duration = _read_voiced_audio(item, manifest, vad)
        if voiced_audio.size < WINDOW_SAMPLES:
            continue
        production_output = detector.predict(voiced_audio)
        starts, scores = _window_scores(detector, voiced_audio)
        summary = window_score_summary(scores.tolist())
        records.append(
            {
                "item_id": item.id,
                "label": item.label,
                "speaker_id": item.speaker_id,
                "split": item.split,
                "official_split": item.metadata.get("official_split"),
                "voiced_duration_seconds": round(voiced_audio.size / SAMPLE_RATE, 6),
                "original_duration_seconds": round(original_duration, 6),
                "selected_window_starts_samples": starts.tolist(),
                "window_spoof_probabilities": [round(float(score), 6) for score in scores],
                "current_aggregation_spoof_probability": production_output.spoof_probability,
                "execution_device": production_output.execution_device,
                "inference_precision": production_output.inference_precision,
                "model_checkpoint_sha256": production_output.model_sha256,
                **summary,
            }
        )
        print(f"Scored native record {len(records)}: {item.id} ({index}/{len(selected)})")

    aggregation_metrics = {
        "current_mean_logits_then_softmax": _metrics(records, "current_aggregation_spoof_probability"),
        "mean_window_probability": _metrics(records, "mean_spoof_probability"),
        "median_window_probability": _metrics(records, "median_spoof_probability"),
        "maximum_window_probability": _metrics(records, "max_spoof_probability"),
        "minimum_window_probability": _metrics(records, "min_spoof_probability"),
    }
    result = {
        "experiment": "Phase 3E AASIST-L selected-window aggregation diagnostic",
        "experimental": True,
        "generated_at": datetime.now(UTC).isoformat(),
        "notice": (
            "Read-only covered-subset diagnostic. The production selector and aggregation were observed but not "
            "changed. No padding, thresholds, calibration, or policy was changed."
        ),
        "scope": {
            "split": "calibration",
            "selection": "First 500 manifest-order items per label; all natively scoreable recordings retained.",
            "total_candidates_per_label": SAMPLES_PER_LABEL,
        },
        "manifest": {"path": str(MANIFEST_PATH.relative_to(ROOT)), "sha256": _sha256_file(MANIFEST_PATH)},
        "production_selection_observed": {
            "window_samples": WINDOW_SAMPLES,
            "max_windows": settings.max_inference_windows,
            "minimum_window_hop_samples": settings.min_window_hop_samples,
            "aggregation": "mean logits across selected windows, then softmax class 0.",
        },
        "substantial_disagreement_definition": {
            "max_minus_min_spread_at_least": SUBSTANTIAL_DISAGREEMENT_SPREAD,
        },
        "runtime": {
            "execution_device": detector.execution_device,
            "model_checkpoint_sha256": registry.artifact("aasist_l_checkpoint").sha256,
        },
        "summary_by_label": {label: _label_summary(records, label) for label in ("bonafide", "spoof")},
        "aggregation_metrics": aggregation_metrics,
        "largest_window_disagreement_examples": sorted(
            records, key=lambda record: record["max_minus_min_spread"], reverse=True
        )[:20],
        "records": records,
    }
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"Wrote {OUTPUT_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
