"""Temporary, reproducible Phase 3D zero-padding experiment.

This helper deliberately bypasses the HTTP API and production risk policy.  It calls the existing
verified Silero VAD and AASIST-L adapter directly, without changing their behaviour, to examine
an *experimental* short-utterance input construction only.
"""

from __future__ import annotations

import hashlib
import json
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
OUTPUT_PATH = ROOT / "tests" / "evaluation" / "results" / "phase3d_padding_experiment.json"
SAMPLE_RATE = 16_000
WINDOW_SAMPLES = 64_600
SHORT_SAMPLES_PER_LABEL = 100
NATIVE_COMPARISON_PER_LABEL = 4
CALIBRATION_SPLITS = {"calibration", "dev"}


def zero_pad_short_voiced_audio(voiced_audio: np.ndarray, *, window_samples: int = WINDOW_SAMPLES) -> np.ndarray:
    """Append zeros to a short float32 voiced signal; never repeat its content."""

    source = np.asarray(voiced_audio, dtype=np.float32)
    if source.ndim != 1:
        raise ValueError("Voiced audio must be a one-dimensional array.")
    if source.size >= window_samples:
        raise ValueError("Only audio shorter than one AASIST-L window may be zero-padded here.")
    padded = np.zeros(window_samples, dtype=np.float32)
    padded[: source.size] = source
    return padded


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _score_distribution(records: list[dict[str, Any]]) -> dict[str, dict[str, float | int]]:
    summary: dict[str, dict[str, float | int]] = {}
    for label in ("bonafide", "spoof"):
        values = np.asarray([record["spoof_probability"] for record in records if record["label"] == label])
        if not values.size:
            continue
        summary[label] = {
            "count": int(values.size),
            "min": round(float(np.min(values)), 6),
            "p05": round(float(np.percentile(values, 5)), 6),
            "median": round(float(np.median(values)), 6),
            "mean": round(float(np.mean(values)), 6),
            "p95": round(float(np.percentile(values, 95)), 6),
            "max": round(float(np.max(values)), 6),
            "standard_deviation": round(float(np.std(values)), 6),
        }
    return summary


def _experimental_metrics(records: list[dict[str, Any]]) -> dict[str, Any]:
    labels = [1 if record["label"] == "spoof" else 0 for record in records]
    scores = [float(record["spoof_probability"]) for record in records]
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
        "notice": "Not production performance; this is an uncalibrated, selected experimental subset.",
    }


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

    segments = vad.detect(waveform, SAMPLE_RATE)
    return extract_voiced_audio(waveform, segments, SAMPLE_RATE), waveform.size / SAMPLE_RATE


def _select_samples(manifest: Any, vad: Any) -> dict[str, list[dict[str, Any]]]:
    """Choose deterministic calibration records, retaining voiced arrays to avoid a second VAD pass."""

    selections: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for label in ("bonafide", "spoof"):
        short: list[dict[str, Any]] = []
        native: list[dict[str, Any]] = []
        candidates = sorted(
            (item for item in manifest.items if item.label == label and item.split in CALIBRATION_SPLITS),
            key=lambda item: item.id,
        )
        for item in candidates:
            voiced_audio, original_duration = _read_voiced_audio(item, manifest, vad)
            entry = {"item": item, "voiced_audio": voiced_audio, "original_duration": original_duration}
            if voiced_audio.size < WINDOW_SAMPLES and len(short) < SHORT_SAMPLES_PER_LABEL:
                short.append(entry)
            elif voiced_audio.size >= WINDOW_SAMPLES and len(native) < NATIVE_COMPARISON_PER_LABEL:
                native.append(entry)
            if len(short) == SHORT_SAMPLES_PER_LABEL and len(native) == NATIVE_COMPARISON_PER_LABEL:
                break
        if len(short) != SHORT_SAMPLES_PER_LABEL or len(native) != NATIVE_COMPARISON_PER_LABEL:
            raise RuntimeError(
                f"Calibration split lacks the required Phase 3D selection for {label}: "
                f"short={len(short)}, native={len(native)}."
            )
        selections["short"].extend(short)
        selections["native"].extend(native)
    return selections


def _score(selection: list[dict[str, Any]], detector: Any, *, input_kind: str) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for index, entry in enumerate(selection, start=1):
        item = entry["item"]
        voiced_audio = entry["voiced_audio"]
        if input_kind == "zero_padded_short":
            model_input = zero_pad_short_voiced_audio(voiced_audio)
            padding_samples = WINDOW_SAMPLES - voiced_audio.size
        else:
            model_input = voiced_audio
            padding_samples = 0
        output = detector.predict(model_input)
        records.append(
            {
                "item_id": item.id,
                "label": item.label,
                "input_kind": input_kind,
                "original_duration_seconds": round(float(entry["original_duration"]), 6),
                "voiced_duration_seconds": round(float(voiced_audio.size / SAMPLE_RATE), 6),
                "padding_seconds": round(float(padding_samples / SAMPLE_RATE), 6),
                "input_samples": int(model_input.size),
                "spoof_probability": output.spoof_probability,
                "bonafide_probability": output.bonafide_probability,
                "raw_logits": output.raw_logits,
                "execution_device": output.execution_device,
                "inference_precision": output.inference_precision,
                "model_checkpoint_sha256": output.model_sha256,
                "windows_analysed": output.windows_analysed,
            }
        )
        print(f"Scored {input_kind} {index}/{len(selection)}: {item.id}")
    return records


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
    selections = _select_samples(manifest, vad)
    padded_records = _score(selections["short"], detector, input_kind="zero_padded_short")
    native_records = _score(selections["native"], detector, input_kind="native_voiced_audio")

    padded_distribution = _score_distribution(padded_records)
    native_distribution = _score_distribution(native_records)
    result = {
        "experiment": "Phase 3D zero-padding viability experiment",
        "experimental": True,
        "generated_at": datetime.now(UTC).isoformat(),
        "notice": (
            "This temporary helper does not modify production inference, thresholds, calibration, or policy. "
            "Its metrics are not production performance claims."
        ),
        "manifest": {"path": str(MANIFEST_PATH.relative_to(ROOT)), "sha256": _sha256_file(MANIFEST_PATH)},
        "selection": {
            "split": "calibration",
            "short_samples_per_label": SHORT_SAMPLES_PER_LABEL,
            "native_comparison_samples_per_label": NATIVE_COMPARISON_PER_LABEL,
            "short_selection": "VAD-extracted voiced audio shorter than 64,600 samples; sorted item IDs.",
            "native_selection": "VAD-extracted voiced audio at least 64,600 samples; sorted item IDs.",
        },
        "input_contract": {
            "sample_rate_hz": SAMPLE_RATE,
            "padded_short_input_samples": WINDOW_SAMPLES,
            "padding": "Trailing float32 zeros only; source audio is neither repeated nor looped.",
        },
        "runtime": {
            "execution_device": detector.execution_device,
            "inference_precision": padded_records[0]["inference_precision"],
            "model_checkpoint_sha256": registry.artifact("aasist_l_checkpoint").sha256,
        },
        "summary": {
            "short_counts": {label: sum(record["label"] == label for record in padded_records) for label in ("bonafide", "spoof")},
            "native_counts": {label: sum(record["label"] == label for record in native_records) for label in ("bonafide", "spoof")},
            "successfully_scored": len(padded_records) + len(native_records),
            "padded_short_score_distribution": padded_distribution,
            "native_length_score_distribution": native_distribution,
            "native_vs_padded_comparison": {
                "available": bool(native_records),
                "comparison_type": "Unpaired class-wise score distributions; samples differ between groups.",
                "spoof_probability_mean_delta_native_minus_padded": {
                    label: round(native_distribution[label]["mean"] - padded_distribution[label]["mean"], 6)
                    for label in ("bonafide", "spoof")
                },
            },
            "padded_short_metrics": _experimental_metrics(padded_records),
        },
        "records": padded_records + native_records,
    }
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"Wrote {OUTPUT_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
