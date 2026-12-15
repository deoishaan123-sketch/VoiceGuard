"""Offline labelled evaluation CLI.

It deliberately bypasses the HTTP API and invokes the existing normalisation, VAD, and AASIST-L
runtime directly. Production risk thresholds are not consulted or changed.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from evaluation.metrics import eer, roc_auc, threshold_sweep
from evaluation.offline_runner import (
    NoEvaluationDataError,
    OfflineEvaluationRunner,
    ensure_evaluation_data,
    load_manifest,
    scored_labels_and_scores,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ML_SERVICE_ROOT = PROJECT_ROOT / "ml-service"


def _runtime() -> tuple[Any, Any]:
    """Create the direct inference runtime only after data validation succeeds."""

    sys.path.insert(0, str(ML_SERVICE_ROOT))
    from app.inference.model_registry import ModelRegistry
    from app.inference.runtime import InferenceRuntime
    from app.settings import get_settings

    settings = get_settings()
    runtime = InferenceRuntime(
        ModelRegistry(settings.model_manifest_path, settings.model_root),
        max_windows=settings.max_inference_windows,
        min_window_hop_samples=settings.min_window_hop_samples,
    )
    runtime.warmup()
    if not runtime.ready:
        raise RuntimeError(runtime.error or "Offline evaluation runtime is unavailable.")
    return settings, runtime


def _metric_report(labels: list[int], scores: list[float]) -> dict[str, object]:
    curve_auc = roc_auc(labels, scores)
    eer_value, eer_threshold = eer(labels, scores)
    sweep = threshold_sweep(labels, scores)
    return {
        "score_direction": "AASIST softmax class 0: spoof-positive",
        "roc_auc": curve_auc,
        "eer": eer_value,
        "eer_threshold": eer_threshold,
        "thresholds": [entry.as_dict() for entry in sweep],
    }


def _latency_summary(records: list[Any]) -> dict[str, float] | None:
    if not records:
        return None
    latencies = [record.latency_ms for record in records]
    return {"min_ms": min(latencies), "mean_ms": sum(latencies) / len(latencies), "max_ms": max(latencies)}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest", type=Path, help="Labelled evaluation manifest JSON")
    parser.add_argument("--output", type=Path, default=Path("reports/evaluation-results.json"))
    args = parser.parse_args()

    manifest = load_manifest(args.manifest.resolve())
    try:
        ensure_evaluation_data(manifest)
    except NoEvaluationDataError as error:
        print(error)
        return 0

    settings, runtime = _runtime()
    records = OfflineEvaluationRunner(settings, runtime).run(manifest)
    try:
        labels, scores = scored_labels_and_scores(records)
        metrics: dict[str, object] = _metric_report(labels, scores)
    except (NoEvaluationDataError, ValueError) as error:
        metrics = {"status": "unavailable", "reason": str(error)}

    label_counts = Counter(item.label for item in manifest.items)
    result = {
        "generated_at": datetime.now(UTC).isoformat(),
        "manifest": str(manifest.path),
        "number_of_samples": len(manifest.items),
        "bonafide_count": label_counts["bonafide"],
        "spoof_count": label_counts["spoof"],
        "metrics": metrics,
        "latency_ms": _latency_summary(records),
        "predictions": [record.as_dict() for record in records],
        "notice": "Offline evidence only. Metrics require a lawful labelled manifest and are not production policy.",
    }
    output_path = args.output if args.output.is_absolute() else manifest.path.parent.parent / args.output
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {key: result[key] for key in ("number_of_samples", "bonafide_count", "spoof_count", "metrics", "latency_ms")},
            indent=2,
        )
    )
    print(f"Wrote {output_path}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileNotFoundError, RuntimeError, TypeError, ValueError, json.JSONDecodeError) as error:
        print(f"Evaluation aborted: {error}", file=sys.stderr)
        raise SystemExit(2) from error
