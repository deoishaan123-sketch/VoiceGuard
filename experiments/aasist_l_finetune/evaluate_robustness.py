"""Manifest-driven robustness validation using the frozen VoiceGuard production path.

This tool is intentionally independent of ASVspoof protocol loaders.  It never
discovers audio: every candidate must be named in a user-provided JSONL manifest.
The actual scoring call is delegated to ``evaluate_production_path`` so decode,
VAD, quality gates, T1.5 eligibility, deterministic short-audio tiling, and
AASIST-L inference remain exactly the existing production-compatible behavior.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
from collections import Counter, defaultdict
from collections.abc import Iterable
from datetime import UTC, datetime
from itertools import pairwise
from pathlib import Path
from typing import Any

EXPERIMENT_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = EXPERIMENT_ROOT.parents[1]
ROBUSTNESS_ROOT = EXPERIMENT_ROOT / "robustness"
DEFAULT_CONFIG = ROBUSTNESS_ROOT / "configs" / "robustness_eval_config.json"
PRODUCTION_COMPATIBILITY_CONFIG = EXPERIMENT_ROOT / "production_path_eval_config.json"
FROZEN_CHECKPOINT = (
    EXPERIMENT_ROOT / "runs" / "run_20260921T185346Z" / "checkpoints" / "best_dev.pt"
).resolve()
FROZEN_CHECKPOINT_SHA256 = "3d286968f17aaeedb9c89f6f8cafc07be1881dddb0f72153b704cf812e420985"
LABELS = {"bonafide", "spoof"}
OPTIONAL_METADATA = (
    "condition", "attack_family", "speaker_id", "device", "environment", "dataset_name", "split", "notes",
)


def sha256(path: Path) -> str:
    """Return a file hash without modifying the input."""

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def utc_now() -> str:
    return datetime.now(UTC).isoformat()


def read_json_object(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"Invalid JSON object: {path}") from error
    if not isinstance(value, dict):
        raise TypeError(f"JSON object required: {path}")
    return value


def load_config(path: Path) -> dict[str, Any]:
    config = read_json_object(path)
    checkpoint = config.get("frozen_checkpoint")
    if not isinstance(checkpoint, dict):
        raise TypeError("Configuration requires a frozen_checkpoint object.")
    configured_path = (path.parent / str(checkpoint.get("path", ""))).resolve()
    if configured_path != FROZEN_CHECKPOINT:
        raise ValueError("Robustness evaluation is pinned to the declared frozen best_dev.pt checkpoint.")
    if checkpoint.get("sha256") != FROZEN_CHECKPOINT_SHA256:
        raise ValueError("Configuration checkpoint SHA256 does not match the frozen baseline.")
    threshold = config.get("frozen_spoof_threshold")
    if threshold is not None and (not isinstance(threshold, (int, float)) or isinstance(threshold, bool)):
        raise ValueError("frozen_spoof_threshold must be null or a number.")
    sampling = config.get("sampling", {"mode": "none"})
    if sampling != {"mode": "none"}:
        raise ValueError("Random or sampled robustness evaluation is not supported by this configuration.")
    return config


def _invalid(line_number: int, reason: str, raw: Any = None, utterance_id: str | None = None) -> dict[str, Any]:
    return {
        "manifest_line": line_number,
        "utterance_id": utterance_id,
        "status": "invalid_manifest_row",
        "accepted": False,
        "model_score": None,
        "final_decision": None,
        "rejection_reasons": [reason],
        "latency_ms": None,
        "raw_manifest_row": raw,
    }


def _is_forbidden_asvspoof_eval(row: dict[str, Any], audio_path: Path) -> bool:
    dataset = str(row.get("dataset_name") or "").strip().lower().replace("-", "").replace("_", "")
    split = str(row.get("split") or "").strip().lower()
    path_text = str(audio_path).lower().replace("-", "_")
    return (dataset == "asvspoof2019 la" and split == "eval") or "asvspoof2019_la_eval" in path_text


def parse_manifest(manifest_path: Path) -> list[dict[str, Any]]:
    """Parse JSONL without changing it; retain invalid rows as reportable records."""

    records: list[dict[str, Any]] = []
    seen: dict[str, list[int]] = defaultdict(list)
    try:
        lines = manifest_path.read_text(encoding="utf-8").splitlines()
    except OSError as error:
        raise FileNotFoundError(f"Could not read manifest: {manifest_path}") from error
    for line_number, text in enumerate(lines, start=1):
        if not text.strip():
            continue
        try:
            row = json.loads(text)
        except json.JSONDecodeError:
            records.append(_invalid(line_number, "INVALID_JSON", text))
            continue
        if not isinstance(row, dict):
            records.append(_invalid(line_number, "ROW_MUST_BE_JSON_OBJECT", row))
            continue
        utterance_id = row.get("utterance_id")
        if not isinstance(utterance_id, str) or not utterance_id.strip():
            records.append(_invalid(line_number, "MISSING_OR_INVALID_UTTERANCE_ID", row))
            continue
        utterance_id = utterance_id.strip()
        seen[utterance_id].append(len(records))
        audio_value = row.get("audio_path")
        if not isinstance(audio_value, str) or not audio_value.strip():
            records.append(_invalid(line_number, "MISSING_OR_INVALID_AUDIO_PATH", row, utterance_id))
            continue
        label = row.get("ground_truth_label")
        if label in (None, ""):
            label = None
        elif label not in LABELS:
            records.append(_invalid(line_number, "INVALID_GROUND_TRUTH_LABEL", row, utterance_id))
            continue
        bad_metadata = next(
            (name for name in OPTIONAL_METADATA if name in row and row[name] is not None and not isinstance(row[name], str)),
            None,
        )
        if bad_metadata:
            records.append(_invalid(line_number, f"INVALID_METADATA_{bad_metadata.upper()}", row, utterance_id))
            continue
        audio_path = (manifest_path.parent / audio_value).resolve()
        if _is_forbidden_asvspoof_eval(row, audio_path):
            records.append(_invalid(line_number, "FORBIDDEN_ASVSPOOF2019_LA_EVAL", row, utterance_id))
            continue
        records.append({
            "manifest_line": line_number,
            "utterance_id": utterance_id,
            "audio_path": str(audio_path),
            "ground_truth_label": label,
            "status": "pending",
            "accepted": False,
            "model_score": None,
            "final_decision": None,
            "rejection_reasons": [],
            "latency_ms": None,
            "metadata": {name: row.get(name) for name in OPTIONAL_METADATA},
        })
    for utterance_id, indices in seen.items():
        if len(indices) > 1:
            for index in indices:
                records[index] = _invalid(
                    records[index]["manifest_line"], "DUPLICATE_UTTERANCE_ID", utterance_id=utterance_id
                )
    return sorted(records, key=lambda record: (str(record.get("utterance_id") or ""), record["manifest_line"]))


def _score_metrics(records: list[dict[str, Any]], threshold: float | None) -> dict[str, Any]:
    """Metrics for scored, labelled records only; rejected records never become decisions."""

    labelled = [r for r in records if r.get("ground_truth_label") in LABELS and r.get("model_score") is not None]
    labels = [1 if r["ground_truth_label"] == "spoof" else 0 for r in labelled]
    scores = [float(r["model_score"]) for r in labelled]
    result: dict[str, Any] = {
        "labelled_scored_samples": len(labelled),
        "class_counts": {"bonafide": labels.count(0), "spoof": labels.count(1)},
        "roc_auc": None,
        "eer": None,
        "fpr": None,
        "fnr": None,
        "confusion_matrix": None,
    }
    if labels.count(0) and labels.count(1):
        # Mann-Whitney AUC: rank ties get their mean rank; spoof is positive.
        ordered = sorted(enumerate(scores), key=lambda item: item[1])
        ranks = [0.0] * len(scores)
        position = 0
        while position < len(ordered):
            end = position + 1
            while end < len(ordered) and ordered[end][1] == ordered[position][1]:
                end += 1
            mean_rank = (position + 1 + end) / 2
            for original_index, _score in ordered[position:end]:
                ranks[original_index] = mean_rank
            position = end
        positives, negatives = labels.count(1), labels.count(0)
        result["roc_auc"] = (sum(rank for rank, label in zip(ranks, labels) if label) - positives * (positives + 1) / 2) / (positives * negatives)
        points = _roc_points(labels, scores)
        crossings = []
        for left, right in pairwise(points):
            left_difference = left[0] - left[1]
            right_difference = right[0] - right[1]
            if left_difference == 0:
                crossings.append((left[0], left[2]))
            elif left_difference * right_difference < 0:
                weight = abs(left_difference) / (abs(left_difference) + abs(right_difference))
                crossings.append((left[0] + weight * (right[0] - left[0]), left[2] + weight * (right[2] - left[2])))
        if crossings:
            result["eer"] = crossings[0][0]
            result["eer_descriptive_threshold"] = crossings[0][1]
        else:
            chosen = min(points, key=lambda point: abs(point[0] - point[1]))
            result["eer"] = (chosen[0] + chosen[1]) / 2
            result["eer_descriptive_threshold"] = chosen[2]
    if threshold is not None and labelled:
        tp = sum(label == 1 and score >= threshold for label, score in zip(labels, scores))
        fp = sum(label == 0 and score >= threshold for label, score in zip(labels, scores))
        tn = sum(label == 0 and score < threshold for label, score in zip(labels, scores))
        fn = sum(label == 1 and score < threshold for label, score in zip(labels, scores))
        result["confusion_matrix"] = {"true_positive": tp, "false_positive": fp, "true_negative": tn, "false_negative": fn}
        result["fpr"] = fp / (fp + tn) if fp + tn else None
        result["fnr"] = fn / (fn + tp) if fn + tp else None
    return result


def _roc_points(labels: list[int], scores: list[float]) -> list[tuple[float, float, float]]:
    positives, negatives = labels.count(1), labels.count(0)
    points: list[tuple[float, float, float]] = [(0.0, 1.0, float("inf"))]  # (FPR, FNR, threshold)
    for threshold in sorted(set(scores), reverse=True):
        fp = sum(label == 0 and score >= threshold for label, score in zip(labels, scores))
        fn = sum(label == 1 and score < threshold for label, score in zip(labels, scores))
        points.append((fp / negatives, fn / positives, threshold))
    return points


def _latency_stats(records: Iterable[dict[str, Any]]) -> dict[str, float | int | None]:
    values = sorted(float(r["latency_ms"]) for r in records if r.get("latency_ms") is not None)
    if not values:
        return {"count": 0, "min_ms": None, "median_ms": None, "p95_ms": None, "max_ms": None}
    percentile_index = min(len(values) - 1, int((len(values) - 1) * 0.95 + 0.999999))
    return {"count": len(values), "min_ms": values[0], "median_ms": values[(len(values) - 1) // 2], "p95_ms": values[percentile_index], "max_ms": values[-1]}


def _group_metrics(records: list[dict[str, Any]], key: str, threshold: float | None) -> dict[str, Any]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        groups[str(record.get("metadata", {}).get(key) or "__missing__")].append(record)
    output: dict[str, Any] = {}
    for value in sorted(groups):
        subset = groups[value]
        scored = [r for r in subset if r["status"] == "scored"]
        rejected = [r for r in subset if r["status"] in {"rejected", "missing_audio_file", "runtime_failure"}]
        output[value] = {
            "samples": len(subset), "scored_samples": len(scored), "rejected_samples": len(rejected),
            "coverage": len(scored) / len(subset) if subset else 0.0,
            "score_metrics": _score_metrics(scored, threshold),
        }
    return output


def summarize(records: list[dict[str, Any]], threshold: float | None, validation_only: bool) -> dict[str, Any]:
    valid = [r for r in records if r["status"] != "invalid_manifest_row"]
    scored = [r for r in valid if r["status"] == "scored"]
    rejected = [r for r in valid if r["status"] in {"rejected", "missing_audio_file", "runtime_failure"}]
    labels_present = any(r.get("ground_truth_label") in LABELS for r in valid)
    reasons = Counter(reason for r in records for reason in r.get("rejection_reasons", []))
    summary: dict[str, Any] = {
        "validation_only": validation_only,
        "number_of_samples": len(records),
        "valid_manifest_samples": len(valid),
        "invalid_rows": len(records) - len(valid),
        "scored_samples": len(scored),
        "rejected_samples": len(rejected),
        "missing_files": sum(r["status"] == "missing_audio_file" for r in records),
        "coverage": len(scored) / len(valid) if valid else 0.0,
        "rejection_rate": len(rejected) / len(valid) if valid else 0.0,
        "runtime_failures": sum(r["status"] == "runtime_failure" for r in records),
        "rejection_reasons": dict(sorted(reasons.items())),
        "latency": _latency_stats(scored),
        "labels_available": labels_present,
        "metrics_population_notice": "Only accepted/scored records are model decisions; rejected and invalid records are excluded from score and threshold metrics.",
        "overall_accuracy": None,
    }
    if labels_present and not validation_only:
        summary["score_metrics"] = _score_metrics(scored, threshold)
        summary["per_condition_metrics"] = _group_metrics(valid, "condition", threshold)
        summary["per_attack_family_metrics"] = _group_metrics(valid, "attack_family", threshold)
        summary["per_device_metrics"] = _group_metrics(valid, "device", threshold)
        summary["per_environment_metrics"] = _group_metrics(valid, "environment", threshold)
    else:
        summary["score_metrics"] = None
        summary["metrics_omitted_reason"] = "Validation-only run." if validation_only else "No ground_truth_label values were supplied (blind test)."
    return summary


def _new_output_directory(config_path: Path, config: dict[str, Any]) -> Path:
    root = (config_path.parent / str(config["output"]["root"])).resolve()
    approved_root = (ROBUSTNESS_ROOT / "runs").resolve()
    if root != approved_root:
        raise ValueError("Robustness output.root must be robustness/runs.")
    output = root / f"robustness_{datetime.now(UTC).strftime('%Y%m%dT%H%M%S%fZ')}"
    output.mkdir(parents=True, exist_ok=False)
    return output


def _base_result(record: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in record.items() if key not in {"raw_manifest_row"}}


def run(manifest_path: Path, config_path: Path, threshold: float | None, validate_only: bool) -> Path:
    started_at = utc_now()
    config = load_config(config_path)
    records = parse_manifest(manifest_path)
    output = _new_output_directory(config_path, config)
    for record in records:
        if record["status"] == "pending" and not Path(record["audio_path"]).is_file():
            record.update(status="missing_audio_file", rejection_reasons=["MISSING_AUDIO_FILE"])
    candidates = [r for r in records if r["status"] == "pending"]
    if validate_only:
        for record in candidates:
            record.update(status="not_scored_validation_only", rejection_reasons=[])
    elif candidates:
        actual_sha = sha256(FROZEN_CHECKPOINT)
        if actual_sha != FROZEN_CHECKPOINT_SHA256:
            raise ValueError("Frozen checkpoint SHA256 mismatch; refusing inference.")
        try:
            # Deliberately reuse the existing compatibility adapter rather than reproducing preprocessing here.
            import evaluate_production_path as production

            deps = production._load_production_dependencies()
            production_config = production._read_json(PRODUCTION_COMPATIBILITY_CONFIG)
            settings, vad, adapter = production._build_production_adapter(FROZEN_CHECKPOINT, production_config, deps)
        except (AttributeError, ImportError, KeyError, OSError, RuntimeError, TypeError, ValueError) as error:
            for record in candidates:
                record.update(status="runtime_failure", rejection_reasons=["PRODUCTION_RUNTIME_UNAVAILABLE"], runtime_error=str(error))
        else:
            for record in candidates:
                began = time.perf_counter()
                try:
                    production_result = production._evaluate_item(
                        record["utterance_id"], record.get("ground_truth_label") or "bonafide",
                        Path(record["audio_path"]), settings, vad, adapter, deps,
                    )
                    record["latency_ms"] = round((time.perf_counter() - began) * 1000, 3)
                    if production_result["accepted"]:
                        score = production_result["spoof_probability"]
                        record.update(status="scored", accepted=True, model_score=score,
                                      model_score_direction="spoof_probability; spoof is positive",
                                      voiced_duration_seconds=production_result["voiced_duration_seconds"],
                                      windows_analysed=production_result["windows_analysed"],
                                      quality_flags=production_result["quality_flags"])
                        if threshold is not None:
                            record["final_decision"] = "spoof" if score >= threshold else "bonafide"
                    else:
                        record.update(status="rejected", accepted=False,
                                      rejection_reasons=production_result["rejection_reasons"],
                                      voiced_duration_seconds=production_result["voiced_duration_seconds"],
                                      quality_flags=production_result["quality_flags"])
                except (AttributeError, KeyError, OSError, RuntimeError, TypeError, ValueError) as error:
                    record.update(status="runtime_failure", rejection_reasons=["UNHANDLED_RUNTIME_FAILURE"],
                                  runtime_error=str(error), latency_ms=round((time.perf_counter() - began) * 1000, 3))
    finished_at = utc_now()
    with (output / "utterance_results.jsonl").open("w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write(json.dumps(_base_result(record), sort_keys=True) + "\n")
    summary = summarize(records, threshold, validate_only)
    summary.update({"generated_at": finished_at, "frozen_spoof_threshold": threshold})
    (output / "summary_metrics.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    manifest = {
        "started_at": started_at, "finished_at": finished_at, "mode": "validate_only" if validate_only else "evaluate",
        "checkpoint_path": str(FROZEN_CHECKPOINT), "checkpoint_sha256": FROZEN_CHECKPOINT_SHA256,
        "checkpoint_sha256_verified": None if validate_only else True,
        "config_path": str(config_path), "config_sha256": sha256(config_path),
        "manifest_path": str(manifest_path), "manifest_sha256": sha256(manifest_path),
        "ordering": "ascending utterance_id, then manifest_line", "sampling": "none",
        "frozen_spoof_threshold": threshold,
        "production_path": "evaluate_production_path._evaluate_item (production decode/VAD/quality/T1.5/AASISTL adapter)",
        "software": {"python": sys.version, "platform": platform.platform()},
    }
    (output / "run_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return output


def main() -> int:
    parser = argparse.ArgumentParser(description="Manifest-only VoiceGuard robustness evaluator")
    parser.add_argument("--manifest", required=True, type=Path, help="JSONL manifest; ASVspoof2019 LA eval is forbidden.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--frozen-spoof-threshold", type=float, default=None,
                        help="Explicit reporting threshold; does not alter production policy.")
    parser.add_argument("--validate-only", action="store_true", help="Validate/report rows without loading or scoring the model.")
    args = parser.parse_args()
    config_path, manifest_path = args.config.resolve(), args.manifest.resolve()
    config = load_config(config_path)
    threshold = args.frozen_spoof_threshold if args.frozen_spoof_threshold is not None else config.get("frozen_spoof_threshold")
    if threshold is not None and not 0.0 <= float(threshold) <= 1.0:
        parser.error("A frozen spoof threshold must be in [0, 1].")
    output = run(manifest_path, config_path, None if threshold is None else float(threshold), args.validate_only)
    print(json.dumps({"status": "completed", "output_directory": str(output)}, indent=2))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileNotFoundError, OSError, RuntimeError, TypeError, ValueError, KeyError) as error:
        print(f"Robustness evaluation aborted: {error}", file=sys.stderr)
        raise SystemExit(2) from error
