"""Dev-only, experiment-isolated short voiced-audio policy evaluator.

The production code is deliberately not changed.  This runner reuses its decode,
VAD, quality, voiced-audio extraction, model construction, window selection, and
batched forward methods.  It varies only two declared experimental dimensions:
the post-VAD minimum voiced samples and the construction of a short fixed window.

The ASVspoof eval split is intentionally absent from both the configuration schema
and this module.  Full processing is impossible without the explicit ``--run``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
from collections import Counter
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Iterable, Literal

import numpy as np


EXPERIMENT_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = EXPERIMENT_ROOT.parents[1]
RUNS_ROOT = EXPERIMENT_ROOT / "runs"
DEFAULT_CONFIG = EXPERIMENT_ROOT / "short_voiced_audio_policy_config.json"
WINDOW_SAMPLES = 64_600
LABELS = ("bonafide", "spoof")
SHORT_CONSTRUCTIONS = {"native_only", "deterministic_tiling", "right_zero_padding"}


@dataclass(frozen=True)
class Policy:
    policy_id: str
    minimum_voiced_samples: int
    minimum_voiced_duration_seconds: float
    short_construction: Literal["native_only", "deterministic_tiling", "right_zero_padding"]


@dataclass(frozen=True)
class ProtocolItem:
    utterance_id: str
    speaker_id: str
    label: Literal["bonafide", "spoof"]
    fold_id: str


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"Invalid JSON file: {path}") from error
    if not isinstance(value, dict):
        raise ValueError(f"JSON object required: {path}")
    return value


def _resolve(config_path: Path, relative_path: str) -> Path:
    resolved = (config_path.parent / relative_path).resolve()
    if not resolved.is_relative_to(PROJECT_ROOT):
        raise ValueError(f"Configured path escapes the VoxGuard project: {resolved}")
    return resolved


def _contains_eval_reference(value: Any) -> bool:
    if isinstance(value, dict):
        return any(str(key).lower() == "eval" or _contains_eval_reference(item) for key, item in value.items())
    if isinstance(value, list):
        return any(_contains_eval_reference(item) for item in value)
    return isinstance(value, str) and ("_eval" in value.lower() or ".eval." in value.lower())


def _parse_policies(config: dict[str, Any], sample_rate: int, window_samples: int) -> list[Policy]:
    raw_policies = config.get("policies")
    if not isinstance(raw_policies, list) or not raw_policies:
        raise ValueError("Configuration must contain a non-empty policies list.")
    policies: list[Policy] = []
    seen: set[str] = set()
    for raw in raw_policies:
        if not isinstance(raw, dict):
            raise ValueError("Every policy must be an object.")
        policy = Policy(
            policy_id=str(raw["id"]),
            minimum_voiced_samples=int(raw["minimum_voiced_samples"]),
            minimum_voiced_duration_seconds=float(raw["minimum_voiced_duration_seconds"]),
            short_construction=str(raw["short_construction"]),  # type: ignore[arg-type]
        )
        if policy.policy_id in seen or not policy.policy_id:
            raise ValueError("Policy IDs must be unique and non-empty.")
        if policy.short_construction not in SHORT_CONSTRUCTIONS:
            raise ValueError(f"Unsupported short construction for {policy.policy_id}: {policy.short_construction}")
        if policy.minimum_voiced_samples < 1 or policy.minimum_voiced_samples > window_samples:
            raise ValueError(f"Invalid minimum voiced samples for {policy.policy_id}.")
        expected_seconds = policy.minimum_voiced_samples / sample_rate
        if not np.isclose(policy.minimum_voiced_duration_seconds, expected_seconds, rtol=0, atol=1e-12):
            raise ValueError(f"Duration/sample mismatch for policy {policy.policy_id}.")
        if policy.short_construction == "native_only" and policy.minimum_voiced_samples != window_samples:
            raise ValueError("native_only is valid only for a full-window minimum.")
        seen.add(policy.policy_id)
        policies.append(policy)
    expected_ids = {"N4", "T1", "Z1", "T1.5", "Z1.5", "T2", "Z2", "T3", "Z3"}
    if set(seen) != expected_ids:
        raise ValueError(f"Policy set differs from the approved C1 design: {sorted(seen)}")
    return policies


def load_experiment_config(config_path: Path) -> tuple[dict[str, Any], dict[str, Path], list[Policy]]:
    """Load a deliberately dev-only configuration and verify all static invariants."""

    config_path = config_path.resolve()
    config = _read_json(config_path)
    if _contains_eval_reference(config):
        raise ValueError("This experiment is dev-only; an eval reference was found in its configuration.")
    dataset = config.get("dataset")
    if not isinstance(dataset, dict) or set(dataset) != {"root", "dev"}:
        raise ValueError("Configuration must have only dataset.root and dataset.dev.")
    dev = dataset["dev"]
    if not isinstance(dev, dict):
        raise ValueError("Configuration has no dev dataset object.")
    contract = config.get("production_contract")
    if not isinstance(contract, dict):
        raise ValueError("Configuration has no production_contract.")
    sample_rate = int(contract["canonical_sample_rate"])
    window_samples = int(contract["window_samples"])
    if sample_rate != 16_000 or window_samples != WINDOW_SAMPLES:
        raise ValueError("C1 requires canonical 16 kHz and a 64,600-sample AASIST window.")
    if int(contract["max_inference_windows"]) != 3 or int(contract["min_window_hop_samples"]) != 16_000:
        raise ValueError("C1 requires the current three-window / 16,000-hop production contract.")
    dataset_root = _resolve(config_path, str(dataset["root"]))
    paths = {
        "checkpoint": _resolve(config_path, str(config["checkpoint"]["path"])),
        "dev_audio": (dataset_root / str(dev["audio_dir"])).resolve(),
        "dev_protocol": (dataset_root / str(dev["protocol"])).resolve(),
        "output_root": _resolve(config_path, str(config["output"]["root"])),
    }
    if not paths["checkpoint"].is_file() or not paths["checkpoint"].is_relative_to(RUNS_ROOT.resolve()):
        raise FileNotFoundError("Checkpoint must exist beneath experiments/aasist_l_finetune/runs/.")
    if _sha256(paths["checkpoint"]) != str(config["checkpoint"]["sha256"]):
        raise ValueError("Checkpoint SHA256 does not match the approved C1 configuration.")
    if not paths["dev_audio"].is_dir() or not paths["dev_protocol"].is_file():
        raise FileNotFoundError("Configured dev audio or protocol is unavailable.")
    required_output = (EXPERIMENT_ROOT / "short_voiced_audio_policy_runs").resolve()
    if paths["output_root"] != required_output:
        raise ValueError("C1 outputs must be isolated under short_voiced_audio_policy_runs/.")
    policies = _parse_policies(config, sample_rate, window_samples)
    return config, paths, policies


def _raw_protocol_rows(protocol_path: Path) -> list[tuple[str, str, Literal["bonafide", "spoof"]]]:
    rows: list[tuple[str, str, Literal["bonafide", "spoof"]]] = []
    for line in protocol_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        fields = line.split()
        if len(fields) != 5 or fields[4] not in LABELS:
            raise ValueError(f"Malformed dev protocol row: {line!r}")
        rows.append((fields[1], fields[0], fields[4]))
    if len({item_id for item_id, _speaker, _label in rows}) != len(rows):
        raise ValueError("Dev protocol contains duplicate utterance IDs.")
    return rows


def build_and_validate_folds(config: dict[str, Any], protocol_path: Path) -> tuple[list[ProtocolItem], dict[str, str]]:
    """Fail closed unless the approved dev speaker/class structure is exact."""

    raw_rows = _raw_protocol_rows(protocol_path)
    dev = config["dataset"]["dev"]
    expected_counts = {str(key): int(value) for key, value in dict(dev["expected_class_counts"]).items()}
    labels = Counter(label for _item_id, _speaker_id, label in raw_rows)
    if len(raw_rows) != int(dev["expected_records"]) or dict(labels) != expected_counts:
        raise ValueError(f"Unexpected dev record/class counts: records={len(raw_rows)}, labels={dict(labels)}")
    observed: dict[str, set[str]] = {}
    for _item_id, speaker_id, label in raw_rows:
        observed.setdefault(speaker_id, set()).add(label)
    folds = config.get("folds")
    if not isinstance(folds, dict):
        raise ValueError("Configuration has no folds object.")
    shared = set(map(str, folds["expected_shared_speakers"]))
    bonafide_only = set(map(str, folds["expected_bonafide_only_speakers"]))
    if shared & bonafide_only or len(shared) != 10 or len(bonafide_only) != 10:
        raise ValueError("Expected speaker lists must contain ten disjoint speakers each.")
    if set(observed) != shared | bonafide_only:
        raise ValueError(f"Dev speakers differ from approved structure: {sorted(observed)}")
    if any(observed[speaker] != {"bonafide", "spoof"} for speaker in shared):
        raise ValueError("A shared dev speaker does not contain exactly both classes.")
    if any(observed[speaker] != {"bonafide"} for speaker in bonafide_only):
        raise ValueError("A bonafide-only dev speaker has an unexpected class composition.")
    speaker_to_fold: dict[str, str] = {}
    definitions = folds.get("definitions")
    if not isinstance(definitions, list) or len(definitions) != 5:
        raise ValueError("C1 requires exactly five fold definitions.")
    for definition in definitions:
        if not isinstance(definition, dict) or not definition.get("id") or not isinstance(definition.get("speakers"), list):
            raise ValueError("Malformed fold definition.")
        fold_id = str(definition["id"])
        for speaker in map(str, definition["speakers"]):
            if speaker in speaker_to_fold:
                raise ValueError(f"Speaker appears in multiple folds: {speaker}")
            speaker_to_fold[speaker] = fold_id
    if set(speaker_to_fold) != set(observed):
        raise ValueError("Fold definitions do not assign every expected speaker exactly once.")
    items = [ProtocolItem(item_id, speaker, label, speaker_to_fold[speaker]) for item_id, speaker, label in raw_rows]
    if len({item.utterance_id for item in items}) != len(items):
        raise ValueError("A dev utterance belongs to multiple folds.")
    return items, dict(sorted(speaker_to_fold.items()))


def construct_short_audio(voiced_audio: np.ndarray, construction: str, window_samples: int = WINDOW_SAMPLES) -> np.ndarray:
    """Create the approved deterministic short fixed window without touching production code."""

    audio = np.asarray(voiced_audio, dtype=np.float32)
    if audio.ndim != 1 or audio.size == 0 or audio.size >= window_samples:
        raise ValueError("Short construction requires a non-empty one-dimensional waveform shorter than one window.")
    if construction == "deterministic_tiling":
        repeats = -(-window_samples // audio.size)
        return np.tile(audio, repeats)[:window_samples].astype(np.float32, copy=False)
    if construction == "right_zero_padding":
        return np.concatenate((audio, np.zeros(window_samples - audio.size, dtype=np.float32)))
    raise ValueError(f"Unsupported short construction: {construction}")


def prepare_policy_audio(voiced_audio: np.ndarray, policy: Policy, window_samples: int = WINDOW_SAMPLES) -> tuple[bool, str, np.ndarray | None]:
    """Return eligibility, construction type, and the model input when scoreable."""

    audio = np.asarray(voiced_audio, dtype=np.float32)
    if audio.ndim != 1:
        raise ValueError("Voiced audio must be one-dimensional.")
    if audio.size < policy.minimum_voiced_samples:
        return False, "not_constructed", None
    if audio.size >= window_samples:
        return True, "native", audio
    if policy.short_construction == "native_only":
        raise RuntimeError("native_only policy admitted short audio.")
    return True, policy.short_construction, construct_short_audio(audio, policy.short_construction, window_samples)


def aggregate_logits_before_softmax(per_window_logits: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mirror production aggregation: mean logits, then one softmax."""

    values = np.asarray(per_window_logits, dtype=np.float64)
    if values.ndim != 2 or values.shape[0] < 1 or values.shape[1] != 2:
        raise ValueError("Expected one or more two-class logit rows.")
    aggregated = values.mean(axis=0)
    shifted = aggregated - np.max(aggregated)
    probabilities = np.exp(shifted) / np.exp(shifted).sum()
    return aggregated, probabilities


def _load_metrics() -> Any:
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))
    try:
        from tests.evaluation import metrics
    except ImportError as error:
        raise RuntimeError("Existing deterministic evaluation metrics are unavailable.") from error
    return metrics


def _metric_summary(results: Iterable[dict[str, Any]]) -> dict[str, Any]:
    scored = [item for item in results if item["scored"]]
    labels = [1 if item["ground_truth_label"] == "spoof" else 0 for item in scored]
    scores = [float(item["final_aggregated_score"]) for item in scored]
    counts = {label: sum(item["ground_truth_label"] == label for item in scored) for label in LABELS}
    if not all(counts.values()):
        return {"scored_class_counts": counts, "roc_auc": None, "eer": None, "descriptive_eer_threshold": None}
    metrics = _load_metrics()
    auc = metrics.roc_auc(labels, scores)
    value, threshold = metrics.eer(labels, scores)
    return {
        "scored_class_counts": counts,
        "roc_auc": float(auc),
        "eer": float(value),
        "descriptive_eer_threshold": float(threshold),
    }


def _rank_average(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(values.size, dtype=float)
    start = 0
    while start < values.size:
        end = start + 1
        while end < values.size and values[order[end]] == values[order[start]]:
            end += 1
        ranks[order[start:end]] = (start + end - 1) / 2.0 + 1.0
        start = end
    return ranks


def _spearman(left: list[float], right: list[float]) -> float | None:
    if len(left) < 2:
        return None
    left_ranks, right_ranks = _rank_average(np.asarray(left)), _rank_average(np.asarray(right))
    if np.std(left_ranks) == 0 or np.std(right_ranks) == 0:
        return None
    return float(np.corrcoef(left_ranks, right_ranks)[0, 1])


def _source_hashes(config_path: Path) -> dict[str, str]:
    names = {
        "experiment_evaluator": Path(__file__),
        "experiment_config": config_path,
        "production_evaluator": EXPERIMENT_ROOT / "evaluate_production_path.py",
        "audio_normalize": PROJECT_ROOT / "ml-service/app/services/audio_normalize.py",
        "vad": PROJECT_ROOT / "ml-service/app/inference/vad.py",
        "quality": PROJECT_ROOT / "ml-service/app/services/quality.py",
        "antispoof": PROJECT_ROOT / "ml-service/app/inference/antispoof.py",
    }
    return {name: _sha256(path) for name, path in names.items()}


def _git_commit() -> str | None:
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, capture_output=True, text=True, check=False, timeout=5
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    return completed.stdout.strip() if completed.returncode == 0 else None


def _load_production_support() -> tuple[dict[str, Any], Any]:
    """Reuse the approved production evaluator's dependency and adapter builders."""

    if str(EXPERIMENT_ROOT) not in sys.path:
        sys.path.insert(0, str(EXPERIMENT_ROOT))
    try:
        from evaluate_production_path import _build_production_adapter, _load_production_dependencies
    except ImportError as error:
        raise RuntimeError("The existing production-path evaluator is unavailable for reuse.") from error
    return _load_production_dependencies(), _build_production_adapter


def _predict_with_audit(adapter: Any, model_audio: np.ndarray, deps: dict[str, Any]) -> dict[str, Any]:
    """Use production window selection/forwarding, retaining per-window evidence for audit."""

    torch = deps["torch"]
    starts = adapter._select_window_starts(model_audio.size)  # noqa: SLF001 - production method intentionally reused.
    windows = np.stack([model_audio[start : start + adapter.window_samples] for start in starts])
    model = adapter._load()  # noqa: SLF001 - production adapter owns model lifecycle.
    try:
        per_window = adapter._forward_windows(model, windows)  # noqa: SLF001 - retain production batched forward semantics.
    except RuntimeError as cuda_error:
        if adapter._device.type != "cuda":  # noqa: SLF001 - mirror production fallback condition.
            raise
        adapter._activate_cpu_fallback(cuda_error)  # noqa: SLF001
        model = model.to(adapter._device).eval()  # noqa: SLF001
        per_window = adapter._forward_windows(model, windows)  # noqa: SLF001
    aggregated = per_window.mean(dim=0)
    probabilities = torch.softmax(aggregated, dim=0).detach().cpu().numpy()
    per_probabilities = torch.softmax(per_window, dim=1).detach().cpu().numpy()
    return {
        "window_starts_samples": [int(value) for value in starts.tolist()],
        "per_window_logits": [[round(float(value), 6) for value in row] for row in per_window.detach().cpu().tolist()],
        "per_window_probabilities": [[round(float(value), 6) for value in row] for row in per_probabilities.tolist()],
        "aggregated_logits": [round(float(value), 6) for value in aggregated.detach().cpu().tolist()],
        "spoof_probability": round(float(probabilities[0]), 6),
        "bonafide_probability": round(float(probabilities[1]), 6),
        "final_aggregated_score": round(float(probabilities[0]), 6),
    }


def _base_preprocess(item: ProtocolItem, audio_path: Path, settings: Any, vad: Any, deps: dict[str, Any]) -> tuple[dict[str, Any], np.ndarray | None]:
    """Run each production preprocessing component exactly once per dev utterance."""

    decode_and_normalize = deps["decode_and_normalize"]
    AudioDecodeError = deps["AudioDecodeError"]
    assess_quality = deps["assess_quality"]
    extract_voiced_audio = deps["extract_voiced_audio"]
    base: dict[str, Any] = {
        "utterance_id": item.utterance_id,
        "ground_truth_label": item.label,
        "speaker_id": item.speaker_id,
        "fold_id": item.fold_id,
    }
    try:
        normalized = decode_and_normalize(
            audio_path.read_bytes(), audio_path.name,
            target_sample_rate=settings.canonical_sample_rate,
            maximum_duration_seconds=settings.max_source_duration_seconds,
            ffmpeg_path=settings.local_ffmpeg_path,
        )
    except (OSError, AudioDecodeError, ValueError) as error:
        base.update({"preprocess_rejection_reasons": ["AUDIO_DECODE_ERROR"], "quality_flags": [str(error)], "voiced_duration_seconds": None, "voiced_sample_count": None})
        return base, None
    try:
        segments = vad.detect(normalized.waveform, settings.canonical_sample_rate)
    except Exception as error:
        base.update({"preprocess_rejection_reasons": ["VOICE_ACTIVITY_MODEL_UNAVAILABLE"], "quality_flags": [str(error)], "voiced_duration_seconds": None, "voiced_sample_count": None})
        return base, None
    quality = assess_quality(normalized.waveform, segments, settings.canonical_sample_rate)
    voiced_audio = extract_voiced_audio(normalized.waveform, segments, settings.canonical_sample_rate)
    reasons: list[str] = []
    if "EXTREME_CLIPPING" in quality.flags:
        reasons.append("EXTREME_CLIPPING")
    if "LOW_SNR_PROXY" in quality.flags:
        reasons.append("LOW_SNR_PROXY")
    base.update({
        "preprocess_rejection_reasons": reasons,
        "quality_flags": list(quality.flags),
        "voiced_duration_seconds": quality.voiced_duration_seconds,
        "voiced_sample_count": int(voiced_audio.size),
    })
    return base, voiced_audio


def _empty_policy_result(base: dict[str, Any], policy: Policy, reasons: list[str], construction: str = "not_constructed") -> dict[str, Any]:
    return {
        **base,
        "policy_id": policy.policy_id,
        "policy_minimum_voiced_samples": policy.minimum_voiced_samples,
        "policy_minimum_voiced_duration_seconds": policy.minimum_voiced_duration_seconds,
        "eligible": False,
        "scored": False,
        "rejection_reasons": reasons,
        "construction_type": construction,
        "constructed_sample_count": None,
        "window_starts_samples": [],
        "windows_analysed": 0,
        "per_window_logits": [],
        "per_window_probabilities": [],
        "aggregated_logits": None,
        "spoof_probability": None,
        "bonafide_probability": None,
        "final_aggregated_score": None,
    }


def _evaluate_policy_from_base(base: dict[str, Any], voiced_audio: np.ndarray | None, policy: Policy, adapter: Any, deps: dict[str, Any], cache: dict[str, dict[str, Any]]) -> dict[str, Any]:
    if voiced_audio is None:
        return _empty_policy_result(base, policy, list(base["preprocess_rejection_reasons"]))
    eligible, construction, model_audio = prepare_policy_audio(voiced_audio, policy, adapter.window_samples)
    if not eligible:
        return _empty_policy_result(base, policy, [*base["preprocess_rejection_reasons"], "INSUFFICIENT_VOICED_DURATION"])
    if base["preprocess_rejection_reasons"]:
        return _empty_policy_result(base, policy, list(base["preprocess_rejection_reasons"]), construction)
    assert model_audio is not None
    try:
        evidence = cache.get(construction)
        if evidence is None:
            evidence = _predict_with_audit(adapter, model_audio, deps)
            cache[construction] = evidence
    except Exception as error:
        return _empty_policy_result(base, policy, ["ANTI_SPOOF_MODEL_UNAVAILABLE"], construction)
    return {
        **base,
        "policy_id": policy.policy_id,
        "policy_minimum_voiced_samples": policy.minimum_voiced_samples,
        "policy_minimum_voiced_duration_seconds": policy.minimum_voiced_duration_seconds,
        "eligible": True,
        "scored": True,
        "rejection_reasons": [],
        "construction_type": construction,
        "constructed_sample_count": int(model_audio.size),
        "windows_analysed": len(evidence["window_starts_samples"]),
        **evidence,
    }


def _duration_bin(seconds: float | None) -> str:
    if seconds is None:
        return "unavailable"
    for boundary in (1.0, 1.5, 2.0, 3.0, 4.0375):
        if seconds < boundary:
            return f"<{boundary:g}s"
    return ">=4.0375s"


def summarize_policy(results: list[dict[str, Any]], speaker_to_fold: dict[str, str]) -> tuple[dict[str, Any], dict[str, Any]]:
    total = len(results)
    scored = [item for item in results if item["scored"]]
    rejected = [item for item in results if not item["scored"]]
    coverage: dict[str, Any] = {"total_records": total, "eligible_scored_records": len(scored), "rejected_records": len(rejected), "overall_coverage_percent": 100 * len(scored) / total if total else 0.0}
    class_coverage: dict[str, Any] = {}
    for label in LABELS:
        subset = [item for item in results if item["ground_truth_label"] == label]
        accepted = [item for item in subset if item["scored"]]
        class_coverage[label] = {"total": len(subset), "eligible_scored": len(accepted), "coverage_percent": 100 * len(accepted) / len(subset) if subset else 0.0}
    coverage["by_label"] = class_coverage
    coverage["bonafide_minus_spoof_coverage_percentage_points"] = class_coverage["bonafide"]["coverage_percent"] - class_coverage["spoof"]["coverage_percent"]
    reasons = Counter(reason for item in rejected for reason in item["rejection_reasons"])
    duration_coverage: dict[str, dict[str, int]] = {}
    for item in results:
        bucket = _duration_bin(item["voiced_duration_seconds"])
        entry = duration_coverage.setdefault(bucket, {"total": 0, "scored": 0})
        entry["total"] += 1
        entry["scored"] += int(item["scored"])
    folds: dict[str, Any] = {}
    oof: list[dict[str, Any]] = []
    for fold_id in sorted(set(speaker_to_fold.values())):
        fold_results = [item for item in results if item["fold_id"] == fold_id]
        folds[fold_id] = {**_metric_summary(fold_results), "total_records": len(fold_results), "eligible_population_notice": "Metrics use only this held-out fold's eligible/scored records; EER threshold is descriptive, not calibrated or serving."}
        oof.extend(fold_results)
    oof_metrics = _metric_summary(oof)
    thresholds = [value["descriptive_eer_threshold"] for value in folds.values() if value["descriptive_eer_threshold"] is not None]
    threshold_stability = {"count": len(thresholds), "min": min(thresholds) if thresholds else None, "max": max(thresholds) if thresholds else None, "standard_deviation": float(np.std(thresholds)) if thresholds else None}
    summary = {
        "coverage": coverage,
        "rejection_reasons": {reason: {"count": count, "percent_of_total": 100 * count / total if total else 0.0} for reason, count in sorted(reasons.items())},
        "discrimination_eligible_population": {**_metric_summary(results), "notice": "Conditional on eligible/scored records only; not comparable to official fixed-window benchmark metrics."},
        "audio_input": {
            "duration_bin_coverage": duration_coverage,
            "short_scored_count": sum(item["scored"] and item["construction_type"] != "native" for item in results),
            "native_scored_count": sum(item["scored"] and item["construction_type"] == "native" for item in results),
            "window_count_distribution": dict(sorted(Counter(item["windows_analysed"] for item in scored).items())),
        },
        "reliability": {"runtime_failures": reasons.get("ANTI_SPOOF_MODEL_UNAVAILABLE", 0), "decode_failures": reasons.get("AUDIO_DECODE_ERROR", 0), "vad_failures": reasons.get("VOICE_ACTIVITY_MODEL_UNAVAILABLE", 0)},
        "cross_validation": {"fold_metrics": folds, "aggregate_out_of_fold": {**oof_metrics, "notice": "Every utterance is reported in its assigned held-out speaker fold. No calibration or serving operating point is selected."}, "threshold_stability": threshold_stability},
    }
    return summary, folds


def paired_comparison(left_id: str, right_id: str, left: list[dict[str, Any]], right: list[dict[str, Any]]) -> dict[str, Any]:
    left_scored = {item["utterance_id"]: item for item in left if item["scored"]}
    right_scored = {item["utterance_id"]: item for item in right if item["scored"]}
    if set(left_scored) != set(right_scored):
        raise ValueError(f"{left_id}/{right_id} do not have identical eligible utterance IDs.")
    left_metrics, right_metrics = _metric_summary(left), _metric_summary(right)
    ids = sorted(left_scored)
    left_scores = [float(left_scored[item_id]["final_aggregated_score"]) for item_id in ids]
    right_scores = [float(right_scored[item_id]["final_aggregated_score"]) for item_id in ids]
    left_logits = [float(left_scored[item_id]["aggregated_logits"][0]) for item_id in ids]
    right_logits = [float(right_scored[item_id]["aggregated_logits"][0]) for item_id in ids]
    disagreements: dict[str, int | None] = {}
    for name, threshold in ((left_id, left_metrics["descriptive_eer_threshold"]), (right_id, right_metrics["descriptive_eer_threshold"])):
        disagreements[name] = None if threshold is None else sum((a >= threshold) != (b >= threshold) for a, b in zip(left_scores, right_scores))
    return {
        "left_policy": left_id,
        "right_policy": right_id,
        "paired_eligible_count": len(ids),
        "eligible_id_sets_identical": True,
        "spoof_logit_delta_left_minus_right": {"mean": float(np.mean(np.subtract(left_logits, right_logits))), "median": float(np.median(np.subtract(left_logits, right_logits)))},
        "spoof_probability_delta_left_minus_right": {"mean": float(np.mean(np.subtract(left_scores, right_scores))), "median": float(np.median(np.subtract(left_scores, right_scores)))},
        "spearman_rank_correlation": _spearman(left_scores, right_scores),
        "decision_disagreement_count_at_descriptive_eer_threshold": disagreements,
        "notice": "Both descriptive EER thresholds are reported because neither is a serving threshold and choosing one as common would privilege that policy.",
    }


def _runtime_information(deps: dict[str, Any]) -> dict[str, Any]:
    torch = deps["torch"]
    cuda_available = bool(torch.cuda.is_available())
    return {
        "python_version": sys.version,
        "platform": platform.platform(),
        "numpy_version": np.__version__,
        "torch_version": str(torch.__version__),
        "cuda_available": cuda_available,
        "cuda_device": torch.cuda.get_device_name(0) if cuda_available else None,
    }


def _output_directory(output_root: Path) -> Path:
    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    output = output_root / f"short_voiced_audio_policy_dev_{timestamp}"
    if output.exists():
        raise FileExistsError(f"Refusing to reuse output directory: {output}")
    return output


def run_dev_experiment(config_path: Path) -> Path:
    """Run the explicitly requested full dev experiment; never call this implicitly."""

    config, paths, policies = load_experiment_config(config_path)
    items, speaker_to_fold = build_and_validate_folds(config, paths["dev_protocol"])
    deps, adapter_builder = _load_production_support()
    settings, vad, adapter = adapter_builder(paths["checkpoint"], config, deps)
    output = _output_directory(paths["output_root"])
    output.mkdir(parents=True, exist_ok=False)
    manifest = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "experiment_version": config["experiment_version"],
        "checkpoint_path": str(paths["checkpoint"]),
        "checkpoint_sha256": _sha256(paths["checkpoint"]),
        "config_path": str(config_path.resolve()),
        "config_sha256": _sha256(config_path.resolve()),
        "dev_protocol": str(paths["dev_protocol"]),
        "dev_protocol_sha256": _sha256(paths["dev_protocol"]),
        "dev_audio_directory": str(paths["dev_audio"]),
        "candidate_policies": [policy.__dict__ for policy in policies],
        "speaker_to_fold": speaker_to_fold,
        "source_hashes": _source_hashes(config_path.resolve()),
        "git_commit": _git_commit(),
        "runtime": _runtime_information(deps),
        "determinism": "No random crop or augmentation. Short construction uses deterministic np.tile or right zero padding; native window selection reuses production adapter.",
        "eval_access": "prohibited; this configuration and evaluator contain only dev paths",
    }
    (output / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    policy_results: dict[str, list[dict[str, Any]]] = {policy.policy_id: [] for policy in policies}
    handles: dict[str, Any] = {}
    try:
        for policy in policies:
            policy_dir = output / policy.policy_id
            policy_dir.mkdir(exist_ok=False)
            handles[policy.policy_id] = (policy_dir / "utterance_results.jsonl").open("x", encoding="utf-8")
        for item in items:
            base, voiced_audio = _base_preprocess(item, paths["dev_audio"] / f"{item.utterance_id}.flac", settings, vad, deps)
            cache: dict[str, dict[str, Any]] = {}
            for policy in policies:
                result = _evaluate_policy_from_base(base, voiced_audio, policy, adapter, deps, cache)
                policy_results[policy.policy_id].append(result)
                handles[policy.policy_id].write(json.dumps(result) + "\n")
    finally:
        for handle in handles.values():
            handle.close()
    summaries: dict[str, Any] = {}
    fold_metrics: dict[str, Any] = {}
    for policy in policies:
        summary, folds = summarize_policy(policy_results[policy.policy_id], speaker_to_fold)
        summaries[policy.policy_id] = summary
        fold_metrics[policy.policy_id] = folds
        (output / policy.policy_id / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    pairs = [paired_comparison(left, right, policy_results[left], policy_results[right]) for left, right in (("T1", "Z1"), ("T1.5", "Z1.5"), ("T2", "Z2"), ("T3", "Z3"))]
    (output / "paired_comparisons.json").write_text(json.dumps(pairs, indent=2), encoding="utf-8")
    (output / "fold_metrics.json").write_text(json.dumps(fold_metrics, indent=2), encoding="utf-8")
    (output / "summary.json").write_text(json.dumps({"policies": summaries, "selection_notice": "No policy or serving threshold is selected by this evaluator. EER/AUC are descriptive and conditional on each policy's eligible population."}, indent=2), encoding="utf-8")
    return output


def main() -> int:
    parser = argparse.ArgumentParser(description="Dev-only short voiced-audio policy experiment")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--validate-only", action="store_true", help="Read and validate config/dev protocol/folds only; no model or audio inference.")
    parser.add_argument("--run", action="store_true", help="Required to process all 24,844 dev utterances.")
    args = parser.parse_args()
    if args.validate_only == args.run:
        parser.error("Choose exactly one of --validate-only or --run.")
    config, paths, policies = load_experiment_config(args.config)
    items, mapping = build_and_validate_folds(config, paths["dev_protocol"])
    if args.validate_only:
        print(json.dumps({"status": "validated", "dev_records": len(items), "policies": [policy.policy_id for policy in policies], "speaker_to_fold": mapping, "eval_access": "not configured"}, indent=2))
        return 0
    output = run_dev_experiment(args.config)
    print(json.dumps({"status": "completed", "output_directory": str(output)}, indent=2))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileNotFoundError, RuntimeError, ValueError, OSError, KeyError) as error:
        print(f"Experiment aborted: {error}", file=sys.stderr)
        raise SystemExit(2) from error
