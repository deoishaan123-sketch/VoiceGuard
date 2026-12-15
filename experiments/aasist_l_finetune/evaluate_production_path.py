"""Production-path compatibility evaluator for an AASIST-L experiment checkpoint.

This is deliberately separate from the benchmark evaluator.  It calls VoxGuard's
production normalizer, VAD, quality helpers, and AASISTL adapter, so it measures
the deployed evidence gate rather than the upstream ASVspoof fixed-window loader.
Full split processing requires --run; --smoke-test evaluates one pinned dev item.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import random
import sys
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

EXPERIMENT_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = EXPERIMENT_ROOT.parents[1]
ML_SERVICE_ROOT = PROJECT_ROOT / "ml-service"
RUNS_ROOT = EXPERIMENT_ROOT / "runs"
FROZEN_EVAL_SPOOF_PROBABILITY_THRESHOLD = 0.986800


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
        raise ValueError(f"JSON object required: {path}")  # noqa: TRY004 - caller reports malformed input uniformly.
    return value


def _resolve(config_path: Path, relative_path: str) -> Path:
    resolved = (config_path.parent / relative_path).resolve()
    if not resolved.is_relative_to(PROJECT_ROOT):
        raise ValueError(f"Configured path escapes the VoxGuard project: {resolved}")
    return resolved


def _load_config(config_path: Path) -> tuple[dict[str, Any], dict[str, Path]]:
    config = _read_json(config_path)
    dataset = config.get("dataset")
    if not isinstance(dataset, dict):
        raise ValueError("Configuration has no dataset section.")  # noqa: TRY004 - invalid configuration value.
    dataset_root = _resolve(config_path, str(dataset["root"]))
    output_root = _resolve(config_path, str(config["output"]["root"]))
    paths = {"dataset_root": dataset_root, "output_root": output_root}
    for split in ("dev", "eval"):
        split_config = dataset.get(split)
        if not isinstance(split_config, dict):
            raise ValueError(f"Configuration has no {split} dataset section.")  # noqa: TRY004 - invalid configuration value.
        paths[f"{split}_audio"] = (dataset_root / split_config["audio_dir"]).resolve()
        paths[f"{split}_protocol"] = (dataset_root / split_config["protocol"]).resolve()
        if not paths[f"{split}_audio"].is_dir():
            raise FileNotFoundError(f"Missing {split} audio directory: {paths[f'{split}_audio']}")
        if not paths[f"{split}_protocol"].is_file():
            raise FileNotFoundError(f"Missing {split} protocol: {paths[f'{split}_protocol']}")
    if paths["output_root"].is_relative_to(RUNS_ROOT.resolve()):
        raise ValueError("Production-path outputs must not be placed in a completed benchmark run.")
    return config, paths


def _load_production_dependencies() -> dict[str, Any]:
    if str(ML_SERVICE_ROOT) not in sys.path:
        sys.path.insert(0, str(ML_SERVICE_ROOT))
    try:
        import numpy as np
        import torch
        from app.inference.antispoof import AASISTL
        from app.inference.model_registry import ModelRegistry
        from app.inference.vad import SileroVAD
        from app.services.audio_normalize import AudioDecodeError, decode_and_normalize
        from app.services.quality import assess_quality, extract_voiced_audio
        from app.settings import Settings
    except ImportError as error:
        raise RuntimeError(
            "The VoiceGuard production environment is unavailable. Use ml-service/.venv for this evaluator."
        ) from error
    return {
        "np": np,
        "torch": torch,
        "AASISTL": AASISTL,
        "ModelRegistry": ModelRegistry,
        "SileroVAD": SileroVAD,
        "AudioDecodeError": AudioDecodeError,
        "decode_and_normalize": decode_and_normalize,
        "assess_quality": assess_quality,
        "extract_voiced_audio": extract_voiced_audio,
        "Settings": Settings,
    }


def _safe_experiment_state(checkpoint_path: Path, deps: dict[str, Any]) -> dict[str, Any]:
    """Load only tensor model state from the trusted VoxGuard experiment wrapper."""

    np = deps["np"]
    torch = deps["torch"]
    safe_numpy_types = [np._core.multiarray.scalar, np.dtype, type(np.dtype("float64"))]
    try:
        with torch.serialization.safe_globals(safe_numpy_types):
            payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    except Exception as error:
        raise ValueError("Restricted checkpoint loading failed; refusing unsafe deserialization.") from error
    if not isinstance(payload, dict) or payload.get("checkpoint_kind") != "VoxGuard experiment checkpoint":
        raise ValueError("Checkpoint is not a recognized VoxGuard experiment checkpoint.")
    state_dict = payload.get("model_state_dict")
    if not isinstance(state_dict, dict) or not state_dict:
        raise ValueError("Checkpoint does not contain a model_state_dict.")
    if any(not isinstance(value, torch.Tensor) for value in state_dict.values()):
        raise ValueError("Checkpoint model_state_dict contains a non-tensor value.")
    return state_dict


def _build_production_adapter(
    checkpoint_path: Path | None,
    config: dict[str, Any],
    deps: dict[str, Any],
    *,
    upstream: bool,
) -> tuple[Any, Any, Any, Path, str]:
    """Use production AASISTL methods while substituting experiment checkpoint tensors.

    AASISTL normally verifies and loads the immutable production baseline weight.
    In upstream mode, retain that registry-verified loading path unchanged. Otherwise,
    keep its production windowing/precision/scoring methods intact while loading the
    separately verified experiment wrapper into the same adapter.
    """

    AASISTL = deps["AASISTL"]
    ModelRegistry = deps["ModelRegistry"]
    Settings = deps["Settings"]
    SileroVAD = deps["SileroVAD"]
    settings = Settings()
    contract = config["production_contract"]
    expected = {
        "canonical_sample_rate": int(contract["canonical_sample_rate"]),
        "max_source_duration_seconds": float(contract["max_source_duration_seconds"]),
        "max_inference_windows": int(contract["max_inference_windows"]),
        "min_window_hop_samples": int(contract["min_window_hop_samples"]),
        "window_samples": int(contract["window_samples"]),
    }
    actual = {
        "canonical_sample_rate": settings.canonical_sample_rate,
        "max_source_duration_seconds": settings.max_source_duration_seconds,
        "max_inference_windows": settings.max_inference_windows,
        "min_window_hop_samples": settings.min_window_hop_samples,
        "window_samples": AASISTL.window_samples,
    }
    if actual != expected:
        raise ValueError(f"Production settings differ from the pinned experiment contract: {actual}")

    registry = ModelRegistry(settings.model_manifest_path, settings.model_root)
    adapter = AASISTL(
        registry,
        max_windows=settings.max_inference_windows,
        min_window_hop_samples=settings.min_window_hop_samples,
    )
    vad = SileroVAD(registry)
    if upstream:
        adapter.ensure_loaded()
        artifact = registry.require_verified("aasist_l_checkpoint")
        if artifact.sha256 is None:
            raise RuntimeError("Registry-verified upstream checkpoint has no SHA-256.")
        return settings, vad, adapter, artifact.path, artifact.sha256

    if checkpoint_path is None:
        raise ValueError("An experiment checkpoint is required unless --upstream is set.")
    source_root = registry.require_source_checkout("aasist_source").path
    if str(source_root) not in sys.path:
        sys.path.insert(0, str(source_root))
    try:
        module = importlib.import_module("models.AASIST")
    except ImportError as error:
        raise RuntimeError("The verified AASIST source could not be imported.") from error
    state_dict = _safe_experiment_state(checkpoint_path, deps)
    try:
        adapter._model = adapter._build_model(
            module,
            registry.manifest["models"]["aasist_l"]["architecture"],
            state_dict,
            adapter._device,
        )
    except (RuntimeError, ValueError, KeyError, OSError) as error:
        raise RuntimeError("Experiment checkpoint could not initialise in the production AASISTL adapter.") from error
    adapter._checkpoint_sha256 = _sha256(checkpoint_path)
    return settings, vad, adapter, checkpoint_path, adapter._checkpoint_sha256


def _protocol_items(protocol_path: Path) -> list[tuple[str, Literal["bonafide", "spoof"]]]:
    items: list[tuple[str, Literal["bonafide", "spoof"]]] = []
    for line in protocol_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        fields = line.split()
        if len(fields) != 5 or fields[4] not in {"bonafide", "spoof"}:
            raise ValueError(f"Malformed protocol row: {line!r}")
        items.append((fields[1], fields[4]))
    if len({item_id for item_id, _label in items}) != len(items):
        raise ValueError(f"Protocol has duplicate utterance IDs: {protocol_path}")
    return items


def _stratified_protocol_subset(
    items: list[tuple[str, Literal["bonafide", "spoof"]]],
    max_items: int | None,
    subset_seed: int,
) -> list[tuple[str, Literal["bonafide", "spoof"]]]:
    """Select a seeded, label-proportional protocol subset in protocol order."""

    if max_items is None or max_items >= len(items):
        return items
    if max_items < 1:
        raise ValueError("max_items must be at least one.")

    by_label: dict[Literal["bonafide", "spoof"], list[tuple[str, Literal["bonafide", "spoof"]]]] = {
        "bonafide": [],
        "spoof": [],
    }
    for item in items:
        by_label[item[1]].append(item)

    total = len(items)
    quotas = {
        label: (max_items * len(label_items)) // total
        for label, label_items in by_label.items()
    }
    remaining = max_items - sum(quotas.values())
    ranked_remainders = sorted(
        by_label,
        key=lambda label: (
            -(max_items * len(by_label[label]) % total),
            label,
        ),
    )
    for label in ranked_remainders[:remaining]:
        quotas[label] += 1

    if max_items >= len(by_label):
        for label in by_label:
            if quotas[label] == 0:
                donor = max(by_label, key=lambda candidate: (quotas[candidate], candidate))
                if quotas[donor] > 1:
                    quotas[donor] -= 1
                    quotas[label] = 1

    rng = random.Random(subset_seed)
    selected_ids = {
        item_id
        for label, label_items in by_label.items()
        for item_id, _label in rng.sample(label_items, quotas[label])
    }
    return [item for item in items if item[0] in selected_ids]


def _result(
    *,
    utterance_id: str,
    label: Literal["bonafide", "spoof"],
    accepted: bool,
    reasons: list[str],
    voiced_duration_seconds: float | None,
    windows_analysed: int | None,
    spoof_probability: float | None,
    bonafide_probability: float | None,
    quality_flags: list[str],
) -> dict[str, Any]:
    result = {
        "utterance_id": utterance_id,
        "ground_truth_label": label,
        "accepted": accepted,
        "rejection_reasons": reasons,
        "voiced_duration_seconds": voiced_duration_seconds,
        "windows_analysed": windows_analysed,
        "spoof_probability": spoof_probability,
        "bonafide_probability": bonafide_probability,
        "quality_flags": quality_flags,
    }
    required = {
        "utterance_id", "ground_truth_label", "accepted", "rejection_reasons",
        "voiced_duration_seconds", "windows_analysed", "spoof_probability",
        "bonafide_probability", "quality_flags",
    }
    if set(result) != required or (accepted and spoof_probability is None):
        raise RuntimeError("Invalid production-path result schema.")
    return result


def _evaluate_item(
    item_id: str,
    label: Literal["bonafide", "spoof"],
    audio_path: Path,
    settings: Any,
    vad: Any,
    adapter: Any,
    deps: dict[str, Any],
) -> dict[str, Any]:
    """Invoke the same preprocessing and evidence gate used by AudioAnalysisService."""

    decode_and_normalize = deps["decode_and_normalize"]
    AudioDecodeError = deps["AudioDecodeError"]
    assess_quality = deps["assess_quality"]
    extract_voiced_audio = deps["extract_voiced_audio"]
    try:
        normalized = decode_and_normalize(
            audio_path.read_bytes(),
            audio_path.name,
            target_sample_rate=settings.canonical_sample_rate,
            maximum_duration_seconds=settings.max_source_duration_seconds,
            ffmpeg_path=settings.local_ffmpeg_path,
        )
    except (OSError, AudioDecodeError, ValueError) as error:
        return _result(
            utterance_id=item_id, label=label, accepted=False,
            reasons=["AUDIO_DECODE_ERROR"], voiced_duration_seconds=None,
            windows_analysed=None, spoof_probability=None, bonafide_probability=None,
            quality_flags=[str(error)],
        )

    try:
        segments = vad.detect(normalized.waveform, settings.canonical_sample_rate)
    except Exception as error:  # noqa: BLE001 - production VAD failures are evidence rejections.
        return _result(
            utterance_id=item_id, label=label, accepted=False,
            reasons=["VOICE_ACTIVITY_MODEL_UNAVAILABLE"], voiced_duration_seconds=None,
            windows_analysed=None, spoof_probability=None, bonafide_probability=None,
            quality_flags=[str(error)],
        )

    quality = assess_quality(normalized.waveform, segments, settings.canonical_sample_rate)
    voiced_audio = extract_voiced_audio(normalized.waveform, segments, settings.canonical_sample_rate)
    reasons: list[str] = []
    if quality.voiced_duration_seconds < settings.min_voiced_duration_seconds:
        quality.flags.append("INSUFFICIENT_VOICED_DURATION")
        reasons.append("INSUFFICIENT_VOICED_DURATION")
    if "EXTREME_CLIPPING" in quality.flags:
        reasons.append("EXTREME_CLIPPING")
    if "LOW_SNR_PROXY" in quality.flags:
        reasons.append("LOW_SNR_PROXY")
    if reasons:
        return _result(
            utterance_id=item_id, label=label, accepted=False, reasons=reasons,
            voiced_duration_seconds=quality.voiced_duration_seconds, windows_analysed=None,
            spoof_probability=None, bonafide_probability=None, quality_flags=quality.flags,
        )

    try:
        output = adapter.predict(voiced_audio)
    except Exception as error:  # noqa: BLE001 - inference failures are evidence rejections.
        return _result(
            utterance_id=item_id, label=label, accepted=False,
            reasons=["ANTI_SPOOF_MODEL_UNAVAILABLE"], voiced_duration_seconds=quality.voiced_duration_seconds,
            windows_analysed=None, spoof_probability=None, bonafide_probability=None,
            quality_flags=[*quality.flags, str(error)],
        )
    return _result(
        utterance_id=item_id, label=label, accepted=True, reasons=[],
        voiced_duration_seconds=quality.voiced_duration_seconds,
        windows_analysed=output.windows_analysed,
        spoof_probability=output.spoof_probability,
        bonafide_probability=output.bonafide_probability,
        quality_flags=quality.flags,
    )


def _summarize(results: list[dict[str, Any]], deps: dict[str, Any]) -> dict[str, Any]:
    by_label: dict[str, dict[str, Any]] = {}
    rejection_reasons: Counter[str] = Counter()
    for label in ("bonafide", "spoof"):
        subset = [result for result in results if result["ground_truth_label"] == label]
        accepted = [result for result in subset if result["accepted"]]
        rejected = [result for result in subset if not result["accepted"]]
        for result in rejected:
            rejection_reasons.update(result["rejection_reasons"])
        total = len(subset)
        by_label[label] = {
            "total": total,
            "accepted": len(accepted),
            "rejected": len(rejected),
            "acceptance_rate_percent": (100 * len(accepted) / total) if total else 0.0,
            "rejection_rate_percent": (100 * len(rejected) / total) if total else 0.0,
        }

    accepted = [result for result in results if result["accepted"]]
    accepted_bonafide = [result for result in accepted if result["ground_truth_label"] == "bonafide"]
    accepted_spoof = [result for result in accepted if result["ground_truth_label"] == "spoof"]
    eer_percent: float | None = None
    eer_threshold: float | None = None
    if accepted_bonafide and accepted_spoof:
        source_root = PROJECT_ROOT / "models" / "aasist-source"
        if str(source_root) not in sys.path:
            sys.path.insert(0, str(source_root))
        from evaluation import compute_eer

        np = deps["np"]
        eer, threshold = compute_eer(
            np.asarray([result["bonafide_probability"] for result in accepted_bonafide]),
            np.asarray([result["bonafide_probability"] for result in accepted_spoof]),
        )
        eer_percent = float(eer * 100)
        eer_threshold = float(threshold)

    total = len(results)
    return {
        "total": total,
        "accepted": len(accepted),
        "rejected": total - len(accepted),
        "acceptance_rate_percent": (100 * len(accepted) / total) if total else 0.0,
        "rejection_rate_percent": (100 * (total - len(accepted)) / total) if total else 0.0,
        "coverage_by_label": by_label,
        "rejection_reasons": dict(sorted(rejection_reasons.items())),
        "eer_percent_accepted_only": eer_percent,
        "eer_threshold_bonafide_probability_accepted_only": eer_threshold,
        "eer_notice": (
            "Computed only on production-accepted samples; it is not comparable to the official fixed-window EER."
            if eer_percent is not None else "EER unavailable because accepted samples did not include both labels."
        ),
    }


def _summarize_frozen_eval(
    results: list[dict[str, Any]],
    threshold: float,
) -> dict[str, Any]:
    """Report coverage and the pinned DEV operating point without eval fitting."""

    by_label: dict[str, dict[str, Any]] = {}
    rejection_reasons: Counter[str] = Counter()
    for label in ("bonafide", "spoof"):
        subset = [result for result in results if result["ground_truth_label"] == label]
        accepted_for_label = [result for result in subset if result["accepted"]]
        rejected = [result for result in subset if not result["accepted"]]
        for result in rejected:
            rejection_reasons.update(result["rejection_reasons"])
        total_for_label = len(subset)
        by_label[label] = {
            "total": total_for_label,
            "accepted": len(accepted_for_label),
            "rejected": len(rejected),
            "acceptance_rate_percent": (
                100 * len(accepted_for_label) / total_for_label if total_for_label else 0.0
            ),
            "rejection_rate_percent": (
                100 * len(rejected) / total_for_label if total_for_label else 0.0
            ),
        }

    accepted = [result for result in results if result["accepted"]]
    true_positive = sum(
        result["ground_truth_label"] == "spoof" and result["spoof_probability"] >= threshold
        for result in accepted
    )
    true_negative = sum(
        result["ground_truth_label"] == "bonafide" and result["spoof_probability"] < threshold
        for result in accepted
    )
    false_positive = sum(
        result["ground_truth_label"] == "bonafide" and result["spoof_probability"] >= threshold
        for result in accepted
    )
    false_negative = sum(
        result["ground_truth_label"] == "spoof" and result["spoof_probability"] < threshold
        for result in accepted
    )
    accepted_bonafide = true_negative + false_positive
    accepted_spoof = true_positive + false_negative
    accepted_total = len(accepted)
    total = len(results)
    classification_notice = (
        "Classification metrics use accepted/scored samples only. Rejected samples are not model decisions "
        "and are excluded from classification metrics."
    )
    return {
        "total": total,
        "accepted": accepted_total,
        "rejected": total - accepted_total,
        "acceptance_rate_percent": (100 * accepted_total / total) if total else 0.0,
        "rejection_rate_percent": (100 * (total - accepted_total) / total) if total else 0.0,
        "coverage_by_label": by_label,
        "rejection_reasons": dict(sorted(rejection_reasons.items())),
        "classification_metrics_population_notice": classification_notice,
        "accepted_only_classification_metrics": {
            "positive_class": "spoof",
            "decision_rule": "spoof iff spoof_probability >= frozen_spoof_probability_threshold",
            "true_positive": true_positive,
            "true_negative": true_negative,
            "false_positive": false_positive,
            "false_negative": false_negative,
            "false_positive_rate_percent": (
                100 * false_positive / accepted_bonafide if accepted_bonafide else None
            ),
            "false_negative_rate_percent": (
                100 * false_negative / accepted_spoof if accepted_spoof else None
            ),
            "accuracy_percent": (
                100 * (true_positive + true_negative) / accepted_total if accepted_total else None
            ),
            "population_notice": classification_notice,
        },
    }


def _validate_frozen_eval_config(
    checkpoint_path: Path,
    config_path: Path,
    config: dict[str, Any],
) -> dict[str, Any]:
    """Fail closed before eval processing unless all pinned inputs match exactly."""

    checkpoint_config = config.get("checkpoint")
    calibration_config = config.get("calibration")
    if not isinstance(checkpoint_config, dict) or not isinstance(calibration_config, dict):
        raise ValueError(  # noqa: TRY004 - invalid configuration value.
            "Eval requires pinned checkpoint and calibration configuration."
        )

    configured_checkpoint_path = _resolve(config_path, str(checkpoint_config.get("path", "")))
    expected_checkpoint_sha256 = checkpoint_config.get("expected_sha256")
    if checkpoint_path != configured_checkpoint_path:
        raise ValueError("Eval checkpoint path does not match the pinned configuration.")
    if not isinstance(expected_checkpoint_sha256, str) or _sha256(checkpoint_path) != expected_checkpoint_sha256:
        raise ValueError("Frozen eval checkpoint SHA-256 mismatch.")

    calibration_path = _resolve(config_path, str(calibration_config.get("artifact_path", "")))
    expected_calibration_sha256 = calibration_config.get("expected_sha256")
    if not calibration_path.is_file():
        raise FileNotFoundError(f"Missing frozen calibration artifact: {calibration_path}")
    if not isinstance(expected_calibration_sha256, str) or _sha256(calibration_path) != expected_calibration_sha256:
        raise ValueError("Frozen eval calibration artifact SHA-256 mismatch.")

    threshold = calibration_config.get("frozen_spoof_probability_threshold")
    if (
        not isinstance(threshold, (int, float))
        or isinstance(threshold, bool)
        or float(threshold) != FROZEN_EVAL_SPOOF_PROBABILITY_THRESHOLD
    ):
        raise ValueError("Frozen eval spoof threshold must be exactly 0.986800.")
    calibration_artifact = _read_json(calibration_path)
    if calibration_artifact.get("candidate_spoof_probability_threshold") != float(threshold):
        raise ValueError("Frozen eval threshold does not match the calibration artifact.")
    provenance = calibration_artifact.get("provenance")
    if not isinstance(provenance, dict):
        raise ValueError("Frozen calibration artifact has no provenance object.")  # noqa: TRY004 - invalid artifact value.
    return {
        "calibration_artifact_path": str(calibration_path),
        "calibration_artifact_sha256": expected_calibration_sha256,
        "calibration_artifact_provenance": provenance,
        "expected_checkpoint_sha256": expected_checkpoint_sha256,
        "frozen_spoof_probability_threshold": float(threshold),
    }


def _output_directory(output_root: Path, split: str) -> Path:
    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    output = output_root / f"production_path_{split}_{timestamp}"
    if output.exists():
        raise FileExistsError(f"Refusing to reuse an existing output directory: {output}")
    return output


def _run_split(
    split: Literal["dev", "eval"],
    checkpoint_path: Path,
    checkpoint_sha256: str,
    config_path: Path,
    config: dict[str, Any],
    paths: dict[str, Path],
    settings: Any,
    vad: Any,
    adapter: Any,
    deps: dict[str, Any],
    max_items: int | None,
    subset_seed: int,
    frozen_eval: dict[str, Any] | None = None,
) -> Path:
    items = _stratified_protocol_subset(
        _protocol_items(paths[f"{split}_protocol"]), max_items, subset_seed
    )
    output = _output_directory(paths["output_root"], split)
    output.mkdir(parents=True, exist_ok=False)
    results_path = output / "utterance_results.jsonl"
    results: list[dict[str, Any]] = []
    with results_path.open("w", encoding="utf-8") as handle:
        for item_id, label in items:
            result = _evaluate_item(
                item_id, label, paths[f"{split}_audio"] / f"{item_id}.flac", settings, vad, adapter, deps
            )
            results.append(result)
            handle.write(json.dumps(result) + "\n")
    if split == "eval":
        if frozen_eval is None:
            raise RuntimeError("Eval requires validated frozen calibration inputs.")
        threshold = frozen_eval["frozen_spoof_probability_threshold"]
        summary: dict[str, Any] = {
            "generated_at": datetime.now(UTC).isoformat(),
            "split": split,
            "checkpoint_path": str(checkpoint_path),
            "checkpoint_sha256": checkpoint_sha256,
            "config_path": str(config_path),
            "config_sha256": _sha256(config_path),
            "protocol": str(paths[f"{split}_protocol"]),
            "audio_directory": str(paths[f"{split}_audio"]),
            "max_items": max_items,
            "subset_seed": subset_seed,
            "selected_protocol_items": len(items),
            "per_clip_results_file": str(results_path),
            "preprocessing": "VoiceGuard production decode_and_normalize -> SileroVAD -> quality gate -> extract_voiced_audio -> AASISTL.predict",
            "production_contract": config["production_contract"],
            "threshold_tuning": "disabled",
            "threshold_tuning_notice": "No threshold is estimated or derived from eval scores.",
            "fixed_spoof_probability_threshold": threshold,
            "calibration_artifact_path": frozen_eval["calibration_artifact_path"],
            "calibration_artifact_sha256": frozen_eval["calibration_artifact_sha256"],
            "calibration_artifact_provenance": frozen_eval["calibration_artifact_provenance"],
            "expected_checkpoint_sha256": frozen_eval["expected_checkpoint_sha256"],
            **_summarize_frozen_eval(results, threshold),
        }
    else:
        summary = {
            "generated_at": datetime.now(UTC).isoformat(),
            "split": split,
            "checkpoint_path": str(checkpoint_path),
            "checkpoint_sha256": checkpoint_sha256,
            "config_path": str(config_path),
            "config_sha256": _sha256(config_path),
            "protocol": str(paths[f"{split}_protocol"]),
            "audio_directory": str(paths[f"{split}_audio"]),
            "max_items": max_items,
            "subset_seed": subset_seed,
            "selected_protocol_items": len(items),
            "per_clip_results_file": str(results_path),
            "preprocessing": "VoiceGuard production decode_and_normalize -> SileroVAD -> quality gate -> extract_voiced_audio -> AASISTL.predict",
            "threshold_tuning": "none",
            "production_contract": config["production_contract"],
            **_summarize(results, deps),
        }
    (output / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return output


def _smoke_test(
    checkpoint_path: Path,
    checkpoint_sha256: str,
    config: dict[str, Any],
    paths: dict[str, Path],
    settings: Any,
    vad: Any,
    adapter: Any,
    deps: dict[str, Any],
) -> dict[str, Any]:
    smoke = config["smoke_test"]
    split = str(smoke["split"])
    item_id = str(smoke["utterance_id"])
    if split not in {"dev", "eval"}:
        raise ValueError("smoke_test.split must be dev or eval.")
    labels = dict(_protocol_items(paths[f"{split}_protocol"]))
    if item_id not in labels:
        raise ValueError(f"Smoke-test utterance is not in the {split} protocol: {item_id}")
    result = _evaluate_item(
        item_id, labels[item_id], paths[f"{split}_audio"] / f"{item_id}.flac", settings, vad, adapter, deps
    )
    if not result["accepted"]:
        raise RuntimeError(f"Smoke test did not reach production AASIST inference: {result}")
    payload = {
        "status": "smoke_test_passed",
        "checkpoint_path": str(checkpoint_path),
        "checkpoint_sha256": checkpoint_sha256,
        "production_components": [
            "decode_and_normalize", "SileroVAD.detect", "assess_quality",
            "extract_voiced_audio", "AASISTL.predict",
        ],
        "result": result,
    }
    print(json.dumps(payload, indent=2))
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description="VoiceGuard production-path AASIST-L compatibility evaluator")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--upstream", action="store_true", help="Use the registry-verified official AASIST-L checkpoint.")
    parser.add_argument("--config", type=Path, default=EXPERIMENT_ROOT / "production_path_eval_config.json")
    parser.add_argument("--split", choices=("dev", "eval"))
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--run", action="store_true", help="Required to process an entire split.")
    parser.add_argument("--max-items", type=int, help="Maximum protocol items to score; uses a stratified subset.")
    parser.add_argument("--subset-seed", type=int, default=1234, help="Deterministic seed for --max-items selection.")
    args = parser.parse_args()
    if args.smoke_test == args.run:
        parser.error("Choose exactly one of --smoke-test or --run.")
    if args.run and args.split is None:
        parser.error("--split is required with --run.")
    if args.max_items is not None and args.max_items < 1:
        parser.error("--max-items must be at least one.")
    if args.smoke_test and args.max_items is not None:
        parser.error("--max-items applies only to --run.")
    if args.upstream and args.checkpoint is not None:
        parser.error("--checkpoint cannot be used with --upstream.")
    if not args.upstream and args.checkpoint is None:
        parser.error("--checkpoint is required unless --upstream is set.")
    if args.upstream and args.run and args.split == "eval":
        parser.error("--upstream cannot be used with --split eval --run; frozen eval is pinned to B0.")

    config_path = args.config.resolve()
    config, paths = _load_config(config_path)
    checkpoint_path: Path | None = None
    if not args.upstream:
        checkpoint_path = args.checkpoint.resolve()
        if not checkpoint_path.is_file() or not checkpoint_path.is_relative_to(RUNS_ROOT.resolve()):
            raise FileNotFoundError("Checkpoint must be an existing experiment checkpoint under runs/.")
    frozen_eval = (
        _validate_frozen_eval_config(checkpoint_path, config_path, config)
        if args.run and args.split == "eval"
        else None
    )
    deps = _load_production_dependencies()
    settings, vad, adapter, loaded_checkpoint_path, checkpoint_sha256 = _build_production_adapter(
        checkpoint_path, config, deps, upstream=args.upstream
    )
    if args.smoke_test:
        _smoke_test(loaded_checkpoint_path, checkpoint_sha256, config, paths, settings, vad, adapter, deps)
    else:
        output = _run_split(
            args.split,
            loaded_checkpoint_path,
            checkpoint_sha256,
            config_path,
            config,
            paths,
            settings,
            vad,
            adapter,
            deps,
            args.max_items,
            args.subset_seed,
            frozen_eval,
        )
        print(json.dumps({"status": "completed", "output_directory": str(output)}, indent=2))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileNotFoundError, RuntimeError, ValueError, OSError, KeyError) as error:
        print(f"Production-path evaluation aborted: {error}", file=sys.stderr)
        raise SystemExit(2) from error
