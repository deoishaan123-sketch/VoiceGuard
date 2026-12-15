"""Reproduce AASIST-L scores from immutable production-selected PCM windows."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
ML_SERVICE_ROOT = REPOSITORY_ROOT / "ml-service"
EXPECTED_AUDIO_SHA256 = "ead7189dcff8c9e89f736a62661d65a4945a8020859855ed135b3834f921e6a4"
EXPECTED_CHECKPOINT_SHA256 = (
    "afd7146dbec5b89f96e7a473d646af2e247ced2a0b51af8606ddfc1a3b342845"
)
EXPECTED_SOURCE_REVISION = "a04c9863f63d44471dde8a6abcb3b082b07cd1d1"
WINDOW_STARTS = [0, 168468, 336936]
WINDOW_SAMPLES = 64600
LOGIT_TOLERANCE = 1e-6
PROBABILITY_TOLERANCE = 1e-8
REPEAT_LOGIT_TOLERANCE = 1e-7
REPEAT_PROBABILITY_TOLERANCE = 1e-8


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def load_dependencies() -> dict[str, Any]:
    if str(ML_SERVICE_ROOT) not in sys.path:
        sys.path.insert(0, str(ML_SERVICE_ROOT))
    import numpy as np
    import torch
    from app.inference.antispoof import AASISTL
    from app.inference.model_registry import ModelRegistry
    from app.inference.vad import SileroVAD
    from app.services.audio_normalize import decode_and_normalize
    from app.services.quality import assess_quality, extract_voiced_audio
    from app.settings import Settings

    return {
        "np": np,
        "torch": torch,
        "AASISTL": AASISTL,
        "ModelRegistry": ModelRegistry,
        "SileroVAD": SileroVAD,
        "decode_and_normalize": decode_and_normalize,
        "assess_quality": assess_quality,
        "extract_voiced_audio": extract_voiced_audio,
        "Settings": Settings,
    }


def source_revision_and_status(source_path: Path) -> tuple[str, list[str]]:
    revision = subprocess.run(
        ["git", "-C", str(source_path), "rev-parse", "HEAD"],
        capture_output=True,
        check=True,
        text=True,
        timeout=5,
    ).stdout.strip()
    status = subprocess.run(
        ["git", "-C", str(source_path), "status", "--porcelain"],
        capture_output=True,
        check=True,
        text=True,
        timeout=5,
    ).stdout.splitlines()
    return revision, status


def probabilities(torch: Any, logits: Any) -> list[list[float]]:
    return [
        [float(value) for value in row]
        for row in torch.softmax(logits, dim=1).detach().cpu().tolist()
    ]


def result_rows(torch: Any, logits: Any, adapter: Any, starts: Any) -> dict[str, Any]:
    per_window_logits = [
        [float(value) for value in row]
        for row in logits.detach().cpu().tolist()
    ]
    per_window_probabilities = probabilities(torch, logits)
    aggregate = logits.mean(dim=0)
    aggregate_probabilities = torch.softmax(aggregate, dim=0).detach().cpu().tolist()
    return {
        "execution_device": adapter.execution_device,
        "inference_precision": adapter._inference_precision,  # noqa: SLF001
        "window_starts_samples": [int(value) for value in starts.tolist()],
        "per_window_logits": per_window_logits,
        "per_window_probabilities": per_window_probabilities,
        "aggregated_logits": [float(value) for value in aggregate.detach().cpu().tolist()],
        "final_probabilities": [float(value) for value in aggregate_probabilities],
        "spoof_probability": float(aggregate_probabilities[0]),
        "bonafide_probability": float(aggregate_probabilities[1]),
    }


def make_cpu_adapter(deps: dict[str, Any], settings: Any, registry: Any) -> Any:
    torch = deps["torch"]
    adapter = deps["AASISTL"](
        registry,
        max_windows=settings.max_inference_windows,
        min_window_hop_samples=settings.min_window_hop_samples,
    )
    adapter._device = torch.device("cpu")  # noqa: SLF001
    adapter._autocast_enabled = False  # noqa: SLF001
    adapter._inference_precision = "fp32"  # noqa: SLF001
    adapter._runtime_note = None  # noqa: SLF001
    return adapter


def compare_rows(
    actual: dict[str, Any],
    baseline: dict[str, Any],
    *,
    logit_tolerance: float,
    probability_tolerance: float,
) -> dict[str, Any]:
    def max_delta(key: str) -> float:
        values = [
            abs(float(actual[key][row][column]) - float(baseline[key][row][column]))
            for row in range(len(actual[key]))
            for column in range(len(actual[key][row]))
        ]
        return max(values, default=0.0)

    logit_delta = max_delta("per_window_logits")
    probability_delta = max_delta("per_window_probabilities")
    aggregate_logit_delta = max(
        abs(
            float(actual["aggregated_logits"][index])
            - float(baseline["aggregated_logits"][index])
        )
        for index in range(2)
    )
    aggregate_probability_delta = max(
        abs(
            float(actual["final_probabilities"][index])
            - float(baseline["final_probabilities"][index])
        )
        for index in range(2)
    )
    passed = (
        actual["window_starts_samples"] == baseline["window_starts_samples"]
        and logit_delta <= logit_tolerance
        and probability_delta <= probability_tolerance
        and aggregate_logit_delta <= logit_tolerance
        and aggregate_probability_delta <= probability_tolerance
    )
    return {
        "passed": passed,
        "logit_tolerance": logit_tolerance,
        "probability_tolerance": probability_tolerance,
        "max_per_window_logit_delta": logit_delta,
        "max_per_window_probability_delta": probability_delta,
        "max_aggregate_logit_delta": aggregate_logit_delta,
        "max_aggregate_probability_delta": aggregate_probability_delta,
        "same_window_starts": actual["window_starts_samples"]
        == baseline["window_starts_samples"],
    }


def compare_repeat(
    first: dict[str, Any],
    second: dict[str, Any],
    *,
    logit_tolerance: float,
    probability_tolerance: float,
) -> dict[str, Any]:
    return compare_rows(
        first,
        second,
        logit_tolerance=logit_tolerance,
        probability_tolerance=probability_tolerance,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audio", type=Path, required=True)
    parser.add_argument("--baseline-report", type=Path, required=True)
    parser.add_argument("--expected-audio-sha256", required=True)
    parser.add_argument("--expected-checkpoint-sha256", required=True)
    parser.add_argument("--artifact-dir", type=Path, required=True)
    args = parser.parse_args()

    audio_path = args.audio.resolve()
    baseline_path = args.baseline_report.resolve()
    artifact_dir = args.artifact_dir.resolve()
    checkpoint_path = REPOSITORY_ROOT / "models" / "weights" / "AASIST-L-B0.pth"

    if args.expected_audio_sha256.lower() != EXPECTED_AUDIO_SHA256:
        raise ValueError("The requested audio hash does not match the approved diagnostic hash.")
    if args.expected_checkpoint_sha256.lower() != EXPECTED_CHECKPOINT_SHA256:
        raise ValueError("The requested checkpoint hash does not match the approved diagnostic hash.")
    if not audio_path.is_file():
        raise FileNotFoundError(f"Audio fixture is missing: {audio_path}")
    if not baseline_path.is_file():
        raise FileNotFoundError(f"Baseline report is missing: {baseline_path}")
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint is missing: {checkpoint_path}")
    if artifact_dir.exists():
        raise FileExistsError(f"Refusing to reuse diagnostic artifact directory: {artifact_dir}")

    audio_hash = sha256_file(audio_path)
    checkpoint_hash = sha256_file(checkpoint_path)
    if audio_hash.lower() != EXPECTED_AUDIO_SHA256:
        raise RuntimeError(f"Audio SHA-256 mismatch; refusing to run: {audio_hash}")
    if checkpoint_hash.lower() != EXPECTED_CHECKPOINT_SHA256:
        raise RuntimeError(f"Checkpoint SHA-256 mismatch; refusing to run: {checkpoint_hash}")

    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    deps = load_dependencies()
    np = deps["np"]
    torch = deps["torch"]
    settings = deps["Settings"]()
    registry = deps["ModelRegistry"](settings.model_manifest_path, settings.model_root)
    artifact = registry.require_verified("aasist_l_checkpoint")
    source = registry.require_source_checkout("aasist_source")
    source_revision, source_status = source_revision_and_status(source.path)
    if artifact.sha256 is None or artifact.sha256.lower() != checkpoint_hash.lower():
        raise RuntimeError("The verified registry artifact does not match the checkpoint hash.")
    if source_revision.lower() != EXPECTED_SOURCE_REVISION:
        raise RuntimeError(f"Source revision mismatch; refusing to run: {source_revision}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; the approved CUDA and CPU comparison cannot run.")

    started = time.perf_counter()
    normalized = deps["decode_and_normalize"](
        audio_path.read_bytes(),
        audio_path.name,
        target_sample_rate=settings.canonical_sample_rate,
        maximum_duration_seconds=settings.max_source_duration_seconds,
        ffmpeg_path=settings.local_ffmpeg_path,
    )
    vad_segments = deps["SileroVAD"](registry).detect(
        normalized.waveform, settings.canonical_sample_rate
    )
    quality = deps["assess_quality"](
        normalized.waveform, vad_segments, settings.canonical_sample_rate
    )
    voiced_audio = deps["extract_voiced_audio"](
        normalized.waveform, vad_segments, settings.canonical_sample_rate
    )
    cuda_adapter = deps["AASISTL"](
        registry,
        max_windows=settings.max_inference_windows,
        min_window_hop_samples=settings.min_window_hop_samples,
    )
    prepared_audio = cuda_adapter._prepare_voiced_audio(voiced_audio)  # noqa: SLF001
    starts = cuda_adapter._select_window_starts(prepared_audio.size)  # noqa: SLF001
    actual_starts = [int(value) for value in starts.tolist()]
    if actual_starts != WINDOW_STARTS:
        raise RuntimeError(
            f"Selected window starts differ from baseline; observed {actual_starts}, "
            f"expected {WINDOW_STARTS}."
        )
    windows = np.stack(
        [
            np.asarray(
                prepared_audio[start : start + cuda_adapter.window_samples],
                dtype=np.float32,
            )
            for start in starts
        ]
    )
    if windows.shape != (len(WINDOW_STARTS), WINDOW_SAMPLES):
        raise RuntimeError(f"Unexpected exact-window shape: {windows.shape}")
    if windows.dtype != np.dtype("float32"):
        raise RuntimeError(f"Unexpected exact-window dtype: {windows.dtype}")

    artifact_dir.mkdir(parents=True)
    window_records: list[dict[str, Any]] = []
    for index, (start, window) in enumerate(zip(actual_starts, windows, strict=True)):
        window_path = artifact_dir / f"window-{index + 1:02d}-start-{start}.npy"
        np.save(window_path, window, allow_pickle=False)
        saved_bytes = window_path.read_bytes()
        reloaded = np.load(window_path, allow_pickle=False)
        if not np.array_equal(window, reloaded) or not np.array_equal(
            window.view(np.uint8), reloaded.view(np.uint8)
        ):
            raise RuntimeError(f"Reloaded window is not byte-identical: {window_path}")
        window_records.append(
            {
                "index": index,
                "path": str(window_path),
                "sha256": sha256_bytes(saved_bytes),
                "shape": list(window.shape),
                "dtype": str(window.dtype),
                "start_samples": start,
                "start_seconds": round(start / settings.canonical_sample_rate, 6),
                "reloaded_byte_identical": True,
            }
        )

    manifest = {
        "artifact": "voxguard_aasist_l_exact_windows",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "audio": {
            "path": str(audio_path),
            "sha256": audio_hash,
            "bytes": audio_path.stat().st_size,
        },
        "checkpoint": {
            "path": str(checkpoint_path),
            "sha256": checkpoint_hash,
            "registry_sha256": artifact.sha256,
        },
        "source": {
            "path": str(source.path),
            "revision": source_revision,
            "expected_revision": EXPECTED_SOURCE_REVISION,
            "working_tree_status": source_status,
        },
        "preprocessing": {
            "source_duration_seconds": normalized.facts.source_duration_seconds,
            "original_sample_rate": normalized.facts.original_sample_rate,
            "original_channels": normalized.facts.original_channels,
            "canonical_sample_rate": normalized.facts.canonical_sample_rate,
            "canonical_samples": normalized.facts.canonical_samples,
            "vad_segments": [segment.model_dump() for segment in vad_segments],
            "voiced_samples": int(voiced_audio.size),
            "prepared_audio_samples": int(prepared_audio.size),
            "quality": quality.model_dump(),
        },
        "windowing": {
            "window_samples": WINDOW_SAMPLES,
            "window_count": len(window_records),
            "starts_samples": actual_starts,
            "starts_seconds": [
                round(start / settings.canonical_sample_rate, 6) for start in actual_starts
            ],
        },
        "windows": window_records,
    }
    manifest_path = artifact_dir / "exact-window-manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    # Re-verify the checkpoint immediately before model loading and inference.
    checkpoint_hash_before_inference = sha256_file(checkpoint_path)
    if checkpoint_hash_before_inference.lower() != EXPECTED_CHECKPOINT_SHA256:
        raise RuntimeError("Checkpoint changed before inference; refusing to continue.")

    reloaded_windows = np.stack(
        [np.load(record["path"], allow_pickle=False) for record in window_records]
    )
    if not np.array_equal(windows.view(np.uint8), reloaded_windows.view(np.uint8)):
        raise RuntimeError("Reloaded windows differ from the saved exact PCM arrays.")

    def run_once(adapter: Any, model: Any) -> dict[str, Any]:
        logits = adapter._forward_windows(model, reloaded_windows)  # noqa: SLF001
        return result_rows(torch, logits, adapter, starts)

    cuda_model = cuda_adapter._load()  # noqa: SLF001
    cuda_first = run_once(cuda_adapter, cuda_model)
    cuda_second = run_once(cuda_adapter, cuda_model)
    cpu_adapter = make_cpu_adapter(deps, settings, registry)
    cpu_model = cpu_adapter._load()  # noqa: SLF001
    cpu_first = run_once(cpu_adapter, cpu_model)
    cpu_second = run_once(cpu_adapter, cpu_model)

    checkpoint_hash_after_inference = sha256_file(checkpoint_path)
    if checkpoint_hash_after_inference.lower() != EXPECTED_CHECKPOINT_SHA256:
        raise RuntimeError("Checkpoint changed after inference.")

    comparisons = {
        "fixed_tolerances": {
            "baseline_logit_abs": LOGIT_TOLERANCE,
            "baseline_probability_abs": PROBABILITY_TOLERANCE,
            "repeat_logit_abs": REPEAT_LOGIT_TOLERANCE,
            "repeat_probability_abs": REPEAT_PROBABILITY_TOLERANCE,
        },
        "cuda_vs_baseline": compare_rows(
            cuda_first,
            baseline["cuda_fp16_autocast"],
            logit_tolerance=LOGIT_TOLERANCE,
            probability_tolerance=PROBABILITY_TOLERANCE,
        ),
        "cpu_vs_baseline": compare_rows(
            cpu_first,
            baseline["cpu_fp32"],
            logit_tolerance=LOGIT_TOLERANCE,
            probability_tolerance=PROBABILITY_TOLERANCE,
        ),
        "cuda_repeatability": compare_repeat(
            cuda_first,
            cuda_second,
            logit_tolerance=REPEAT_LOGIT_TOLERANCE,
            probability_tolerance=REPEAT_PROBABILITY_TOLERANCE,
        ),
        "cpu_repeatability": compare_repeat(
            cpu_first,
            cpu_second,
            logit_tolerance=REPEAT_LOGIT_TOLERANCE,
            probability_tolerance=REPEAT_PROBABILITY_TOLERANCE,
        ),
    }
    report = {
        "diagnostic": "voxguard_aasist_l_exact_window_reproducibility",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "baseline_report": str(baseline_path),
        "artifact_directory": str(artifact_dir),
        "manifest": str(manifest_path),
        "audio_fixture": {
            "path": str(audio_path),
            "sha256": audio_hash,
            "bytes": audio_path.stat().st_size,
        },
        "checkpoint": {
            "path": str(checkpoint_path),
            "expected_sha256": EXPECTED_CHECKPOINT_SHA256,
            "hash_before_inference": checkpoint_hash_before_inference,
            "hash_after_inference": checkpoint_hash_after_inference,
            "registry_sha256": artifact.sha256,
        },
        "source": manifest["source"],
        "window_metadata": manifest["windowing"],
        "windows": window_records,
        "cuda_fp16_autocast": {"first_run": cuda_first, "repeat_run": cuda_second},
        "cpu_fp32": {"first_run": cpu_first, "repeat_run": cpu_second},
        "comparisons": comparisons,
        "runtime_seconds": round(time.perf_counter() - started, 3),
    }
    report_path = artifact_dir / "exact-window-reproducibility-report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
