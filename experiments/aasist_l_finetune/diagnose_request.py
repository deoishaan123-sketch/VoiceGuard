"""Run a read-only, production-path AASIST-L diagnostic for one audio fixture."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
ML_SERVICE_ROOT = REPOSITORY_ROOT / "ml-service"
EXPECTED_CHECKPOINT_SHA256 = (
    "afd7146dbec5b89f96e7a473d646af2e247ced2a0b51af8606ddfc1a3b342845"
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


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


def probability_rows(torch: Any, logits: Any) -> list[list[float]]:
    probabilities = torch.softmax(logits, dim=1).detach().cpu().tolist()
    return [[round(float(value), 9) for value in row] for row in probabilities]


def audit_forward(
    adapter: Any,
    model: Any,
    windows: Any,
    starts: Any,
    torch: Any,
) -> dict[str, Any]:
    per_window_logits = adapter._forward_windows(model, windows)  # noqa: SLF001
    aggregated_logits = per_window_logits.mean(dim=0)
    aggregated_probabilities = torch.softmax(aggregated_logits, dim=0)
    return {
        "execution_device": adapter.execution_device,
        "inference_precision": adapter._inference_precision,  # noqa: SLF001
        "window_starts_samples": [int(value) for value in starts.tolist()],
        "window_starts_seconds": [round(float(value) / 16_000, 6) for value in starts.tolist()],
        "per_window_logits": [
            [round(float(value), 9) for value in row]
            for row in per_window_logits.detach().cpu().tolist()
        ],
        "per_window_probabilities": probability_rows(torch, per_window_logits),
        "aggregated_logits": [
            round(float(value), 9) for value in aggregated_logits.detach().cpu().tolist()
        ],
        "final_probabilities": [
            round(float(value), 9) for value in aggregated_probabilities.detach().cpu().tolist()
        ],
        "spoof_probability": round(float(aggregated_probabilities[0]), 9),
        "bonafide_probability": round(float(aggregated_probabilities[1]), 9),
    }


def make_cpu_adapter(deps: dict[str, Any], settings: Any, registry: Any) -> Any:
    """Construct the same adapter with its device explicitly set to diagnostic CPU mode."""

    torch = deps["torch"]
    adapter = deps["AASISTL"](
        registry,
        max_windows=settings.max_inference_windows,
        min_window_hop_samples=settings.min_window_hop_samples,
    )
    adapter._device = torch.device("cpu")  # noqa: SLF001 - diagnostic-only device comparison.
    adapter._autocast_enabled = False  # noqa: SLF001
    adapter._inference_precision = "fp32"  # noqa: SLF001
    adapter._runtime_note = None  # noqa: SLF001
    return adapter


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audio", type=Path, required=True)
    parser.add_argument("--expected-checkpoint-sha256", required=True)
    parser.add_argument("--json-out", type=Path, required=True)
    args = parser.parse_args()

    audio_path = args.audio.resolve()
    checkpoint_path = REPOSITORY_ROOT / "models" / "weights" / "AASIST-L-B0.pth"
    expected_hash = args.expected_checkpoint_sha256.lower()
    if expected_hash != EXPECTED_CHECKPOINT_SHA256:
        raise ValueError("The requested checkpoint hash does not match the approved diagnostic hash.")
    if not audio_path.is_file():
        raise FileNotFoundError(f"Audio fixture is missing: {audio_path}")
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint is missing: {checkpoint_path}")

    audio_hash = sha256_file(audio_path)
    checkpoint_hash = sha256_file(checkpoint_path)
    if checkpoint_hash.lower() != expected_hash:
        raise RuntimeError(
            "Checkpoint SHA-256 mismatch; refusing to run the diagnostic: "
            f"{checkpoint_hash}"
        )

    deps = load_dependencies()
    np = deps["np"]
    torch = deps["torch"]
    settings = deps["Settings"]()
    registry = deps["ModelRegistry"](settings.model_manifest_path, settings.model_root)
    artifact = registry.require_verified("aasist_l_checkpoint")
    if artifact.sha256 is None or artifact.sha256.lower() != checkpoint_hash.lower():
        raise RuntimeError("The verified registry artifact does not match the requested checkpoint.")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; the approved CUDA fp16 versus CPU fp32 comparison cannot run.")

    started = time.perf_counter()
    normalized = deps["decode_and_normalize"](
        audio_path.read_bytes(),
        audio_path.name,
        target_sample_rate=settings.canonical_sample_rate,
        maximum_duration_seconds=settings.max_source_duration_seconds,
        ffmpeg_path=settings.local_ffmpeg_path,
    )
    vad = deps["SileroVAD"](registry)
    segments = vad.detect(normalized.waveform, settings.canonical_sample_rate)
    quality = deps["assess_quality"](
        normalized.waveform, segments, settings.canonical_sample_rate
    )
    voiced_audio = deps["extract_voiced_audio"](
        normalized.waveform, segments, settings.canonical_sample_rate
    )

    cuda_adapter = deps["AASISTL"](
        registry,
        max_windows=settings.max_inference_windows,
        min_window_hop_samples=settings.min_window_hop_samples,
    )
    model_audio = cuda_adapter._prepare_voiced_audio(voiced_audio)  # noqa: SLF001
    starts = cuda_adapter._select_window_starts(model_audio.size)  # noqa: SLF001
    windows = np.stack(
        [model_audio[start : start + cuda_adapter.window_samples] for start in starts]
    )

    cuda_model = cuda_adapter._load()  # noqa: SLF001
    cuda_result = audit_forward(cuda_adapter, cuda_model, windows, starts, torch)
    production_result = cuda_adapter.predict(voiced_audio)

    cpu_adapter = make_cpu_adapter(deps, settings, registry)
    cpu_model = cpu_adapter._load()  # noqa: SLF001
    cpu_result = audit_forward(cpu_adapter, cpu_model, windows, starts, torch)

    output = {
        "diagnostic": "voxguard_aasist_l_request",
        "generated_at": datetime.now(UTC).isoformat(),
        "audio_fixture": {
            "path": str(audio_path),
            "sha256": audio_hash,
            "bytes": audio_path.stat().st_size,
        },
        "checkpoint": {
            "path": str(checkpoint_path),
            "sha256": checkpoint_hash,
            "expected_sha256": expected_hash,
            "registry_sha256": artifact.sha256,
        },
        "preprocessing": {
            "source_duration_seconds": normalized.facts.source_duration_seconds,
            "original_sample_rate": normalized.facts.original_sample_rate,
            "original_channels": normalized.facts.original_channels,
            "canonical_sample_rate": normalized.facts.canonical_sample_rate,
            "canonical_samples": normalized.facts.canonical_samples,
            "vad_segments": [segment.model_dump() for segment in segments],
            "voiced_samples": int(voiced_audio.size),
            "voiced_duration_seconds": round(float(voiced_audio.size / 16_000), 6),
            "quality": quality.model_dump(),
        },
        "windowing": {
            "prepared_audio_samples": int(model_audio.size),
            "window_samples": int(cuda_adapter.window_samples),
            "window_count": int(starts.size),
            "starts_samples": [int(value) for value in starts.tolist()],
            "starts_seconds": [round(float(value) / 16_000, 6) for value in starts.tolist()],
        },
        "cuda_fp16_autocast": cuda_result,
        "cpu_fp32": cpu_result,
        "production_adapter_unmodified_result": cuda_result_from_model(production_result),
        "comparisons": {
            "same_window_starts": cuda_result["window_starts_samples"]
            == cpu_result["window_starts_samples"],
            "same_window_input_shape": list(windows.shape),
            "cuda_vs_cpu_aggregated_logit_delta": [
                round(
                    float(cuda_result["aggregated_logits"][index])
                    - float(cpu_result["aggregated_logits"][index]),
                    9,
                )
                for index in range(2)
            ],
        },
        "runtime_seconds": round(time.perf_counter() - started, 3),
    }
    args.json_out.resolve().parent.mkdir(parents=True, exist_ok=True)
    args.json_out.resolve().write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(output, indent=2))
    return 0


def cuda_result_from_model(result: Any) -> dict[str, Any]:
    return {
        "execution_device": result.execution_device,
        "inference_precision": result.inference_precision,
        "model_sha256": result.model_sha256,
        "raw_logits": result.raw_logits,
        "spoof_probability": result.spoof_probability,
        "bonafide_probability": result.bonafide_probability,
        "windows_analysed": result.windows_analysed,
        "runtime_note": result.runtime_note,
    }


if __name__ == "__main__":
    raise SystemExit(main())
