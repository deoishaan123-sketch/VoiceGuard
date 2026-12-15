from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ml-service"))

from app.inference.model_registry import ModelRegistry
from app.inference.vad import SileroVAD
from app.settings import get_settings

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "tests" / "manifests" / "asvspoof2019-la.json"
SAMPLE_PER_LABEL = 500
SAMPLE_RATE = 16_000
MIN_VOICED_SECONDS = 64600 / SAMPLE_RATE

with MANIFEST.open("r", encoding="utf-8") as handle:
    manifest = json.load(handle)

items = manifest["items"]

bonafide = [item for item in items if item["label"] == "bonafide"]
spoof = [item for item in items if item["label"] == "spoof"]

# Deterministic samples so the experiment is reproducible.
selected = bonafide[:SAMPLE_PER_LABEL] + spoof[:SAMPLE_PER_LABEL]

settings = get_settings()
registry = ModelRegistry(settings.model_manifest_path, settings.model_root)
vad = SileroVAD(registry)
vad.ensure_loaded()

results = []

for index, item in enumerate(selected, start=1):
    path = ROOT / "datasets" / "asvspoof2019-la" / "original" / "LA" / item["path"]

    waveform, sample_rate = sf.read(str(path), dtype="float32", always_2d=False)

    if waveform.ndim > 1:
        waveform = np.mean(waveform, axis=1)

    if sample_rate != SAMPLE_RATE:
        raise RuntimeError(f"Unexpected sample rate {sample_rate}: {path}")

    segments = vad.detect(waveform, SAMPLE_RATE)

    voiced_samples = sum(
        max(
            0,
            min(waveform.size, round(segment.end_seconds * SAMPLE_RATE))
            - max(0, round(segment.start_seconds * SAMPLE_RATE)),
        )
        for segment in segments
    )

    voiced_seconds = voiced_samples / SAMPLE_RATE
    duration_seconds = waveform.size / SAMPLE_RATE

    results.append(
        {
            "label": item["label"],
            "duration_seconds": duration_seconds,
            "voiced_seconds": voiced_seconds,
            "passes": voiced_seconds >= MIN_VOICED_SECONDS,
            "segments": len(segments),
        }
    )

    if index % 100 == 0:
        print(f"Processed {index}/{len(selected)}")

print()
print(f"Sample size: {len(results)}")
print(f"Minimum voiced duration: {MIN_VOICED_SECONDS:.4f}s")

for label in ("bonafide", "spoof"):
    rows = [r for r in results if r["label"] == label]
    voiced = [r["voiced_seconds"] for r in rows]
    durations = [r["duration_seconds"] for r in rows]
    passing = [r for r in rows if r["passes"]]

    print()
    print(label.upper())
    print(f"  samples: {len(rows)}")
    print(f"  pass >= 4.0375s: {len(passing)} ({len(passing) / len(rows) * 100:.2f}%)")
    print(f"  mean duration: {statistics.mean(durations):.3f}s")
    print(f"  mean voiced: {statistics.mean(voiced):.3f}s")
    print(f"  median voiced: {statistics.median(voiced):.3f}s")
    print(f"  min voiced: {min(voiced):.3f}s")
    print(f"  max voiced: {max(voiced):.3f}s")

output = ROOT / "tests" / "evaluation" / "results" / "phase3d_vad_diagnostic.json"
output.parent.mkdir(parents=True, exist_ok=True)

with output.open("w", encoding="utf-8") as handle:
    json.dump(
        {
            "sample_per_label": SAMPLE_PER_LABEL,
            "minimum_voiced_seconds": MIN_VOICED_SECONDS,
            "results": results,
        },
        handle,
        indent=2,
    )

print()
print(f"Saved: {output}")
