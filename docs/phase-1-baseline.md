# Phase 1 baseline contract

VoiceGuard Phase 1 accepts a selected audio file or a microphone recording, decodes it locally, converts it to signed float mono PCM at 16 kHz, runs local Silero VAD, measures simple quality facts, and passes eligible voiced audio to the official AASIST-L architecture/checkpoint pair.

## Evidence gate

The baseline requires at least one AASIST-L window of voiced audio: 64,600 samples, derived at runtime from the model adapter (4.0375 seconds at 16 kHz). It returns `INSUFFICIENT_EVIDENCE` rather than pad or repeat a short clip into that window. Silence, low speech-to-background ratio, and extreme clipping are also evidence gates.

`SUFFICIENT_EVIDENCE` means only that the input was eligible and the model produced an output. VoiceGuard exposes that uncalibrated model softmax separately from a deterministic Phase 1 evidence band: `LOW` below 0.60, `SUSPICIOUS` from 0.60 to below 0.85, and `HIGH` at or above 0.85. Those policy thresholds are not calibrated risk, proof of identity, replay detection, or a claim of performance on any population.

## Trusted-model contract

`scripts/bootstrap-models.ps1` clones the official AASIST source at a resolved Git commit, downloads AASIST-L and Silero artifacts from resolved source commits, and writes their SHA-256 values to `models/MODEL_MANIFEST.json`. The service rejects absent, mismatched, or unrecorded weights before `torch.load` runs. The source checkout is also verified against the commit recorded in the manifest.

The first browser health response correctly reports `setup_required` until that process has completed. No network access is required after bootstrap and dependency installation.

## Scope boundary

AASIST-L is initially used as an anti-spoofing baseline trained in a logical-access context. It is not presented as a replay detector and its results must not be generalized to unseen generators, languages, codecs, microphones, or adversarial conditions without held-out measurement.
