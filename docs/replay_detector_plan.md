# Replay Detector Preparation Plan

## Scope and invariants

This plan prepares an isolated replay / physical-access (PA) detector. It does
not train or load a replay model, add an endpoint, alter an API response, or
call the component from production code. The frozen B0 AASIST-L checkpoint,
manifest, inference path, risk thresholds, and SIH26104 B0 policy remain
unchanged. ECAPA speaker verification and its threshold are also out of scope.

`ml-service/app/services/replay_detection.py` is intentionally unreferenced by
`main.py`, the route builders, `analysis_service.py`, and `risk_policy.py`.
Therefore it cannot change existing production behaviour.

## Proposed isolated interface

The service boundary is `ReplayDetectionService.detect(audio) ->
ReplayDetectionResult`.

| Item | Contract |
| --- | --- |
| Input | `ReplayDetectionInput`: complete normalized mono float32 PCM waveform, canonical sample rate, and source duration. It must receive the complete normalized recording, not B0's VAD-concatenated voiced waveform, because replay artefacts may be present in non-voiced portions. |
| Output status | `SUFFICIENT_EVIDENCE`, `INSUFFICIENT_EVIDENCE`, or `MODEL_UNAVAILABLE`. These communicate model observation availability only; none means allow, warn, block, or step-up. |
| Scored output | A bounded raw `replay_score`, explicit `score_name` and direction, plus `ReplayModelMetadata`. It is not a calibrated fraud probability and has no embedded threshold. |
| Unscored output | No score or model metadata; may contain a safe diagnostic reason. |

The protocol deliberately avoids FastAPI and Pydantic schemas. A concrete model
adapter can be added later behind this port while API-v1 remains byte-for-byte
unchanged.

## Model and provenance requirements

Before a result is permitted to be scored, retain and validate:

- model identifier, semantic version, immutable artifact SHA-256, model format,
  inference library/version, execution provider, and CPU thread/runtime settings;
- source revision and feature/preprocessing configuration, including sample rate,
  channel policy, window/hop policy, resampling implementation, aggregation, and
  score direction;
- training and validation manifest identifiers, hashes, licenses, collection
  protocol, label definitions, partitions, and the set of replay devices,
  capture devices, rooms, codecs, and languages represented;
- held-out PA evaluation manifest/hash, metrics by relevant conditions, and a
  separately versioned replay-policy/calibration artifact if thresholds are ever
  introduced.

The future replay artifact must be a separate manifest/configuration entry. It
must never replace, mutate, or be accepted by the frozen B0 manifest or its
SIH26104 policy configuration.

## CPU-only feasibility

The declared backend dependencies already include the basic CPU execution path:
PyTorch, torchaudio, NumPy, and SoundFile. `audio_normalize.py` already produces
canonical mono float32 PCM and uses CPU-capable PyTorch resampling; FFmpeg is an
optional local decoder fallback. This supports a small PyTorch replay adapter
running with `torch.device("cpu")` and `eval()`/inference mode without adding a
new runtime dependency. ONNX Runtime is not declared, so an ONNX replay model
would require a later, explicit dependency and CPU-provider verification.

The shell's currently selected Python 3.12 interpreter does not have NumPy
installed, so it is not the project test environment; this observation does not
change the declared dependency assessment above.

## Existing data and assets inspection

No replay/PA-specific dataset directory, manifest, checkpoint, or other asset
was found under this repository. The only anti-spoof corpus present is
`datasets/asvspoof2019-la/`, whose provenance explicitly identifies it as
ASVspoof 2019 **Logical Access (LA)**. Existing robustness audio is likewise
derived from LA material and is not replay-labelled PA data. It must not be used
to validate replay detection.

Validation requires genuine, labelled replay/PA data: bona fide and replayed
captures with held-out speakers, original and playback/capture devices, rooms,
distances, codecs, and noise conditions split to prevent leakage. ASVspoof 2019
LA is explicitly prohibited as replay-validation data. No dataset was downloaded
or modified for this preparation work.

## Testing strategy

1. Keep contract unit tests independent of model weights: bounds, score
   semantics, status invariants, and required provenance are covered now.
2. When an adapter exists, add deterministic CPU-only inference tests, checksum
   verification, invalid-input handling, and unavailable-model behaviour.
3. Evaluate only against genuine replay/PA held-out data. Report EER/min-tDCF or
   an approved PA metric, confusion matrices, confidence intervals, and slices
   by playback device, microphone, room, codec, and speech duration. Choose any
   replay threshold only on a designated PA development split; lock it before
   held-out PA evaluation.
4. Add regression tests proving that a replay adapter's score cannot change B0
   logits, spoof probability, B0 policy band/action, speaker verification, or
   any API-v1 response while replay integration is disabled.
5. Before enabling a future integration, test the new combined policy as a
   separate, versioned component and preserve the current B0-only path as a
   golden regression fixture.

## Future integration point (not wired now)

The exact point is the successful final branch of
`AudioAnalysisService.analyze` in `ml-service/app/services/analysis_service.py`:
after `self._runtime.predict(voiced_audio)` returns B0 output and immediately
before `_response(...)` receives `risk=apply_sih26104_policy(output,
self._risk_policy)`.

At that future point, run the replay service separately using
`normalized.waveform`, retain `b0_risk = apply_sih26104_policy(output,
self._risk_policy)` unchanged, and pass both observations to a new,
versioned combined-policy function. Do not modify `apply_sih26104_policy`, the
B0 threshold file, B0 output, or ECAPA. The combined result should be exposed
only through a deliberate API-version/additive-schema decision after its own PA
validation. No replay result currently enters the response, verification flow,
prevention decision, logs, or final risk decision.

## Recommended next implementation step

Acquire or authorize a properly documented genuine replay/PA development and
held-out evaluation corpus, create immutable manifests/provenance records, and
define the PA split/leakage policy. Only then select and evaluate a CPU-capable
adapter behind `ReplayDetectionService`; do not train, calibrate, or integrate
it before that data gate is satisfied.
