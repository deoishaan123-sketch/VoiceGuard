# Phase 3 robustness validation

This directory holds infrastructure for reproducible robustness and real-world validation of the frozen AASIST-L experiment checkpoint. It does not train a model, change the checkpoint, change serving behavior, or choose a production policy.

## ASVspoof2019 LA DEV stress set

`scripts/build_dev_stress_set.py` creates a small, deterministic, speaker-aware robustness set from **LA DEV only**. It selects six bonafide utterances from distinct speakers plus one spoof utterance for each DEV attack family A01-A06. The fixed seed is `20260923`; source hashes, transform parameters, and generated hashes are recorded in the four JSONL manifests.

The builder never imports AASIST, VAD, or training code, and it refuses any source path mentioning an evaluation split. It uses original DEV FLAC for `CLEAN`; seeded PCG64 Gaussian noise at 20 dB and 10 dB SNR with 0.99 peak limiting for `NOISE`; the local SoundFile/libsndfile WAV mu-law encoder for `CODEC`; and highest-energy 1.0/1.5/2.0-second waveform windows for `SHORT`. The short-window selection is a deterministic voiced-content proxy, not a VAD measurement, so it does not change or claim to measure the frozen production 1.5-second voiced-duration gate.

Run the build and its validation with the existing ML-service environment:

```powershell
.\ml-service\.venv\Scripts\python.exe experiments\aasist_l_finetune\robustness\scripts\build_dev_stress_set.py --build
```

Generated WAV/OGG files are written only to `robustness/generated_audio/`. Clean rows reference the original DEV FLAC and do not copy it. Recheck existing manifests and audio without writing transforms:

```powershell
.\ml-service\.venv\Scripts\python.exe experiments\aasist_l_finetune\robustness\scripts\build_dev_stress_set.py --validate
```

Benchmark validation measures a known benchmark under its defined protocol and preprocessing. Real-world validation measures explicitly supplied recordings under operational conditions such as device, environment, codec, speaker, and attack family. The manifest-driven evaluator supports the latter without assuming that absent metadata or labels can be reconstructed.

## Manifest format

Pass a UTF-8 JSONL file: one JSON object per non-empty line. `utterance_id` and `audio_path` are required. `ground_truth_label` is optional and, when present, must be `bonafide` or `spoof`. Optional string metadata fields are `condition`, `attack_family`, `speaker_id`, `device`, `environment`, `dataset_name`, `split`, and `notes`. Relative audio paths are resolved from the manifest's directory. The source manifest is read-only and its SHA256 is recorded.

Duplicate utterance IDs, invalid JSON/rows, missing audio, and invalid labels are written into the output evidence rather than silently discarded. Output rows have deterministic ordering by utterance ID and original line number.

## Labeled and blind validation

For labeled robustness testing, scores from accepted samples produce ROC-AUC and EER when both classes are represented. With an explicitly supplied frozen spoof threshold, it also reports confusion, FPR, and FNR. Rejected/ineligible samples are coverage and rejection evidence only: they are never treated as bonafide/spoof decisions and no overall accuracy is calculated.

Blind manifests may omit `ground_truth_label`. They still receive scores, and an evaluation decision only if `--frozen-spoof-threshold` (or a non-null config value) is explicitly supplied. Labels are never inferred. Score metrics are omitted when labels are unavailable.

## ASVspoof boundary

ASVspoof2019 LA held-out `eval` must remain untouched. This evaluator rejects rows declaring that dataset/split or paths containing `ASVspoof2019_LA_eval`; it does not enumerate, read, or score that split. Add future real-world recordings by placing their paths and any available metadata in a new manifest—no evaluator changes are needed.

## Safe validation-only check

`--validate-only` validates a manifest and writes evidence without loading the checkpoint or decoding/scoring audio. It is useful for reviewing a newly supplied manifest before any model work.
