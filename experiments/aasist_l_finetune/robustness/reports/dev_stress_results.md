# Phase 3 DEV stress robustness results

## Scope and integrity

This is a descriptive robustness measurement on the deterministic, small ASVspoof2019 LA **DEV** stress set. It is not benchmark selection, threshold tuning, a production-policy recommendation, or real-world validation. No ASVspoof2019 LA `eval` audio was read or scored.

- Frozen checkpoint SHA256 verified before each run: `3d286968f17aaeedb9c89f6f8cafc07be1881dddb0f72153b704cf812e420985`.
- Production-compatible path: `evaluate_production_path._evaluate_item` (production decode, VAD, quality gate, T1.5 voiced-duration gate, deterministic tiling, and AASIST-L adapter).
- No frozen spoof threshold was supplied. Consequently, no final decisions, confusion matrices, FPR, or FNR were produced.
- Every result below keeps rejection/eligibility evidence separate from scored model evidence.

| Manifest | SHA256 | Raw evaluator run |
| --- | --- | --- |
| CLEAN | `145f77699a22a2e780a022d991f3be63d205e99859be2b085eab7a315e548556` | `runs/robustness_20260923T152204220887Z` |
| NOISE | `c04a74c356302775849ec07ea4ffb1183da0762c6c3a38a9c15cd7f58d6a8f75` | `runs/robustness_20260923T152330119538Z` |
| CODEC | `bd81a7ca657ff06afd164ecb88d55b803c587c15c4e79716588dde6a39fd761f` | `runs/robustness_20260923T152347144372Z` |
| SHORT | `77236dcba4d5bd935fedfa6878ab5ec40f8af91515fa9183119545e82c41fb98` | `runs/robustness_20260923T152358065368Z` |

## Condition summary

Coverage is `scored / manifest samples`; ROC-AUC and EER use only accepted/scored rows with both labels. Bonafide and spoof coverage retain their original class denominators.

| Condition | Total | Scored | Rejected | Coverage | Bonafide coverage | Spoof coverage | ROC-AUC | EER | Runtime failures |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CLEAN | 12 | 10 | 2 | 83.33% | 5/6 (83.33%) | 5/6 (83.33%) | 1.0000 | 0.0000 | 0 |
| NOISE | 24 | 18 | 6 | 75.00% | 10/12 (83.33%) | 8/12 (66.67%) | 1.0000 | 0.0000 | 0 |
| CODEC (WAV mu-law) | 12 | 10 | 2 | 83.33% | 5/6 (83.33%) | 5/6 (83.33%) | 1.0000 | 0.0000 | 0 |
| SHORT | 36 | 17 | 19 | 47.22% | 9/18 (50.00%) | 8/18 (44.44%) | 0.9306 | 0.1111 | 0 |

All 29 rejected rows were rejected before AASIST scoring by the frozen production evidence gate: `INSUFFICIENT_VOICED_DURATION`. There were no audio-decode, VAD-runtime, model-runtime, or unhandled runtime failures.

## Transform detail

The score columns are spoof-probability distributions on scored samples only, shown as `n; mean [min, max]`. `n/a` means no eligible scored samples or a one-class scored subset.

| Condition / transform | Total | Scored | Rejected | Coverage | ROC-AUC | EER | Bonafide scores | Spoof scores | Rejection reason |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |
| CLEAN / original | 12 | 10 | 2 | 83.33% | 1.0000 | 0.0000 | 5; 0.4378 [0.0715, 0.8126] | 5; 0.9994 [0.9984, 1.0000] | insufficient voiced duration: 2 |
| NOISE / 20 dB | 12 | 9 | 3 | 75.00% | 1.0000 | 0.0000 | 5; 0.2426 [0.0538, 0.6506] | 4; 0.9979 [0.9953, 0.9999] | insufficient voiced duration: 3 |
| NOISE / 10 dB | 12 | 9 | 3 | 75.00% | 1.0000 | 0.0000 | 5; 0.4228 [0.1503, 0.9308] | 4; 0.9938 [0.9862, 0.9982] | insufficient voiced duration: 3 |
| CODEC / WAV mu-law | 12 | 10 | 2 | 83.33% | 1.0000 | 0.0000 | 5; 0.4064 [0.0869, 0.8670] | 5; 0.9994 [0.9984, 1.0000] | insufficient voiced duration: 2 |
| SHORT / 1.0 s (16,000 samples) | 12 | 0 | 12 | 0.00% | n/a | n/a | n/a | n/a | insufficient voiced duration: 12 |
| SHORT / 1.5 s (24,000 samples) | 12 | 8 | 4 | 66.67% | 0.8750 | 0.2500 | 4; 0.8939 [0.7482, 0.9999] | 4; 0.9985 [0.9943, 1.0000] | insufficient voiced duration: 4 |
| SHORT / 2.0 s (32,000 samples) | 12 | 9 | 3 | 75.00% | 1.0000 | 0.0000 | 5; 0.6535 [0.0532, 0.9601] | 4; 0.9994 [0.9984, 1.0000] | insufficient voiced duration: 3 |

The 1.0-second variants were all rejected before AASIST. At nominal 1.5 seconds, post-VAD voiced duration still left four of 12 rows ineligible; this is expected evidence-gate behavior, not a change to the 24,000-sample policy. The accepted 1.5-second subgroup has a small eligible sample size (four per class), so its metrics are descriptive only.

## Latency

End-to-end per-row latency is reported for scored rows only; rejected rows do not have AASIST scoring latency.

| Condition | Scored latency count | Min ms | Median ms | P95 ms | Max ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| CLEAN | 10 | 82.742 | 118.565 | 3317.251 | 3317.251 |
| NOISE | 18 | 84.789 | 124.439 | 1874.533 | 1874.533 |
| CODEC | 10 | 87.205 | 129.048 | 2106.260 | 2106.260 |
| SHORT | 17 | 52.434 | 78.816 | 1502.581 | 1502.581 |

## CLEAN-to-stress descriptive deltas

Deltas are stress-condition aggregate minus CLEAN. Score shifts are changes in mean spoof probability on each condition's accepted subset, not paired decisions; eligibility populations differ when rows are rejected.

| Stress condition | Coverage delta | Rejection-rate delta | ROC-AUC delta | EER delta | Bonafide mean-score shift | Spoof mean-score shift |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| NOISE | -8.33 pp | +8.33 pp | 0.0000 | 0.0000 | -0.1051 | -0.0036 |
| CODEC (WAV mu-law) | 0.00 pp | 0.00 pp | 0.0000 | 0.0000 | -0.0314 | +0.0000 |
| SHORT | -36.11 pp | +36.11 pp | -0.0694 | +0.1111 | +0.3225 | -0.0004 |

These deltas are not a production recommendation and do not identify a preferred condition or policy. They describe only this fixed 12-source DEV stress subset and its deterministic variants.

## Raw artifacts

Each listed run directory contains `utterance_results.jsonl`, `summary_metrics.json`, and `run_manifest.json`. The JSONL preserves all accepted and rejected rows; all run manifests record the checkpoint/config/manifest hashes, timestamps, deterministic ordering, and production-path declaration.
