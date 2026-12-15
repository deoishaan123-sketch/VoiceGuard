# DEV T1.5 calibration artifact

`dev_t1p5_calibration.json` is an immutable, DEV-only record of a candidate
spoof-probability operating point for the existing VoiceGuard AASIST-L T1.5
production path. It does not configure serving and does not change production
inference code, model weights/checkpoint, VAD, the quality gate, or threshold
handling.

The candidate, `0.986800`, was selected only from the official ASVspoof 2019
LA DEV CM protocol using speaker-disjoint cross-validation. For each held-out
speaker fold, the threshold was chosen on the other four folds by minimizing
the absolute difference between FPR and FNR; equal objectives choose the higher
threshold. The OOF FPR/FNR report then applies each training-fold-derived
threshold to its corresponding held-out fold.

The policy is T1.5: after the production decode, VAD, and quality gate, audio
needs at least 24,000 voiced samples (1.5 seconds at 16 kHz). Short accepted
audio is made into a 64,600-sample model window by deterministic tiling. The
existing three-window, 16,000-sample-hop production contract is retained.

Held-out ASVspoof 2019 LA eval was not used for threshold selection. The
candidate must not be described or used as a production serving threshold until
there is a separate production approval decision.

The JSON includes SHA-256 values for the checkpoint and the readily available
DEV inputs/run records so the result can be traced without reading or modifying
the held-out eval split.
