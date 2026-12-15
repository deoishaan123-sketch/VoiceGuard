# SIH26104 risk policy

The API preserves the raw AASIST-L spoof softmax at `anti_spoof.spoof_probability` and its existing summary alias `antispoof_score`. The policy reads that value without rescaling or rewriting it. The new `risk_band` and `risk_action` fields are additive; legacy `risk.level` and `risk_level` keep their existing values (`LOW`, `SUSPICIOUS`, `HIGH`, or `INSUFFICIENT_EVIDENCE`). In the legacy fields, `SUSPICIOUS` corresponds to `MEDIUM_RISK`.

## Prevention contract

Each response also supplies the additive machine-readable fields `prevention_decision` and `sensitive_action_allowed`. They are derived only from the existing `risk_action`; they do not calculate another score, threshold, or risk band.

| Risk action | Prevention decision | Sensitive action allowed |
|---|---|---|
| `ALLOW_CONTINUE` | `ALLOW` | `true` |
| `WARN_STEP_UP` | `STEP_UP_REQUIRED` | `false` |
| `BLOCK_OR_REQUIRE_STRONG_VERIFICATION` | `BLOCKED` | `false` |
| `REQUEST_NEW_SAMPLE` | `REQUEST_NEW_SAMPLE` | `false` |
| `POLICY_MODEL_MISMATCH` | `HOLD` | `false` |

This is a deterministic enforcement contract for callers to gate a sensitive action. Independent
verification providers remain external; the additive handoff below does not change the deployed
model, B0 risk thresholds, DEV threshold-selection procedure, or T1.5/VAD behavior.

## Additive step-up verification handoff

Risk classification and verification status are separate concepts. The B0-derived `risk_band`,
`risk_action`, `prevention_decision`, and analysis-level `sensitive_action_allowed` fields are
never rewritten by verification. For `STEP_UP_REQUIRED`, the API automatically creates a
non-sensitive `PENDING` verification handoff. For `BLOCKED`, a caller may explicitly create a
handoff for independent verification; the original analysis remains `BLOCKED` in either case.

`POST /api/v1/verifications`, `GET /api/v1/verifications/{verification_id}`, and
`POST /api/v1/verifications/{verification_id}/complete` expose the local-demo handoff. Its only
completion outcomes are deterministic `PASSED` and `FAILED`; a TTL-configured pending request
becomes `EXPIRED`. A verification response separately exposes whether a `PASSED` result is
available for a downstream controlled workflow. It does not itself alter the original B0 policy
response or release a transaction.

The implementation uses a provider-agnostic interface and an in-memory `local-demo-v1` provider
for local testing only. The external callback seam is disabled unless an environment-provided
callback token is configured, and requires that token on every callback. No OTP, challenge secret,
audio, filename, transcript, or request payload is stored or logged. No new ML model is used.

## Version 1 thresholds

`config/sih26104_b0_risk_policy_v1.json` is the versioned serving configuration. At runtime it binds the thresholds to deployed artifact SHA-256 `afd7146dbec5b89f96e7a473d646af2e247ced2a0b51af8606ddfc1a3b342845`. The source wrapper SHA-256 `3d286968f17aaeedb9c89f6f8cafc07be1881dddb0f72153b704cf812e420985` remains provenance only; the export contains the same 229 model tensors byte-for-byte in the raw state-dict format consumed by the production loader.

| B0 spoof softmax | New band | Action |
|---|---|---|
| `< 0.98019645` | `LOW_RISK` | Allow / continue |
| `>= 0.98019645` and `< 0.99572620` | `MEDIUM_RISK` | Warn and require step-up verification |
| `>= 0.99572620` | `HIGH_RISK` | Block the sensitive action unless strong verification succeeds |

Boundary comparisons are deliberate: equality with the lower boundary is medium risk; equality with the upper boundary is high risk. The action is decision guidance for SIH26104 and does not itself approve identity or release a downstream transaction.

## DEV-only selection

Thresholds were selected from accepted production-path ASVspoof 2019 LA DEV scores for B0, using run `production_path_dev_20260922T151810Z`. The configuration records the score-file and protocol SHA-256 values, the source wrapper SHA-256, and the deployed artifact SHA-256, along with 18,928 accepted records (1,768 bona fide and 17,160 spoof). T1.5 quality/VAD acceptance was already applied in that run; rejected records have no anti-spoof score and do not enter threshold selection.

The lower boundary is the linearly interpolated 95th percentile of accepted bona-fide `spoof_probability` values (`0.98019645`). The upper boundary is the linearly interpolated 10th percentile of accepted spoof scores (`0.99572620`). This places the LOW boundary above nearly all bona-fide DEV scores and the HIGH boundary at the lower tail of spoof DEV scores, leaving an intermediate score interval for step-up verification. These are empirical project decision boundaries, not clinical, financial, identity, or security calibration.

Descriptive EER and its threshold are reporting metrics only; neither selected nor supplied either serving boundary. Held-out EVAL was not read or used for selection.

## Model binding and rejected audio

The model registry loads deployed B0 artifact SHA-256 `afd7146dbec5b89f96e7a473d646af2e247ced2a0b51af8606ddfc1a3b342845` from `models/weights/AASIST-L-B0.pth`. The policy compares the inference artifact SHA against this deployed SHA. A different or missing inference SHA returns `risk.band = INSUFFICIENT_EVIDENCE`, `risk.action = POLICY_MODEL_MISMATCH`, and a `RISK_POLICY_MODEL_MISMATCH` warning; there is no identity alias or bypass. The wrapper SHA is retained as source provenance and is not treated as the deployed artifact SHA.

Audio rejected by existing VAD or quality gates continues to have no model score, retains its existing rejection status/reasons/quality flags, and receives `INSUFFICIENT_EVIDENCE` with `REQUEST_NEW_SAMPLE`. No policy band changes T1.5 acceptance.
