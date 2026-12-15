"""Additive SIH26104 fusion policy over independent evidence streams."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from enum import StrEnum
from functools import lru_cache
from pathlib import Path

from app.schemas.analysis import PreventionDecision
from app.services.replay_detection import ReplayDetectionStatus

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_FUSION_POLICY_PATH = PROJECT_ROOT / "config" / "sih26104_fusion_policy_v1.json"


class FusionReason(StrEnum):
    B0_ALLOW = "B0_ALLOW"
    B0_ALREADY_STEP_UP = "B0_ALREADY_STEP_UP"
    B0_ALREADY_BLOCKED = "B0_ALREADY_BLOCKED"
    B0_REQUEST_NEW_SAMPLE = "B0_REQUEST_NEW_SAMPLE"
    B0_HOLD = "B0_HOLD"
    REPLAY_SUSPECTED = "REPLAY_SUSPECTED"
    SPEAKER_MISMATCH = "SPEAKER_MISMATCH"
    INDEPENDENT_EVIDENCE_UNAVAILABLE = "INDEPENDENT_EVIDENCE_UNAVAILABLE"
    INDEPENDENT_EVIDENCE_CLEAR = "INDEPENDENT_EVIDENCE_CLEAR"


class FusionDecision(StrEnum):
    ALLOW = "ALLOW"
    STEP_UP_REQUIRED = "STEP_UP_REQUIRED"
    BLOCKED = "BLOCKED"
    REQUEST_NEW_SAMPLE = "REQUEST_NEW_SAMPLE"
    HOLD = "HOLD"


@dataclass(frozen=True)
class FusionPolicyConfig:
    policy_id: str
    policy_version: str
    replay_threshold: float
    speaker_mismatch_action: FusionDecision
    existing_b0_decisions_are_monotonic: bool
    replay_or_speaker_mismatch_can_raise_allow_to_step_up: bool
    replay_alone_can_block: bool
    speaker_mismatch_can_block: bool
    replay_model_sha256: str
    notice: str


@dataclass(frozen=True)
class FusionResult:
    decision: FusionDecision
    policy_version: str
    reasons: tuple[FusionReason, ...]
    replay_score: float | None
    replay_threshold: float
    speaker_matched: bool | None


def load_fusion_policy(path: Path) -> FusionPolicyConfig:
    """Load and validate the additive, versioned fusion policy."""

    payload = json.loads(Path(path).read_text(encoding="utf-8-sig"))

    replay = payload["replay"]
    rules = payload["rules"]
    provenance = payload["provenance"]

    threshold = float(replay["threshold"])
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("Fusion replay threshold must be between 0 and 1.")

    if replay["held_out_eval_used_for_selection"] is not False:
        raise ValueError("Held-out evaluation must not select the replay serving threshold.")

    if replay["descriptive_only"] is not False:
        raise ValueError("Replay threshold must be explicitly marked non-descriptive.")

    replay_sha = str(provenance["replay_model_sha256"]).lower()
    if not re.fullmatch(r"[a-f0-9]{64}", replay_sha):
        raise ValueError("Fusion policy must contain a valid replay model SHA-256.")

    mismatch_action = FusionDecision(str(rules.get("speaker_mismatch_action", "STEP_UP_REQUIRED")))
    if mismatch_action is not FusionDecision.STEP_UP_REQUIRED:
        raise ValueError("Speaker mismatch must currently map to STEP_UP_REQUIRED.")

    if rules["replay_alone_can_block"] is not False:
        raise ValueError("Replay alone cannot create a blocking rule in this policy.")

    if rules["speaker_mismatch_can_block"] is not False:
        raise ValueError("Speaker mismatch cannot create a blocking rule in this policy.")

    return FusionPolicyConfig(
        policy_id=str(payload["policy_id"]),
        policy_version=str(payload["policy_version"]),
        replay_threshold=threshold,
        speaker_mismatch_action=mismatch_action,
        existing_b0_decisions_are_monotonic=bool(
            rules["existing_b0_decisions_are_monotonic"]
        ),
        replay_or_speaker_mismatch_can_raise_allow_to_step_up=bool(
            rules["replay_or_speaker_mismatch_can_raise_allow_to_step_up"]
        ),
        replay_alone_can_block=bool(rules["replay_alone_can_block"]),
        speaker_mismatch_can_block=bool(rules["speaker_mismatch_can_block"]),
        replay_model_sha256=replay_sha,
        notice=str(payload["notice"]),
    )


@lru_cache(maxsize=1)
def default_fusion_policy() -> FusionPolicyConfig:
    return load_fusion_policy(DEFAULT_FUSION_POLICY_PATH)


# Versioned policy identifiers loaded from the single source-of-truth config.
FUSION_POLICY_VERSION = default_fusion_policy().policy_version
REPLAY_DEV_EER_THRESHOLD = default_fusion_policy().replay_threshold


def _validate_replay_score(score: float | None) -> float | None:
    if score is None:
        return None

    value = float(score)
    if not 0.0 <= value <= 1.0:
        raise ValueError("replay_score must be between 0 and 1.")

    return value


def fuse_evidence(
    *,
    b0_decision: PreventionDecision,
    replay_status: ReplayDetectionStatus | None = None,
    replay_score: float | None = None,
    speaker_matched: bool | None = None,
    policy: FusionPolicyConfig | None = None,
) -> FusionResult:
    """Apply the outer fusion policy without weakening an existing B0 decision."""

    policy = policy or default_fusion_policy()
    replay_score = _validate_replay_score(replay_score)

    replay_suspected = (
        replay_status is ReplayDetectionStatus.SUFFICIENT_EVIDENCE
        and replay_score is not None
        and replay_score >= policy.replay_threshold
    )

    if b0_decision is PreventionDecision.BLOCKED:
        return FusionResult(
            decision=FusionDecision.BLOCKED,
            policy_version=policy.policy_version,
            reasons=(FusionReason.B0_ALREADY_BLOCKED,),
            replay_score=replay_score,
            replay_threshold=policy.replay_threshold,
            speaker_matched=speaker_matched,
        )

    if b0_decision is PreventionDecision.STEP_UP_REQUIRED:
        return FusionResult(
            decision=FusionDecision.STEP_UP_REQUIRED,
            policy_version=policy.policy_version,
            reasons=(FusionReason.B0_ALREADY_STEP_UP,),
            replay_score=replay_score,
            replay_threshold=policy.replay_threshold,
            speaker_matched=speaker_matched,
        )

    if b0_decision is PreventionDecision.REQUEST_NEW_SAMPLE:
        return FusionResult(
            decision=FusionDecision.REQUEST_NEW_SAMPLE,
            policy_version=policy.policy_version,
            reasons=(FusionReason.B0_REQUEST_NEW_SAMPLE,),
            replay_score=replay_score,
            replay_threshold=policy.replay_threshold,
            speaker_matched=speaker_matched,
        )

    if b0_decision is PreventionDecision.HOLD:
        return FusionResult(
            decision=FusionDecision.HOLD,
            policy_version=policy.policy_version,
            reasons=(FusionReason.B0_HOLD,),
            replay_score=replay_score,
            replay_threshold=policy.replay_threshold,
            speaker_matched=speaker_matched,
        )

    reasons: list[FusionReason] = [FusionReason.B0_ALLOW]
    independent_evidence_clear = (
        replay_status is ReplayDetectionStatus.SUFFICIENT_EVIDENCE
        or speaker_matched is not None
    )

    if replay_suspected:
        reasons.append(FusionReason.REPLAY_SUSPECTED)

    if speaker_matched is False:
        reasons.append(FusionReason.SPEAKER_MISMATCH)

    if replay_suspected or speaker_matched is False:
        decision = FusionDecision.STEP_UP_REQUIRED
    elif independent_evidence_clear:
        reasons.append(FusionReason.INDEPENDENT_EVIDENCE_CLEAR)
        decision = FusionDecision.ALLOW
    else:
        reasons.append(FusionReason.INDEPENDENT_EVIDENCE_UNAVAILABLE)
        decision = FusionDecision.ALLOW

    return FusionResult(
        decision=decision,
        policy_version=policy.policy_version,
        reasons=tuple(reasons),
        replay_score=replay_score,
        replay_threshold=policy.replay_threshold,
        speaker_matched=speaker_matched,
    )
