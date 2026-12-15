"""Versioned SIH26104 risk bands over B0's unmodified spoof softmax score."""

from __future__ import annotations

import re
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.schemas.analysis import (
    AntiSpoofOutput,
    PreventionDecision,
    RiskAction,
    RiskAssessment,
    RiskBand,
    RiskLevel,
)


def prevention_contract_for_action(action: RiskAction) -> tuple[PreventionDecision, bool]:
    """Map the existing policy action to the additive enforcement contract."""

    contracts = {
        RiskAction.ALLOW_CONTINUE: (PreventionDecision.ALLOW, True),
        RiskAction.WARN_STEP_UP: (PreventionDecision.STEP_UP_REQUIRED, False),
        RiskAction.BLOCK_OR_REQUIRE_STRONG_VERIFICATION: (PreventionDecision.BLOCKED, False),
        RiskAction.REQUEST_NEW_SAMPLE: (PreventionDecision.REQUEST_NEW_SAMPLE, False),
        RiskAction.POLICY_MODEL_MISMATCH: (PreventionDecision.HOLD, False),
    }
    return contracts[action]


class RiskThresholds(BaseModel):
    model_config = ConfigDict(frozen=True)

    low_medium_boundary: float = Field(ge=0, le=1)
    medium_high_boundary: float = Field(ge=0, le=1)

    @model_validator(mode="after")
    def ordered_boundaries(self) -> RiskThresholds:
        if self.low_medium_boundary >= self.medium_high_boundary:
            raise ValueError("Risk thresholds must be strictly increasing")
        return self


class RiskActions(BaseModel):
    model_config = ConfigDict(frozen=True)

    low_risk: RiskAction
    medium_risk: RiskAction
    high_risk: RiskAction
    insufficient_evidence: RiskAction
    model_mismatch: RiskAction


class RiskPolicyConfig(BaseModel):
    model_config = ConfigDict(frozen=True)

    policy_id: str
    policy_version: str
    expected_model_sha256: str = Field(pattern=r"^[a-fA-F0-9]{64}$")
    score_name: str
    thresholds: RiskThresholds
    actions: RiskActions
    threshold_selection: dict[str, object]
    dev_provenance: dict[str, object]
    notice: str

    @model_validator(mode="after")
    def selection_is_dev_only(self) -> RiskPolicyConfig:
        selection = self.threshold_selection
        if selection.get("held_out_eval_used_for_selection") is not False:
            raise ValueError("Held-out EVAL must not select serving thresholds")
        if selection.get("descriptive_eer_threshold_used_for_serving") is not False:
            raise ValueError("Descriptive EER threshold cannot be a serving threshold")
        source_wrapper_sha = self.dev_provenance.get("source_wrapper_sha256")
        deployed_artifact_sha = self.dev_provenance.get("deployed_artifact_sha256")
        sha256_pattern = r"^[a-fA-F0-9]{64}$"
        if not isinstance(source_wrapper_sha, str) or not re.fullmatch(sha256_pattern, source_wrapper_sha):
            raise ValueError("DEV provenance must contain a valid source wrapper SHA-256")
        if not isinstance(deployed_artifact_sha, str) or not re.fullmatch(sha256_pattern, deployed_artifact_sha):
            raise ValueError("DEV provenance must contain a valid deployed artifact SHA-256")
        if deployed_artifact_sha.lower() != self.expected_model_sha256.lower():
            raise ValueError("Policy expected model SHA-256 must match the deployed artifact SHA-256")
        return self


def load_risk_policy(path: Path) -> RiskPolicyConfig:
    """Load and validate the explicit, versioned serving policy configuration."""

    return RiskPolicyConfig.model_validate_json(path.read_text(encoding="utf-8"))


def insufficient_evidence_risk(reason: str, policy: RiskPolicyConfig) -> RiskAssessment:
    return RiskAssessment(
        level=RiskLevel.INSUFFICIENT_EVIDENCE,
        band=RiskBand.INSUFFICIENT_EVIDENCE,
        action=policy.actions.insufficient_evidence,
        model_score=None,
        policy_version=policy.policy_version,
        policy_rule=reason,
        policy_notice=policy.notice,
    )


def apply_sih26104_policy(output: AntiSpoofOutput, policy: RiskPolicyConfig) -> RiskAssessment:
    """Map eligible B0 evidence to policy bands without changing the model score."""

    score = output.spoof_probability
    actual_sha = output.model_sha256
    if actual_sha is None or actual_sha.lower() != policy.expected_model_sha256.lower():
        actual = actual_sha or "missing"
        return RiskAssessment(
            level=RiskLevel.INSUFFICIENT_EVIDENCE,
            band=RiskBand.INSUFFICIENT_EVIDENCE,
            action=policy.actions.model_mismatch,
            model_score=score,
            policy_version=policy.policy_version,
            policy_rule=(
                "No risk band was issued because the inference checkpoint SHA-256 "
                f"{actual} does not match the policy-bound B0 checkpoint "
                f"{policy.expected_model_sha256}. The raw model score is preserved."
            ),
            policy_notice=policy.notice,
        )

    lower = policy.thresholds.low_medium_boundary
    upper = policy.thresholds.medium_high_boundary
    if score >= upper:
        band, legacy_level, action = RiskBand.HIGH_RISK, RiskLevel.HIGH, policy.actions.high_risk
        rule = f"spoof_probability {score:.8f} >= DEV-selected HIGH boundary {upper:.8f}."
    elif score >= lower:
        band, legacy_level, action = RiskBand.MEDIUM_RISK, RiskLevel.SUSPICIOUS, policy.actions.medium_risk
        rule = f"{lower:.8f} <= spoof_probability {score:.8f} < {upper:.8f}."
    else:
        band, legacy_level, action = RiskBand.LOW_RISK, RiskLevel.LOW, policy.actions.low_risk
        rule = f"spoof_probability {score:.8f} < DEV-selected MEDIUM boundary {lower:.8f}."

    return RiskAssessment(
        level=legacy_level,
        band=band,
        action=action,
        model_score=score,
        policy_version=policy.policy_version,
        policy_rule=rule,
        policy_notice=policy.notice,
    )
