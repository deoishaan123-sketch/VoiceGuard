import pytest

from app.schemas.analysis import AntiSpoofOutput, PreventionDecision, RiskAction, RiskBand, RiskLevel
from app.services.risk_policy import (
    RiskPolicyConfig,
    RiskThresholds,
    apply_sih26104_policy,
    insufficient_evidence_risk,
    load_risk_policy,
    prevention_contract_for_action,
)
from app.settings import Settings

DEPLOYED_B0_SHA256 = "afd7146dbec5b89f96e7a473d646af2e247ced2a0b51af8606ddfc1a3b342845"
SOURCE_WRAPPER_SHA256 = "3d286968f17aaeedb9c89f6f8cafc07be1881dddb0f72153b704cf812e420985"


@pytest.fixture(scope="module")
def policy() -> RiskPolicyConfig:
    return load_risk_policy(Settings().risk_policy_config_path)


def output(score: float, model_sha256: str | None = DEPLOYED_B0_SHA256) -> AntiSpoofOutput:
    return AntiSpoofOutput(
        model_id="test-model",
        model_version="test-version",
        model_sha256=model_sha256,
        execution_device="cpu",
        score_direction="class 0 = spoof",
        raw_logits=[1.0, 0.0],
        spoof_probability=score,
        bonafide_probability=1 - score,
        windows_analysed=1,
    )


def test_low_risk_maps_to_allow_continue_and_preserves_score(policy: RiskPolicyConfig) -> None:
    result = apply_sih26104_policy(output(0.4), policy)
    assert result.band is RiskBand.LOW_RISK
    assert result.level is RiskLevel.LOW
    assert result.action is RiskAction.ALLOW_CONTINUE
    assert result.model_score == 0.4


def test_medium_risk_maps_to_warn_and_step_up(policy: RiskPolicyConfig) -> None:
    result = apply_sih26104_policy(output(0.99), policy)
    assert result.band is RiskBand.MEDIUM_RISK
    assert result.level is RiskLevel.SUSPICIOUS  # legacy API name retained
    assert result.action is RiskAction.WARN_STEP_UP


def test_high_risk_maps_to_block_or_strong_verification(policy: RiskPolicyConfig) -> None:
    result = apply_sih26104_policy(output(0.999), policy)
    assert result.band is RiskBand.HIGH_RISK
    assert result.level is RiskLevel.HIGH
    assert result.action is RiskAction.BLOCK_OR_REQUIRE_STRONG_VERIFICATION


@pytest.mark.parametrize(
    ("action", "decision", "sensitive_action_allowed"),
    [
        (RiskAction.ALLOW_CONTINUE, PreventionDecision.ALLOW, True),
        (RiskAction.WARN_STEP_UP, PreventionDecision.STEP_UP_REQUIRED, False),
        (RiskAction.BLOCK_OR_REQUIRE_STRONG_VERIFICATION, PreventionDecision.BLOCKED, False),
        (RiskAction.REQUEST_NEW_SAMPLE, PreventionDecision.REQUEST_NEW_SAMPLE, False),
        (RiskAction.POLICY_MODEL_MISMATCH, PreventionDecision.HOLD, False),
    ],
)
def test_prevention_contract_is_derived_only_from_risk_action(
    action: RiskAction, decision: PreventionDecision, sensitive_action_allowed: bool
) -> None:
    assert prevention_contract_for_action(action) == (decision, sensitive_action_allowed)


def test_boundary_values_enter_the_more_cautious_band(policy: RiskPolicyConfig) -> None:
    lower = policy.thresholds.low_medium_boundary
    upper = policy.thresholds.medium_high_boundary
    assert apply_sih26104_policy(output(lower - 1e-9), policy).band is RiskBand.LOW_RISK
    assert apply_sih26104_policy(output(lower), policy).band is RiskBand.MEDIUM_RISK
    assert apply_sih26104_policy(output(upper - 1e-9), policy).band is RiskBand.MEDIUM_RISK
    assert apply_sih26104_policy(output(upper), policy).band is RiskBand.HIGH_RISK


def test_rejected_audio_has_no_model_score_and_requests_new_sample(policy: RiskPolicyConfig) -> None:
    result = insufficient_evidence_risk("Audio quality gates prevented anti-spoof inference.", policy)
    assert result.band is RiskBand.INSUFFICIENT_EVIDENCE
    assert result.level is RiskLevel.INSUFFICIENT_EVIDENCE
    assert result.action is RiskAction.REQUEST_NEW_SAMPLE
    assert result.model_score is None


def test_policy_fails_closed_for_a_checkpoint_other_than_b0(policy: RiskPolicyConfig) -> None:
    result = apply_sih26104_policy(output(0.999, "814331d088032bb4c3fa61cc014789eadeed464209dd094ab3a2dd6ffbdce27a"), policy)
    assert result.band is RiskBand.INSUFFICIENT_EVIDENCE
    assert result.action is RiskAction.POLICY_MODEL_MISMATCH
    assert result.model_score == 0.999
    assert "does not match" in result.policy_rule


def test_policy_result_is_deterministic(policy: RiskPolicyConfig) -> None:
    first = apply_sih26104_policy(output(0.99), policy).model_dump(mode="json")
    second = apply_sih26104_policy(output(0.99), policy).model_dump(mode="json")
    assert first == second


def test_deployed_identity_matches_export_and_wrapper_remains_provenance(policy: RiskPolicyConfig) -> None:
    assert policy.expected_model_sha256 == DEPLOYED_B0_SHA256
    assert policy.dev_provenance["deployed_artifact_sha256"] == DEPLOYED_B0_SHA256
    assert policy.dev_provenance["source_wrapper_sha256"] == SOURCE_WRAPPER_SHA256
    assert policy.dev_provenance["source_wrapper_sha256"] != policy.expected_model_sha256
    assert apply_sih26104_policy(output(0.99), policy).band is RiskBand.MEDIUM_RISK


def test_policy_fails_closed_for_wrapper_sha_used_as_deployed_identity(policy: RiskPolicyConfig) -> None:
    result = apply_sih26104_policy(output(0.999, SOURCE_WRAPPER_SHA256), policy)
    assert result.band is RiskBand.INSUFFICIENT_EVIDENCE
    assert result.action is RiskAction.POLICY_MODEL_MISMATCH


def test_policy_config_rejects_malformed_or_inconsistent_identity(policy: RiskPolicyConfig) -> None:
    malformed = policy.model_dump()
    malformed["dev_provenance"]["source_wrapper_sha256"] = "not-a-sha256"
    with pytest.raises(ValueError):
        RiskPolicyConfig.model_validate(malformed)

    inconsistent = policy.model_dump()
    inconsistent["dev_provenance"]["deployed_artifact_sha256"] = SOURCE_WRAPPER_SHA256
    with pytest.raises(ValueError):
        RiskPolicyConfig.model_validate(inconsistent)


def test_policy_config_rejects_reversed_thresholds(policy: RiskPolicyConfig) -> None:
    with pytest.raises(ValueError):
        RiskThresholds(low_medium_boundary=0.9, medium_high_boundary=0.8)
