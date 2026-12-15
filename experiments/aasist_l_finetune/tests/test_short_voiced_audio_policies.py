from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import numpy as np
import pytest


SCRIPT = Path(__file__).resolve().parents[1] / "evaluate_short_voiced_audio_policies.py"
SPEC = importlib.util.spec_from_file_location("short_voiced_audio_policy_experiment", SCRIPT)
assert SPEC and SPEC.loader
experiment = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = experiment
SPEC.loader.exec_module(experiment)


def policy(policy_id: str) -> object:
    config, _paths, policies = experiment.load_experiment_config(experiment.DEFAULT_CONFIG)
    assert config["experiment_version"] == "short-voiced-audio-policy-c1"
    return next(candidate for candidate in policies if candidate.policy_id == policy_id)


def test_one_sample_waveform_tiles_to_one_full_window() -> None:
    constructed = experiment.construct_short_audio(np.array([0.25], dtype=np.float32), "deterministic_tiling")
    assert constructed.shape == (64_600,)
    assert np.all(constructed == np.float32(0.25))


def test_short_waveform_tiles_deterministically() -> None:
    source = np.array([1.0, -2.0, 3.0], dtype=np.float32)
    constructed = experiment.construct_short_audio(source, "deterministic_tiling")
    assert constructed.shape == (64_600,)
    np.testing.assert_array_equal(constructed[:9], np.tile(source, 3))
    assert constructed[-1] == source[(64_600 - 1) % source.size]


def test_short_waveform_right_zero_pads() -> None:
    source = np.array([1.0, -2.0, 3.0], dtype=np.float32)
    constructed = experiment.construct_short_audio(source, "right_zero_padding")
    np.testing.assert_array_equal(constructed[:3], source)
    assert not constructed[3:].any()


def test_exact_window_is_unchanged() -> None:
    source = np.arange(64_600, dtype=np.float32)
    eligible, construction, constructed = experiment.prepare_policy_audio(source, policy("N4"))
    assert eligible and construction == "native"
    assert constructed is source


def test_long_waveform_uses_native_path() -> None:
    source = np.arange(64_601, dtype=np.float32)
    eligible, construction, constructed = experiment.prepare_policy_audio(source, policy("T1"))
    assert eligible and construction == "native"
    assert constructed is source


def test_n4_rejects_below_full_window() -> None:
    eligible, construction, constructed = experiment.prepare_policy_audio(np.zeros(64_599, dtype=np.float32), policy("N4"))
    assert not eligible and construction == "not_constructed" and constructed is None


@pytest.mark.parametrize(
    ("policy_id", "accepted_samples", "rejected_samples"),
    [("T1", 16_000, 15_999), ("T1.5", 24_000, 23_999), ("T2", 32_000, 31_999), ("T3", 48_000, 47_999)],
)
def test_policy_duration_boundaries(policy_id: str, accepted_samples: int, rejected_samples: int) -> None:
    selected = policy(policy_id)
    accepted, _construction, constructed = experiment.prepare_policy_audio(np.ones(accepted_samples, dtype=np.float32), selected)
    rejected, construction, missing = experiment.prepare_policy_audio(np.ones(rejected_samples, dtype=np.float32), selected)
    assert accepted and constructed is not None and constructed.size == 64_600
    assert not rejected and construction == "not_constructed" and missing is None


def test_configured_dev_folds_are_speaker_disjoint_and_exhaustive() -> None:
    config, paths, _policies = experiment.load_experiment_config(experiment.DEFAULT_CONFIG)
    items, mapping = experiment.build_and_validate_folds(config, paths["dev_protocol"])
    assert len(items) == 24_844
    assert len({item.utterance_id for item in items}) == 24_844
    assert len(mapping) == 20
    assert {item.speaker_id for item in items} == set(mapping)
    for speaker, fold in mapping.items():
        assert {item.fold_id for item in items if item.speaker_id == speaker} == {fold}


def test_paired_comparison_requires_identical_eligible_ids() -> None:
    def scored(item_id: str, score: float) -> dict[str, object]:
        return {"utterance_id": item_id, "scored": True, "ground_truth_label": "spoof" if item_id.endswith("s") else "bonafide", "final_aggregated_score": score, "aggregated_logits": [score, 0.0]}

    left = [scored("a", 0.2), scored("bs", 0.8)]
    right = [scored("a", 0.3), scored("bs", 0.7)]
    report = experiment.paired_comparison("T1", "Z1", left, right)
    assert report["eligible_id_sets_identical"] is True
    with pytest.raises(ValueError, match="identical eligible"):
        experiment.paired_comparison("T1", "Z1", left, right[:1])


def test_score_aggregation_occurs_on_logits_before_softmax() -> None:
    logits = np.array([[8.0, 0.0], [0.0, 0.0]], dtype=np.float64)
    aggregated, probabilities = experiment.aggregate_logits_before_softmax(logits)
    probability_average = np.array([np.exp(row - row.max()) / np.exp(row - row.max()).sum() for row in logits]).mean(axis=0)
    np.testing.assert_allclose(aggregated, [4.0, 0.0])
    assert probabilities[0] > 0.98
    assert not np.allclose(probabilities, probability_average)
