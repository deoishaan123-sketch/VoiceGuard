from __future__ import annotations

import importlib.util
import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest

EXPERIMENT_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = EXPERIMENT_ROOT.parents[1]
SCRIPT = EXPERIMENT_ROOT / "evaluate_production_path.py"
CONFIG_PATH = EXPERIMENT_ROOT / "production_path_eval_t1p5_frozen_eval_config.json"
SPEC = importlib.util.spec_from_file_location("frozen_eval_production_path", SCRIPT)
assert SPEC and SPEC.loader
evaluator = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = evaluator
SPEC.loader.exec_module(evaluator)


def _config() -> dict[str, object]:
    return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))


def _checkpoint_path() -> Path:
    return EXPERIMENT_ROOT / "runs" / "run_20260921T185346Z" / "checkpoints" / "best_dev.pt"


def _matching_hashes(path: Path) -> str:
    if path.name == "best_dev.pt":
        return "3d286968f17aaeedb9c89f6f8cafc07be1881dddb0f72153b704cf812e420985"
    if path.name == "dev_t1p5_calibration.json":
        return "dbe97c7c778b79bbe84b6204de81d5cdae9f2277bd58ab5816b581384dfab9c1"
    raise AssertionError(f"Unexpected hash target: {path}")


def _result(label: str, accepted: bool, score: float | None) -> dict[str, object]:
    return {
        "ground_truth_label": label,
        "accepted": accepted,
        "spoof_probability": score,
        "rejection_reasons": ["INSUFFICIENT_VOICED_DURATION"] if not accepted else [],
    }


def test_checkpoint_hash_mismatch_fails_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    config = _config()
    monkeypatch.setattr(evaluator, "_sha256", lambda _path: "mismatch")

    with pytest.raises(ValueError, match="checkpoint SHA-256 mismatch"):
        evaluator._validate_frozen_eval_config(_checkpoint_path(), CONFIG_PATH, config)


def test_calibration_hash_mismatch_fails_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    config = _config()

    def mismatched_calibration_hash(path: Path) -> str:
        return _matching_hashes(path) if path.name == "best_dev.pt" else "mismatch"

    monkeypatch.setattr(evaluator, "_sha256", mismatched_calibration_hash)

    with pytest.raises(ValueError, match="calibration artifact SHA-256 mismatch"):
        evaluator._validate_frozen_eval_config(_checkpoint_path(), CONFIG_PATH, config)


def test_threshold_mismatch_fails_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    config = _config()
    config["calibration"]["frozen_spoof_probability_threshold"] = 0.98
    monkeypatch.setattr(evaluator, "_sha256", _matching_hashes)

    with pytest.raises(ValueError, match="must be exactly 0.986800"):
        evaluator._validate_frozen_eval_config(_checkpoint_path(), CONFIG_PATH, config)


def test_eval_summary_never_invokes_eer_and_uses_the_fixed_threshold(monkeypatch: pytest.MonkeyPatch) -> None:
    forbidden_evaluation = types.ModuleType("evaluation")

    def forbidden_compute_eer(*_args: object) -> None:
        raise AssertionError("Eval must not call compute_eer")

    forbidden_evaluation.compute_eer = forbidden_compute_eer
    monkeypatch.setitem(sys.modules, "evaluation", forbidden_evaluation)
    results = [
        _result("bonafide", True, 0.99),
        _result("bonafide", True, 0.10),
        _result("spoof", True, 0.99),
        _result("spoof", True, 0.20),
    ]

    summary = evaluator._summarize_frozen_eval(results, 0.986800)

    assert "eer_percent_accepted_only" not in summary
    assert summary["accepted_only_classification_metrics"] == {
        "positive_class": "spoof",
        "decision_rule": "spoof iff spoof_probability >= frozen_spoof_probability_threshold",
        "true_positive": 1,
        "true_negative": 1,
        "false_positive": 1,
        "false_negative": 1,
        "false_positive_rate_percent": 50.0,
        "false_negative_rate_percent": 50.0,
        "accuracy_percent": 50.0,
        "population_notice": (
            "Classification metrics use accepted/scored samples only. Rejected samples are not model decisions "
            "and are excluded from classification metrics."
        ),
    }


def test_rejected_samples_are_excluded_from_fixed_threshold_metrics() -> None:
    results = [
        _result("bonafide", True, 0.10),
        _result("spoof", True, 0.99),
        _result("spoof", False, 1.00),
    ]

    summary = evaluator._summarize_frozen_eval(results, 0.986800)
    metrics = summary["accepted_only_classification_metrics"]

    assert summary["total"] == 3
    assert summary["accepted"] == 2
    assert summary["rejected"] == 1
    assert metrics["true_positive"] == 1
    assert metrics["false_negative"] == 0
    assert metrics["accuracy_percent"] == 100.0


def test_dev_summary_retains_its_existing_eer_behavior(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_evaluation = types.ModuleType("evaluation")
    fake_evaluation.compute_eer = lambda _bonafide, _spoof: (0.125, 0.25)
    monkeypatch.setitem(sys.modules, "evaluation", fake_evaluation)
    results = [
        _result("bonafide", True, 0.10) | {"bonafide_probability": 0.90},
        _result("spoof", True, 0.99) | {"bonafide_probability": 0.01},
    ]

    summary = evaluator._summarize(results, {"np": np})

    assert summary["eer_percent_accepted_only"] == 12.5
    assert summary["eer_threshold_bonafide_probability_accepted_only"] == 0.25
    assert "accepted_only_classification_metrics" not in summary
