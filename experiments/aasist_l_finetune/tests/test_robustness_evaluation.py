from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "evaluate_robustness.py"
SPEC = importlib.util.spec_from_file_location("robustness_evaluation", SCRIPT)
assert SPEC and SPEC.loader
robustness = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = robustness
SPEC.loader.exec_module(robustness)


def test_default_config_is_pinned_to_the_declared_frozen_checkpoint() -> None:
    config = robustness.load_config(robustness.DEFAULT_CONFIG)
    assert config["frozen_checkpoint"]["sha256"] == robustness.FROZEN_CHECKPOINT_SHA256
    assert config["frozen_spoof_threshold"] is None


def test_manifest_records_duplicate_invalid_missing_and_blind_rows(tmp_path: Path) -> None:
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text("\n".join([
        json.dumps({"utterance_id": "b", "audio_path": "missing.wav"}),
        json.dumps({"utterance_id": "a", "audio_path": "missing.wav", "ground_truth_label": "spoof"}),
        json.dumps({"utterance_id": "a", "audio_path": "missing-2.wav", "ground_truth_label": "bonafide"}),
        json.dumps({"utterance_id": "bad", "audio_path": "x.wav", "ground_truth_label": "unknown"}),
        "not-json",
    ]), encoding="utf-8")
    records = robustness.parse_manifest(manifest)
    assert [item["utterance_id"] for item in records] == [None, "a", "a", "b", "bad"]
    assert sum(item["rejection_reasons"] == ["DUPLICATE_UTTERANCE_ID"] for item in records) == 2
    assert any(item["rejection_reasons"] == ["INVALID_GROUND_TRUTH_LABEL"] for item in records)
    assert any(item["utterance_id"] == "b" and item["ground_truth_label"] is None for item in records)


def test_asvspoof_eval_is_rejected_without_accessing_it(tmp_path: Path) -> None:
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text(json.dumps({
        "utterance_id": "forbidden", "audio_path": "ASVspoof2019_LA_eval/flac/x.flac",
        "dataset_name": "ASVspoof2019 LA", "split": "eval",
    }), encoding="utf-8")
    record = robustness.parse_manifest(manifest)[0]
    assert record["status"] == "invalid_manifest_row"
    assert record["rejection_reasons"] == ["FORBIDDEN_ASVSPOOF2019_LA_EVAL"]


def test_metrics_exclude_rejected_records_and_never_emit_accuracy() -> None:
    records = [
        {"status": "scored", "accepted": True, "model_score": 0.9, "ground_truth_label": "spoof", "latency_ms": 2.0, "rejection_reasons": [], "metadata": {}},
        {"status": "scored", "accepted": True, "model_score": 0.1, "ground_truth_label": "bonafide", "latency_ms": 3.0, "rejection_reasons": [], "metadata": {}},
        {"status": "rejected", "accepted": False, "model_score": None, "ground_truth_label": "spoof", "latency_ms": 1.0, "rejection_reasons": ["INSUFFICIENT_VOICED_DURATION"], "metadata": {}},
    ]
    summary = robustness.summarize(records, threshold=0.5, validation_only=False)
    assert summary["scored_samples"] == 2
    assert summary["rejected_samples"] == 1
    assert summary["score_metrics"]["confusion_matrix"] == {
        "true_positive": 1, "false_positive": 0, "true_negative": 1, "false_negative": 0,
    }
    assert summary["overall_accuracy"] is None


def test_blind_metrics_are_omitted_but_threshold_decisions_remain_possible() -> None:
    blind = [{"status": "scored", "accepted": True, "model_score": 0.8, "ground_truth_label": None,
              "latency_ms": 1.0, "rejection_reasons": [], "metadata": {}}]
    summary = robustness.summarize(blind, threshold=0.5, validation_only=False)
    assert summary["labels_available"] is False
    assert summary["score_metrics"] is None
    assert "blind test" in summary["metrics_omitted_reason"]
