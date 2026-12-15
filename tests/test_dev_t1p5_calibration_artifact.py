import json
from pathlib import Path


ARTIFACT_PATH = (
    Path(__file__).resolve().parents[1]
    / "experiments"
    / "aasist_l_finetune"
    / "calibration"
    / "dev_t1p5_calibration.json"
)


def test_dev_t1p5_calibration_artifact_records_the_approved_values() -> None:
    artifact = json.loads(ARTIFACT_PATH.read_text(encoding="utf-8"))

    assert artifact["provenance"]["checkpoint"]["sha256"] == (
        "3d286968f17aaeedb9c89f6f8cafc07be1881dddb0f72153b704cf812e420985"
    )
    assert artifact["provenance"]["production_path_dev_run"]["id"] == (
        "production_path_dev_20260922T151810Z"
    )
    assert artifact["provenance"]["held_out_eval_used_for_threshold_selection"] is False

    policy = artifact["production_path_policy"]
    assert policy["id"] == "T1.5"
    assert policy["short_construction"] == "deterministic_tiling"
    assert policy["minimum_voiced_samples"] == 24000
    assert policy["minimum_voiced_duration_seconds"] == 1.5

    assert artifact["dev_coverage"] == {
        "accepted": 18928,
        "total": 24844,
        "coverage_percent": 76.187409,
    }
    assert [fold["speakers"] for fold in artifact["speaker_disjoint_folds"]] == [
        ["LA_0069", "LA_0070", "LA_0099", "LA_0100"],
        ["LA_0071", "LA_0072", "LA_0101", "LA_0102"],
        ["LA_0073", "LA_0074", "LA_0103", "LA_0104"],
        ["LA_0075", "LA_0076", "LA_0105", "LA_0106"],
        ["LA_0077", "LA_0078", "LA_0107", "LA_0108"],
    ]

    selection = artifact["threshold_selection"]
    assert selection["selected_thresholds"] == [0.983, 0.987, 0.989, 0.99, 0.985]
    assert selection["mean"] == 0.9868
    assert selection["sample_standard_deviation"] == 0.002864
    assert selection["min"] == 0.983
    assert selection["max"] == 0.99
    assert "higher threshold wins ties" in selection["rule"]
    assert artifact["candidate_spoof_probability_threshold"] == 0.9868
    assert "not a production serving threshold" in artifact["status"]

    assert artifact["out_of_fold"] == {
        "population": "Production-path accepted DEV utterances only, scored once in their held-out speaker fold.",
        "bonafide": 1768,
        "spoof": 17160,
        "false_positives": 76,
        "false_negatives": 729,
        "false_positive_rate_percent": 4.299,
        "false_negative_rate_percent": 4.248,
    }
