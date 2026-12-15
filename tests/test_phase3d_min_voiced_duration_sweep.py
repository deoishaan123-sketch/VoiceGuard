from tests.phase3d_min_voiced_duration_sweep import coverage_summary, threshold_samples


def test_threshold_coverage_is_label_specific_and_uses_16khz_samples() -> None:
    records = [
        {"label": "bonafide", "voiced_samples": 16_000},
        {"label": "bonafide", "voiced_samples": 7_999},
        {"label": "spoof", "voiced_samples": 8_000},
        {"label": "spoof", "voiced_samples": 4_000},
    ]

    summary = coverage_summary(records, threshold_samples(0.5))

    assert threshold_samples(4.0375) == 64_600
    assert summary["per_label"]["bonafide"]["coverage_percentage"] == 50.0
    assert summary["per_label"]["spoof"]["coverage_percentage"] == 50.0
    assert summary["overall_coverage_percentage"] == 50.0
    assert summary["bonafide_to_spoof_coverage_ratio"] == 1.0
