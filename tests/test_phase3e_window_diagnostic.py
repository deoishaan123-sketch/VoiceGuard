import pytest

from tests.phase3e_window_diagnostic import window_score_summary


def test_window_score_summary_reports_spread_and_central_tendency() -> None:
    summary = window_score_summary([0.1, 0.5, 0.9])

    assert summary["number_selected_windows"] == 3
    assert summary["mean_spoof_probability"] == 0.5
    assert summary["median_spoof_probability"] == 0.5
    assert summary["standard_deviation"] == pytest.approx(0.326599, abs=1e-6)
    assert summary["max_minus_min_spread"] == 0.8
