import numpy as np
import pytest

from tests.evaluation.calibrator import (
    apply_platt_scaler,
    brier_score,
    expected_calibration_error,
    fit_platt_scaler,
)


def test_platt_scaler_is_deterministic_and_preserves_spoof_score_order() -> None:
    scores = [0.05, 0.15, 0.75, 0.95]
    labels = [0, 0, 1, 1]

    first = fit_platt_scaler(scores, labels)
    second = fit_platt_scaler(scores, labels)
    probabilities = apply_platt_scaler(scores, first)

    assert first == second
    assert np.all((0.0 <= probabilities) & (probabilities <= 1.0))
    assert np.all(np.diff(probabilities) > 0)


def test_ece_and_brier_score_use_spoof_positive_probabilities() -> None:
    probabilities = [0.1, 0.9, 0.2, 0.8]
    labels = [0, 1, 0, 1]

    assert expected_calibration_error(probabilities, labels, n_bins=2) == pytest.approx(0.15)
    assert brier_score(probabilities, labels) == pytest.approx(0.025)


def test_calibration_rejects_one_class_fit_and_invalid_probability_range() -> None:
    with pytest.raises(ValueError, match="both bonafide and spoof"):
        fit_platt_scaler([0.1, 0.2], [0, 0])
    with pytest.raises(ValueError, match="inclusive"):
        expected_calibration_error([1.1], [1])


def test_brier_accepts_a_single_class_when_no_fit_is_requested() -> None:
    assert brier_score([0.2, 0.4], [0, 0]) == pytest.approx(0.1)
