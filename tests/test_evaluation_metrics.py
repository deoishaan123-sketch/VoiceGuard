import numpy as np
import pytest

from tests.evaluation.metrics import (
    confusion_matrix,
    eer,
    far,
    frr,
    precision,
    recall,
    roc_auc,
    roc_curve,
    threshold_sweep,
)


def test_perfect_spoof_separation_has_unit_auc_and_zero_eer() -> None:
    labels = [0, 0, 1, 1]
    scores = [0.1, 0.2, 0.8, 0.9]

    value, threshold = eer(labels, scores)

    assert roc_auc(labels, scores) == 1.0
    assert value == 0.0
    assert 0.8 <= threshold <= 0.9


def test_identical_score_distributions_have_chance_auc_and_half_eer() -> None:
    labels = [0, 0, 1, 1]
    scores = [0.5, 0.5, 0.5, 0.5]

    value, _ = eer(labels, scores)

    assert roc_auc(labels, scores) == 0.5
    assert value == pytest.approx(0.5)


def test_threshold_confusion_far_frr_precision_and_recall() -> None:
    labels = [0, 0, 1, 1]
    scores = [0.1, 0.7, 0.6, 0.9]

    matrix = confusion_matrix(labels, scores, 0.65)

    assert matrix.true_negative == 1
    assert matrix.false_positive == 1
    assert matrix.false_negative == 1
    assert matrix.true_positive == 1
    assert far(matrix) == 0.5
    assert frr(matrix) == 0.5
    assert precision(matrix) == 0.5
    assert recall(matrix) == 0.5


def test_threshold_sweep_reports_each_requested_threshold() -> None:
    sweep = threshold_sweep([0, 1], [0.2, 0.8], thresholds=[0.9, 0.5, 0.1])

    assert [entry.threshold for entry in sweep] == [0.9, 0.5, 0.1]
    assert [entry.confusion.true_positive for entry in sweep] == [0, 1, 1]


def test_roc_curve_rejects_single_class_data() -> None:
    with pytest.raises(ValueError, match="both bonafide and spoof"):
        roc_curve([1, 1], [0.7, 0.8])


def test_metrics_reject_non_finite_scores() -> None:
    with pytest.raises(ValueError, match="finite"):
        confusion_matrix([0, 1], [0.1, np.nan], 0.5)
