"""Deterministic binary metrics for labelled AASIST-L evaluation data.

The positive class is always ``spoof`` (AASIST softmax index 0). A threshold predicts spoof when
``spoof_score >= threshold``. These helpers evaluate labelled data only; they do not calibrate or
change VoxGuard's production risk policy.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import asdict, dataclass

import numpy as np


@dataclass(frozen=True)
class ConfusionMatrix:
    """Binary confusion counts with spoof as the positive class."""

    true_negative: int
    false_positive: int
    false_negative: int
    true_positive: int

    def as_dict(self) -> dict[str, int]:
        return asdict(self)


@dataclass(frozen=True)
class RocCurve:
    false_positive_rate: np.ndarray
    true_positive_rate: np.ndarray
    thresholds: np.ndarray


@dataclass(frozen=True)
class ThresholdMetrics:
    threshold: float
    confusion: ConfusionMatrix
    far: float
    frr: float
    precision: float
    recall: float

    def as_dict(self) -> dict[str, float | int | dict[str, int]]:
        return {
            "threshold": self.threshold,
            "confusion": self.confusion.as_dict(),
            "far": self.far,
            "frr": self.frr,
            "precision": self.precision,
            "recall": self.recall,
        }


def _as_labels(labels: Iterable[int | bool]) -> np.ndarray:
    values = np.asarray(list(labels), dtype=int)
    if values.ndim != 1 or values.size == 0:
        raise ValueError("Labels must be a non-empty one-dimensional sequence.")
    if not np.isin(values, (0, 1)).all():
        raise ValueError("Labels must use 0 for bonafide and 1 for spoof.")
    return values


def _as_scores(scores: Iterable[float], expected_size: int) -> np.ndarray:
    values = np.asarray(list(scores), dtype=float)
    if values.ndim != 1 or values.size != expected_size:
        raise ValueError("Scores must be one-dimensional and match the label count.")
    if not np.isfinite(values).all():
        raise ValueError("Scores must be finite.")
    return values


def _validate_inputs(labels: Iterable[int | bool], scores: Iterable[float]) -> tuple[np.ndarray, np.ndarray]:
    encoded_labels = _as_labels(labels)
    return encoded_labels, _as_scores(scores, encoded_labels.size)


def confusion_matrix(
    labels: Iterable[int | bool], scores: Iterable[float], threshold: float
) -> ConfusionMatrix:
    """Return confusion counts for a spoof-positive score threshold."""

    encoded_labels, values = _validate_inputs(labels, scores)
    predicted_spoof = values >= threshold
    return ConfusionMatrix(
        true_negative=int(np.sum((encoded_labels == 0) & ~predicted_spoof)),
        false_positive=int(np.sum((encoded_labels == 0) & predicted_spoof)),
        false_negative=int(np.sum((encoded_labels == 1) & ~predicted_spoof)),
        true_positive=int(np.sum((encoded_labels == 1) & predicted_spoof)),
    )


def far(confusion: ConfusionMatrix) -> float:
    """False-accept rate: bonafide samples incorrectly predicted as spoof."""

    denominator = confusion.false_positive + confusion.true_negative
    if denominator == 0:
        raise ValueError("FAR requires at least one bonafide sample.")
    return confusion.false_positive / denominator


def frr(confusion: ConfusionMatrix) -> float:
    """False-reject rate: spoof samples incorrectly predicted as bonafide."""

    denominator = confusion.false_negative + confusion.true_positive
    if denominator == 0:
        raise ValueError("FRR requires at least one spoof sample.")
    return confusion.false_negative / denominator


def precision(confusion: ConfusionMatrix) -> float:
    """Spoof precision. Zero is returned when no sample is predicted as spoof."""

    denominator = confusion.true_positive + confusion.false_positive
    return confusion.true_positive / denominator if denominator else 0.0


def recall(confusion: ConfusionMatrix) -> float:
    """Spoof recall, equivalent to ``1 - FRR``."""

    denominator = confusion.true_positive + confusion.false_negative
    if denominator == 0:
        raise ValueError("Recall requires at least one spoof sample.")
    return confusion.true_positive / denominator


def threshold_metrics(
    labels: Iterable[int | bool], scores: Iterable[float], threshold: float
) -> ThresholdMetrics:
    matrix = confusion_matrix(labels, scores, threshold)
    return ThresholdMetrics(
        threshold=float(threshold),
        confusion=matrix,
        far=far(matrix),
        frr=frr(matrix),
        precision=precision(matrix),
        recall=recall(matrix),
    )


def threshold_sweep(
    labels: Iterable[int | bool], scores: Iterable[float], thresholds: Iterable[float] | None = None
) -> list[ThresholdMetrics]:
    """Evaluate explicit thresholds, or every observed score in descending order."""

    encoded_labels, values = _validate_inputs(labels, scores)
    selected_thresholds = np.unique(values)[::-1] if thresholds is None else np.asarray(list(thresholds), dtype=float)
    if selected_thresholds.ndim != 1 or selected_thresholds.size == 0 or not np.isfinite(selected_thresholds).all():
        raise ValueError("Thresholds must be a non-empty sequence of finite values.")
    return [threshold_metrics(encoded_labels, values, float(threshold)) for threshold in selected_thresholds]


def roc_curve(labels: Iterable[int | bool], scores: Iterable[float]) -> RocCurve:
    """Return ROC points sorted by ascending false-positive rate."""

    encoded_labels, values = _validate_inputs(labels, scores)
    positives = int(np.sum(encoded_labels == 1))
    negatives = int(np.sum(encoded_labels == 0))
    if not positives or not negatives:
        raise ValueError("ROC metrics require both bonafide and spoof samples.")

    order = np.argsort(-values, kind="mergesort")
    sorted_scores = values[order]
    sorted_labels = encoded_labels[order]
    cumulative_true_positives = np.cumsum(sorted_labels == 1)
    cumulative_false_positives = np.cumsum(sorted_labels == 0)
    last_indices = np.r_[np.flatnonzero(np.diff(sorted_scores)), sorted_scores.size - 1]

    true_positive_rate = np.r_[0.0, cumulative_true_positives[last_indices] / positives]
    false_positive_rate = np.r_[0.0, cumulative_false_positives[last_indices] / negatives]
    thresholds = np.r_[np.nextafter(sorted_scores[0], np.inf), sorted_scores[last_indices]]
    return RocCurve(false_positive_rate, true_positive_rate, thresholds)


def roc_auc(labels: Iterable[int | bool], scores: Iterable[float]) -> float:
    """Area under the spoof-positive ROC curve."""

    curve = roc_curve(labels, scores)
    widths = np.diff(curve.false_positive_rate)
    heights = (curve.true_positive_rate[:-1] + curve.true_positive_rate[1:]) / 2.0
    return float(np.sum(widths * heights))


def eer(labels: Iterable[int | bool], scores: Iterable[float]) -> tuple[float, float]:
    """Return equal-error rate and its linearly interpolated score threshold."""

    curve = roc_curve(labels, scores)
    false_reject_rate = 1.0 - curve.true_positive_rate
    gap = curve.false_positive_rate - false_reject_rate
    exact = np.flatnonzero(np.isclose(gap, 0.0))
    if exact.size:
        index = int(exact[0])
        return float(curve.false_positive_rate[index]), float(curve.thresholds[index])

    upper = np.flatnonzero(gap > 0.0)
    if not upper.size:
        raise ValueError("Unable to locate an EER crossing.")
    right = int(upper[0])
    left = right - 1
    weight = -gap[left] / (gap[right] - gap[left])
    rate = curve.false_positive_rate[left] + weight * (
        curve.false_positive_rate[right] - curve.false_positive_rate[left]
    )
    threshold = curve.thresholds[left] + weight * (curve.thresholds[right] - curve.thresholds[left])
    return float(rate), float(threshold)
