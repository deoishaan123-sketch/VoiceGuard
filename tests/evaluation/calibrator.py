"""Calibration utilities for future labelled development data.

This module deliberately contains no fitted parameters. It fits deterministic Platt scaling only
when a caller supplies a labelled development set, using the same spoof-positive score direction
as AASIST softmax index 0.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PlattScaler:
    """Logistic calibration parameters for a spoof-positive scalar score."""

    slope: float
    intercept: float


def _labels(labels: Iterable[int | bool], *, require_both_classes: bool = False) -> np.ndarray:
    values = np.asarray(list(labels), dtype=float)
    if values.ndim != 1 or values.size == 0:
        raise ValueError("Labels must be a non-empty one-dimensional sequence.")
    if not np.isin(values, (0.0, 1.0)).all():
        raise ValueError("Labels must use 0 for bonafide and 1 for spoof.")
    if require_both_classes and (values.size < 2 or np.unique(values).size != 2):
        raise ValueError("Calibration requires both bonafide and spoof labels.")
    return values


def _scores(scores: Iterable[float], expected_size: int) -> np.ndarray:
    values = np.asarray(list(scores), dtype=float)
    if values.ndim != 1 or values.size != expected_size or not np.isfinite(values).all():
        raise ValueError("Scores must be finite, one-dimensional, and match the label count.")
    return values


def _sigmoid(values: np.ndarray) -> np.ndarray:
    clipped = np.clip(values, -500.0, 500.0)
    return 1.0 / (1.0 + np.exp(-clipped))


def fit_platt_scaler(
    scores: Iterable[float],
    labels: Iterable[int | bool],
    *,
    l2_regularization: float = 1e-6,
    max_iterations: int = 100,
    tolerance: float = 1e-9,
) -> PlattScaler:
    """Fit a deterministic L2-stabilised logistic calibration model.

    The input score is a spoof-positive model score, not a production risk threshold. The small
    slope-only L2 penalty keeps the optimisation finite for perfectly separable development data.
    """

    encoded_labels = _labels(labels, require_both_classes=True)
    values = _scores(scores, encoded_labels.size)
    if l2_regularization < 0 or max_iterations < 1 or tolerance <= 0:
        raise ValueError("Regularization, iteration count, and tolerance must be positive.")

    design = np.column_stack((values, np.ones(values.size)))
    parameters = np.zeros(2, dtype=float)
    penalty = np.array([l2_regularization, 0.0])
    for _ in range(max_iterations):
        probabilities = _sigmoid(design @ parameters)
        gradient = design.T @ (probabilities - encoded_labels) + penalty * parameters
        weights = probabilities * (1.0 - probabilities)
        hessian = (design.T * weights) @ design + np.diag(penalty)
        try:
            step = np.linalg.solve(hessian, gradient)
        except np.linalg.LinAlgError as error:
            raise ValueError("Calibration design is numerically singular.") from error
        parameters -= step
        if float(np.max(np.abs(step))) <= tolerance:
            break
    return PlattScaler(slope=float(parameters[0]), intercept=float(parameters[1]))


def apply_platt_scaler(scores: Iterable[float], scaler: PlattScaler) -> np.ndarray:
    """Apply already-fitted calibration parameters and return spoof probabilities in [0, 1]."""

    values = np.asarray(list(scores), dtype=float)
    if values.ndim != 1 or not np.isfinite(values).all():
        raise ValueError("Scores must be a finite one-dimensional sequence.")
    return _sigmoid(scaler.slope * values + scaler.intercept)


def expected_calibration_error(
    probabilities: Iterable[float], labels: Iterable[int | bool], *, n_bins: int = 10
) -> float:
    """Compute equally spaced-bin ECE for spoof probabilities and spoof-positive labels."""

    encoded_labels = _labels(labels)
    values = _scores(probabilities, encoded_labels.size)
    if n_bins < 1:
        raise ValueError("n_bins must be at least one.")
    if np.any((values < 0.0) | (values > 1.0)):
        raise ValueError("ECE requires probabilities in the inclusive [0, 1] range.")

    bins = np.minimum((values * n_bins).astype(int), n_bins - 1)
    error = 0.0
    for index in range(n_bins):
        members = bins == index
        if members.any():
            error += float(members.mean()) * abs(float(values[members].mean()) - float(encoded_labels[members].mean()))
    return error


def brier_score(probabilities: Iterable[float], labels: Iterable[int | bool]) -> float:
    """Return the Brier score for spoof probabilities."""

    encoded_labels = _labels(labels)
    values = _scores(probabilities, encoded_labels.size)
    if np.any((values < 0.0) | (values > 1.0)):
        raise ValueError("Brier score requires probabilities in the inclusive [0, 1] range.")
    return float(np.mean(np.square(values - encoded_labels)))
