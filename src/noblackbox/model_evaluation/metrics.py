"""Losses that compare predictions with the true targets."""

from __future__ import annotations

import numpy as np


def mean_squared_error(y: np.ndarray, y_hat: np.ndarray) -> float:
    """Average squared difference between targets and predictions.

    Parameters
    ----------
    y : ndarray of shape (n_examples,)
    y_hat : ndarray of shape (n_examples,)

    Returns
    -------
    float

    Raises
    ------
    ValueError
        If ``y`` is not 1-D, is empty, or has a different shape from ``y_hat``.
    """
    _check_targets(y, y_hat)
    return float(np.mean((y - y_hat) ** 2))


def error_rate(y: np.ndarray, y_hat: np.ndarray) -> float:
    """Fraction of the examples whose class is predicted wrongly.

    Parameters
    ----------
    y : ndarray of shape (n_examples,)
    y_hat : ndarray of shape (n_examples,)
        Predicted classes, not probabilities: probabilities raise no error but almost
        all count as wrong.

    Returns
    -------
    float

    Raises
    ------
    ValueError
        If ``y`` is not 1-D, is empty, or has a different shape from ``y_hat``.
    """
    _check_targets(y, y_hat)
    return float(np.mean(y != y_hat))


def _check_targets(y: np.ndarray, y_hat: np.ndarray) -> None:
    """Raise ``ValueError`` unless both are 1-D, non-empty and of the same shape."""
    if y.ndim != 1:
        raise ValueError(f"y is expected to be 1-D. Instead, got a {y.ndim}-D array")
    if y_hat.shape != y.shape:
        raise ValueError(
            f"y_hat must have the same shape as y: expected {y.shape}, got {y_hat.shape}"
        )
    if y.shape[0] == 0:
        raise ValueError("y has no examples")
