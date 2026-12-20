"""Losses that compare predictions with the true targets."""

from __future__ import annotations

import numpy as np


def mean_squared_error(y: np.ndarray, y_hat: np.ndarray) -> float:
    r"""Mean squared error between the targets and the predictions.

    The average over the :math:`n` examples of the squared error loss
    :math:`\ell(y_i, \hat{y}_i) = (y_i - \hat{y}_i)^2`:

    .. math::

        \hat{E} = \frac{1}{n} \sum_{i=1}^{n} \left(y_i - \hat{y}_i\right)^2

    This compares any targets and predictions, whichever model made them. It is not the
    objective :class:`~noblackbox.supervised_learning.linear_regression.MeanSquaredError`,
    which is a function of the parameters of a linear model, for an optimiser to minimise.

    It can be passed as ``loss`` to
    :func:`~noblackbox.model_evaluation.cross_validation.cross_validation_error`.

    Parameters
    ----------
    y : ndarray of shape (n_examples,)
        True targets :math:`y_i`. Not modified.
    y_hat : ndarray of shape (n_examples,)
        Predictions :math:`\hat{y}_i`, in the same order as ``y``. Not modified.

    Returns
    -------
    float
        The mean squared error, in squared units of the target.

    Raises
    ------
    ValueError
        If ``y`` is not 1-D or has no examples, or if ``y_hat`` does not have the same
        shape as ``y``.

    See Also
    --------
    error_rate : The equivalent for predicted classes.
    """
    _check_targets(y, y_hat)
    return float(np.mean((y - y_hat) ** 2))


def error_rate(y: np.ndarray, y_hat: np.ndarray) -> float:
    r"""Fraction of the examples whose class is predicted wrongly.

    The average over the :math:`n` examples of the zero-one loss, which is 1 for a wrong
    prediction and 0 for a correct one:

    .. math::

        \hat{E} = \frac{1}{n} \sum_{i=1}^{n} \ell(y_i, \hat{y}_i),
        \qquad
        \ell(y_i, \hat{y}_i) =
        \begin{cases}
            1 & \text{if } y_i \neq \hat{y}_i \\
            0 & \text{if } y_i = \hat{y}_i
        \end{cases}

    It can be passed as ``loss`` to
    :func:`~noblackbox.model_evaluation.cross_validation.cross_validation_error`.

    Parameters
    ----------
    y : ndarray of shape (n_examples,)
        True classes :math:`y_i`. Not modified.
    y_hat : ndarray of shape (n_examples,)
        Predicted classes :math:`\hat{y}_i`, in the same order as ``y``, e.g. from
        ``LogisticRegression.predict``. These must not be probabilities, e.g. from
        ``predict_proba``: almost all of them would count as wrong, and no error is
        raised. Not modified.

    Returns
    -------
    float
        The error rate, between 0 (every prediction is correct) and 1 (every prediction
        is wrong).

    Raises
    ------
    ValueError
        If ``y`` is not 1-D or has no examples, or if ``y_hat`` does not have the same
        shape as ``y``.

    See Also
    --------
    mean_squared_error : The equivalent for predicted numbers.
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
