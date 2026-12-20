"""Splitting a model's squared error into bias and variance."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class BiasVariance:
    r"""Squared bias and variance of a model, as returned by :func:`bias_variance`.

    Both are averaged over the :math:`n` inputs. See :func:`bias_variance` for the full
    equations.

    Attributes
    ----------
    bias_squared : float
        Average squared gap :math:`\left(\bar{f}(x_i) - f(x_i)\right)^2` between the
        average fit and the true average target.
    variance : float
        Average squared gap :math:`\left(\hat{f}_m(x_i) - \bar{f}(x_i)\right)^2` between
        each fit and the average fit, over the :math:`M` fits as well as the inputs.
    """

    bias_squared: float
    variance: float


def bias_variance(predictions: np.ndarray, truth: np.ndarray) -> BiasVariance:
    r"""Squared bias and variance of a model fitted to many training sets.

    Fit the same model to :math:`M` different training sets, and write
    :math:`\hat{f}_m(x)` for the prediction of fit :math:`m` at input :math:`x`.
    With the average fit

    .. math::

        \bar{f}(x) = \frac{1}{M} \sum_{m=1}^{M} \hat{f}_m(x),

    the squared bias and the variance, averaged over the :math:`n` inputs, are

    .. math::

        \text{bias}^2 = \frac{1}{n} \sum_{i=1}^{n}
            \left(\bar{f}(x_i) - f(x_i)\right)^2,
        \qquad
        \text{variance} = \frac{1}{n} \sum_{i=1}^{n} \frac{1}{M} \sum_{m=1}^{M}
            \left(\hat{f}_m(x_i) - \bar{f}(x_i)\right)^2.

    They add up to the mean squared gap between the predictions and the truth.

    Parameters
    ----------
    predictions : ndarray of shape (n_fits, n_examples)
        Predictions :math:`\hat{f}_m(x_i)`: one row per fit, one column per input.
    truth : ndarray of shape (n_examples,)
        True average target :math:`f(x_i)` at each input. This is not the observed
        target :math:`y_i`, which would add the noise to the squared bias.

    Returns
    -------
    BiasVariance
        The squared bias and the variance, in squared units of the target.

    Raises
    ------
    ValueError
        If ``predictions`` is not a non-empty 2D array, or ``truth`` does not have
        one value per column of ``predictions``.
    """
    if predictions.ndim != 2 or predictions.size == 0:
        raise ValueError(
            "predictions must be non-empty with shape (n_fits, n_examples), "
            f"got shape {predictions.shape}"
        )
    n_examples = predictions.shape[1]
    if truth.shape != (n_examples,):
        raise ValueError(f"truth must have shape ({n_examples},), got shape {truth.shape}")

    # Average over the fits (rows): one value per input
    average_fit = predictions.mean(axis=0)
    bias_squared_per_input = (average_fit - truth) ** 2
    variance_per_input = np.mean((predictions - average_fit) ** 2, axis=0)

    # Average over the inputs: one number each
    return BiasVariance(
        bias_squared=float(bias_squared_per_input.mean()),
        variance=float(variance_per_input.mean()),
    )
