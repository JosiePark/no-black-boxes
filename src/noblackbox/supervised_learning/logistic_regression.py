"""Logistic regression for two classes, fitted with an optimiser."""

from __future__ import annotations

import numpy as np

from ..optimisation.base import Optimiser, TwiceDifferentiableObjective
from .base import SupervisedModel


def sigmoid(z: np.ndarray) -> np.ndarray:
    """Map scores to probabilities between 0 and 1, without overflow.

    Parameters
    ----------
    z : ndarray of any shape

    Returns
    -------
    ndarray of the same shape as ``z``
    """
    return np.exp(-np.logaddexp(0, -z))  # 1 / (1 + e^-z), without overflow


class CrossEntropy(TwiceDifferentiableObjective):
    """Mean cross-entropy of a logistic regression model on one dataset, for an optimiser.

    Stores a copy of ``X`` with a column of ones appended, so ``theta`` holds the weights
    followed by the bias. Provides the Hessian, so it also works with Newton's method. See
    the logistic regression note.

    Parameters
    ----------
    X : ndarray of shape (n_examples, n_features)
        Without a column of ones.
    y : ndarray of shape (n_examples,)
        Class labels, each 0 or 1.

    Raises
    ------
    ValueError
        If ``X`` is not 2-D, ``y`` is not 1-D with one entry per row, or ``y`` is not all 0s
        and 1s.
    """

    def __init__(self, X: np.ndarray, y: np.ndarray) -> None:
        if X.ndim != 2:
            raise ValueError(f"X must be 2-D (n_examples, n_features), got shape {X.shape}")
        if y.shape != (X.shape[0],):
            raise ValueError(
                f"y must have one entry per example in X: expected shape ({X.shape[0]},), "
                f"got {y.shape}"
            )
        if not np.isin(y, [0, 1]).all():
            raise ValueError("All values in y must be either 0 or 1")
        self.X = np.column_stack([X, np.ones(X.shape[0])])  # last column is for the bias
        self.y = y

    @property
    def n_examples(self) -> int:
        """Number of examples."""
        return self.X.shape[0]

    @property
    def n_parameters(self) -> int:
        """Number of parameters: one weight per feature, plus the bias."""
        return self.X.shape[1]

    def value(self, theta: np.ndarray) -> float:
        """Mean cross-entropy over the whole dataset.

        Parameters
        ----------
        theta : ndarray of shape (n_features + 1,)
            Weights, then the bias.

        Returns
        -------
        float
        """
        z = self.X @ theta
        # cross-entropy written in terms of z, so it never takes log(0)
        return float(np.mean(np.logaddexp(0, z) - self.y * z))

    def gradient(self, theta: np.ndarray, indices: np.ndarray | None = None) -> np.ndarray:
        """Gradient over the whole dataset, or averaged over the examples in ``indices``.

        Parameters
        ----------
        theta : ndarray of shape (n_features + 1,)
            Weights, then the bias.
        indices : ndarray of shape (batch_size,) or None, default None
            Rows of the batch. If None, use every example.

        Returns
        -------
        ndarray of shape (n_features + 1,)
        """
        X, y = (self.X, self.y) if indices is None else (self.X[indices], self.y[indices])
        return X.T @ (sigmoid(X @ theta) - y) / len(y)

    def hessian(self, theta: np.ndarray) -> np.ndarray:
        """Hessian over the whole dataset.

        Parameters
        ----------
        theta : ndarray of shape (n_features + 1,)
            Weights, then the bias.

        Returns
        -------
        ndarray of shape (n_features + 1, n_features + 1)
        """
        y_hat = sigmoid(self.X @ theta)
        s = y_hat * (1 - y_hat)
        return self.X.T @ (s[:, None] * self.X) / self.n_examples


class LogisticRegression(SupervisedModel):
    r"""Logistic regression for two classes, labelled 0 and 1.

    :meth:`predict` returns 1 where the probability of class 1 is at least 0.5, otherwise 0;
    :meth:`predict_proba` returns that probability. :meth:`fit` raises ``ValueError`` unless
    every target is 0 or 1. The optimiser starts from zeros and gives no warning if it does
    not converge, so check ``result_``. See the logistic regression note.

    Parameters
    ----------
    optimiser : Optimiser
        Required, as there is no closed-form solution.

    Attributes
    ----------
    w\_ : ndarray of shape (n_features,)
    b\_ : float
    result\_ : OptimisationResult
    n_features\_ : int

    Raises
    ------
    TypeError
        If ``optimiser`` is not an ``Optimiser``.
    """

    def __init__(self, optimiser: Optimiser) -> None:
        if not isinstance(optimiser, Optimiser):
            raise TypeError(
                "optimiser must be an Optimiser instance, because logistic regression has no "
                f"closed-form solution, got {optimiser!r}"
            )
        self.optimiser = optimiser

    def _fit(self, X: np.ndarray, y: np.ndarray) -> None:
        """Find the weights and bias with the optimiser, starting from zeros."""
        objective = CrossEntropy(X, y)
        theta_0 = np.zeros(objective.n_parameters)
        result = self.optimiser.minimise(objective, theta_0)
        theta = result.theta

        self.w_ = theta[:-1]
        self.b_ = float(theta[-1])
        self.result_ = result

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict the probability that each example belongs to class 1.

        Parameters
        ----------
        X : ndarray of shape (n_examples, n_features)
            Same features as in :meth:`fit`.

        Returns
        -------
        ndarray of shape (n_examples,)

        Raises
        ------
        ValueError
            If the model is not fitted, or ``X`` is not 2-D with ``n_features_`` columns.
        """
        self._check_predict_input(X)
        return sigmoid(X @ self.w_ + self.b_)

    def _predict(self, X: np.ndarray) -> np.ndarray:
        """Class 1 where its probability is at least 0.5, otherwise class 0."""
        return (self.predict_proba(X) >= 0.5).astype(int)
