"""Linear regression, fitted with a closed-form solution or an optimiser."""

from __future__ import annotations

import numpy as np

from ..optimisation.base import Objective, Optimiser
from .base import SupervisedModel


class MeanSquaredError(Objective):
    """Mean squared error of a linear model on one dataset, for an optimiser to minimise.

    Stores a copy of ``X`` with a column of ones appended, so ``theta`` holds the weights
    followed by the bias. See the linear regression note.

    Parameters
    ----------
    X : ndarray of shape (n_examples, n_features)
        Without a column of ones.
    y : ndarray of shape (n_examples,)

    Raises
    ------
    ValueError
        If ``X`` is not 2-D, or ``y`` is not 1-D with one entry per row of ``X``.
    """

    def __init__(self, X: np.ndarray, y: np.ndarray) -> None:
        if X.ndim != 2:
            raise ValueError(f"X must be 2-D (n_examples, n_features), got shape {X.shape}")
        if y.shape != (X.shape[0],):
            raise ValueError(
                f"y must have one entry per example in X: expected shape ({X.shape[0]},), "
                f"got {y.shape}"
            )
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
        """Mean squared error over the whole dataset.

        Parameters
        ----------
        theta : ndarray of shape (n_features + 1,)
            Weights, then the bias.

        Returns
        -------
        float
        """
        return float(np.mean((self.y - self.X @ theta) ** 2))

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
        return 2 / len(y) * X.T @ (X @ theta - y)


class LinearRegression(SupervisedModel):
    r"""Linear regression: a weighted sum of the features plus a bias.

    With ``optimiser=None``, fits with a least-squares solver, which also works when features
    are collinear. Otherwise the optimiser starts from zeros and gives no warning if it does
    not converge, so check ``result_``. See the linear regression note.

    Parameters
    ----------
    optimiser : Optimiser or None, default None
        If None, use the closed-form solution.

    Attributes
    ----------
    w\_ : ndarray of shape (n_features,)
    b\_ : float
    result\_ : OptimisationResult or None
        The optimiser's run, or None if the closed-form solution was used.
    n_features\_ : int
    """

    def __init__(self, optimiser: Optimiser | None = None) -> None:
        self.optimiser = optimiser

    def _fit(self, X: np.ndarray, y: np.ndarray) -> None:
        """Find the weights and bias, with the closed-form solution or the optimiser."""
        objective = MeanSquaredError(X, y)
        if self.optimiser is None:
            result = None
            theta = np.linalg.lstsq(objective.X, y)[0]
        else:
            theta_0 = np.zeros(objective.n_parameters)
            result = self.optimiser.minimise(objective, theta_0)
            theta = result.theta

        self.w_ = theta[:-1]
        self.b_ = float(theta[-1])
        self.result_ = result

    def _predict(self, X: np.ndarray) -> np.ndarray:
        """Weighted sum of the features plus the bias."""
        return X @ self.w_ + self.b_
