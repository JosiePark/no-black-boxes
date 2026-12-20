"""Abstract parent class for supervised learning models."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Self

import numpy as np


class SupervisedModel(ABC):
    """Abstract parent class for models that learn to predict targets from features.

    Subclasses implement :meth:`_fit` and :meth:`_predict`; :meth:`fit` and :meth:`predict`
    check the inputs and call them.
    """

    def fit(self, X: np.ndarray, y: np.ndarray) -> Self:
        """Fit the model to a dataset.

        Parameters
        ----------
        X : ndarray of shape (n_examples, n_features)
            At least one example.
        y : ndarray of shape (n_examples,)

        Returns
        -------
        Self
            The fitted model, so calls can be chained.

        Raises
        ------
        ValueError
            If ``X`` is not 2-D or has no rows, or ``y`` is not 1-D with one entry per row.
        """
        if X.ndim != 2:
            raise ValueError(f"X must be 2-D (n_examples, n_features), got shape {X.shape}")
        if y.ndim != 1:
            raise ValueError(f"y must be 1-D (n_examples,), got shape {y.shape}")
        if X.shape[0] == 0:
            raise ValueError(f"X must have at least one example, got shape {X.shape}")
        if y.shape[0] != X.shape[0]:
            raise ValueError(
                f"y must have one entry per example in X: expected shape ({X.shape[0]},), "
                f"got {y.shape}"
            )

        self._fit(X, y)
        self.n_features_ = X.shape[1]  # set last, so a failed first fit does not look fitted
        return self

    @abstractmethod
    def _fit(self, X: np.ndarray, y: np.ndarray) -> None:
        """Learn from checked data, setting the fitted attributes only once fitting succeeds."""

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict the target of each example.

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
        return self._predict(X)

    def _check_predict_input(self, X: np.ndarray) -> None:
        """Raise ``ValueError`` if the model is not fitted or ``X`` has the wrong shape."""
        if not hasattr(self, "n_features_"):
            raise ValueError("This model is not fitted yet: call fit before predict")
        if X.ndim != 2 or X.shape[1] != self.n_features_:
            raise ValueError(
                f"X must have the same features as in fit: expected shape "
                f"(n_examples, {self.n_features_}), got {X.shape}"
            )

    @abstractmethod
    def _predict(self, X: np.ndarray) -> np.ndarray:
        """Predict one target per row of a checked ``X``."""
