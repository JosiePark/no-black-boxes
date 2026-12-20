"""Gradient descent, using the whole dataset or batches of examples for each update."""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np

from .base import Objective, Optimiser


class GradientDescent(Optimiser):
    """Gradient descent with a fixed learning rate and any batch size.

    Each iteration is one epoch: the examples are shuffled and the parameters updated
    once per batch. Small batches may never converge to ``tolerance``. See the gradient
    descent note.

    Parameters
    ----------
    learning_rate : float, default 0.01
    batch_size : int or None, default None
        If None, or at least the number of examples, each update uses the whole dataset.
    n_iter : int, default 1000
        Maximum number of epochs.
    tolerance : float, default 1e-5
    rng : numpy.random.Generator or None, default None
        Used to shuffle the examples.

    Raises
    ------
    ValueError
        If ``learning_rate`` is not positive, or ``batch_size`` or ``n_iter`` is below 1,
        or ``tolerance`` is negative.
    """

    def __init__(
        self,
        learning_rate: float = 0.01,
        batch_size: int | None = None,
        n_iter: int = 1000,
        tolerance: float = 1e-5,
        rng: np.random.Generator | None = None,
    ) -> None:
        super().__init__(n_iter=n_iter, tolerance=tolerance)
        if not learning_rate > 0:  # written this way round so that NaN is rejected too
            raise ValueError(f"learning_rate must be positive, got {learning_rate}")
        if batch_size is not None and batch_size < 1:
            raise ValueError(f"batch_size must be at least 1, got {batch_size}")
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.rng = rng if rng is not None else np.random.default_rng()

    def _step(self, objective: Objective, theta: np.ndarray) -> np.ndarray:
        """Run one epoch: update the parameters once for each batch."""
        for indices in self._batches(objective.n_examples):
            theta = theta - self.learning_rate * objective.gradient(theta, indices)
        return theta

    def _batches(self, n_examples: int) -> Iterator[np.ndarray | None]:
        """Yield the row indices of each batch in one epoch, or None once for all rows."""
        if self.batch_size is None or self.batch_size >= n_examples:
            yield None
            return

        shuffled = self.rng.permutation(n_examples)
        for start in range(0, n_examples, self.batch_size):
            yield shuffled[start : start + self.batch_size]


class BatchGradientDescent(GradientDescent):
    """Gradient descent using the whole dataset for every update.

    :class:`GradientDescent` with ``batch_size=None``: one update per iteration, with no
    randomness.

    Parameters
    ----------
    learning_rate : float, default 0.01
    n_iter : int, default 1000
    tolerance : float, default 1e-5

    Raises
    ------
    ValueError
        If ``learning_rate`` is not positive, ``n_iter`` is below 1, or ``tolerance`` is
        negative.
    """

    def __init__(
        self, learning_rate: float = 0.01, n_iter: int = 1000, tolerance: float = 1e-5
    ) -> None:
        super().__init__(
            learning_rate=learning_rate, batch_size=None, n_iter=n_iter, tolerance=tolerance
        )


class StochasticGradientDescent(GradientDescent):
    """Gradient descent using one example for each update.

    :class:`GradientDescent` with ``batch_size=1``. With a fixed learning rate the
    parameters usually keep moving near the minimum, so a run may not converge.

    Parameters
    ----------
    learning_rate : float, default 0.01
    n_iter : int, default 1000
        Maximum number of epochs.
    tolerance : float, default 1e-5
    rng : numpy.random.Generator or None, default None
        Used to shuffle the examples.

    Raises
    ------
    ValueError
        If ``learning_rate`` is not positive, ``n_iter`` is below 1, or ``tolerance`` is
        negative.
    """

    def __init__(
        self,
        learning_rate: float = 0.01,
        n_iter: int = 1000,
        tolerance: float = 1e-5,
        rng: np.random.Generator | None = None,
    ) -> None:
        super().__init__(
            learning_rate=learning_rate, batch_size=1, n_iter=n_iter, tolerance=tolerance, rng=rng
        )


class MiniBatchGradientDescent(GradientDescent):
    """Gradient descent using a small batch of examples for each update.

    :class:`GradientDescent` with a batch size that cannot be None. The last batch of an
    epoch is smaller if ``batch_size`` does not divide the number of examples.

    Parameters
    ----------
    learning_rate : float, default 0.01
    batch_size : int, default 10
    n_iter : int, default 1000
        Maximum number of epochs.
    tolerance : float, default 1e-5
    rng : numpy.random.Generator or None, default None
        Used to shuffle the examples.

    Raises
    ------
    ValueError
        If ``learning_rate`` is not positive, ``batch_size`` is None or below 1,
        ``n_iter`` is below 1, or ``tolerance`` is negative.
    """

    def __init__(
        self,
        learning_rate: float = 0.01,
        batch_size: int = 10,
        n_iter: int = 1000,
        tolerance: float = 1e-5,
        rng: np.random.Generator | None = None,
    ) -> None:
        if batch_size is None:  # pyright: ignore[reportUnnecessaryComparison]
            raise ValueError("batch_size must be an integer, got None")
        super().__init__(
            learning_rate=learning_rate,
            batch_size=batch_size,
            n_iter=n_iter,
            tolerance=tolerance,
            rng=rng,
        )
