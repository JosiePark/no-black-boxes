"""Abstract parent classes for objectives and for the optimisers that minimise them."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np


class Objective(ABC):
    """Abstract parent class for functions that an optimiser can minimise.

    Subclasses take any data in their constructor. Objectives with no data report one
    example.
    """

    @property
    @abstractmethod
    def n_examples(self) -> int:
        """Number of examples in the dataset (1 if there is no data)."""

    @property
    @abstractmethod
    def n_parameters(self) -> int:
        """Length of ``theta``, including any bias."""

    @abstractmethod
    def value(self, theta: np.ndarray) -> float:
        """Objective over the whole dataset, including any regularisation."""

    @abstractmethod
    def gradient(self, theta: np.ndarray, indices: np.ndarray | None = None) -> np.ndarray:
        """Gradient over the examples in ``indices`` (all if None), on the full-data scale."""


class TwiceDifferentiableObjective(Objective):
    """Abstract parent class for objectives that also provide their Hessian."""

    @abstractmethod
    def hessian(self, theta: np.ndarray) -> np.ndarray:
        """Hessian over the whole dataset, of shape (n_parameters, n_parameters)."""


@dataclass
class OptimisationResult:
    """The outcome of one run of an optimiser.

    Parameters
    ----------
    theta : ndarray of shape (n_parameters,)
        Final parameters.
    history : ndarray of shape (n_iterations + 1,)
        Objective value at the start and after each iteration.
    n_iterations : int
    converged : bool
        True only if the run stopped because the gradient norm fell below ``tolerance``.
    """

    theta: np.ndarray
    history: np.ndarray
    n_iterations: int
    converged: bool


class Optimiser(ABC):
    """Abstract parent class for iterative methods that minimise an objective.

    Subclasses implement :meth:`_step`, and may override :meth:`_reset`.

    Parameters
    ----------
    n_iter : int, default 1000
        Maximum number of iterations, each one pass over the dataset.
    tolerance : float, default 1e-5
        Stop once the norm of the full gradient is below this.

    Raises
    ------
    ValueError
        If ``n_iter`` is less than 1 or ``tolerance`` is negative or NaN.
    """

    def __init__(self, n_iter: int = 1000, tolerance: float = 1e-5) -> None:
        if n_iter < 1:
            raise ValueError(f"n_iter must be at least 1, got {n_iter}")
        if not tolerance >= 0:  # written this way round so that NaN is rejected too
            raise ValueError(f"tolerance must be non-negative, got {tolerance}")
        self.n_iter = n_iter
        self.tolerance = tolerance

    def minimise(self, objective: Objective, theta_0: np.ndarray) -> OptimisationResult:
        """Minimise an objective, starting from ``theta_0``.

        Stops when the gradient norm is below ``tolerance``, the objective is no longer
        finite, or after ``n_iter`` iterations. The starting point is checked too, so a
        run can take zero iterations.

        Parameters
        ----------
        objective : Objective
        theta_0 : ndarray of shape (n_parameters,)
            Initial parameters. Not modified.

        Returns
        -------
        OptimisationResult

        Raises
        ------
        ValueError
            If ``theta_0`` does not have shape ``(n_parameters,)``.
        """
        if theta_0.shape != (objective.n_parameters,):
            raise ValueError(
                f"theta_0 must have one entry per parameter: expected shape "
                f"({objective.n_parameters},), got {theta_0.shape}"
            )

        theta = theta_0.astype(float)  # a copy, so theta_0 is never modified
        self._reset(objective, theta)

        J = objective.value(theta)
        history = [J]
        converged = bool(np.isfinite(J)) and self._has_converged(objective, theta)
        t = 0

        while not converged and np.isfinite(J) and t < self.n_iter:
            theta = self._step(objective, theta)
            t += 1
            J = objective.value(theta)
            history.append(J)
            converged = bool(np.isfinite(J)) and self._has_converged(objective, theta)

        return OptimisationResult(
            theta=theta, history=np.array(history), n_iterations=t, converged=converged
        )

    @abstractmethod
    def _step(self, objective: Objective, theta: np.ndarray) -> np.ndarray:
        """Run one iteration and return the new parameters, without modifying ``theta``."""

    def _reset(self, objective: Objective, theta: np.ndarray) -> None:  # noqa: B027
        """Prepare for a new run, before the first iteration. Does nothing by default."""

    def _has_converged(self, objective: Objective, theta: np.ndarray) -> bool:
        """Check whether the norm of the full gradient is below ``tolerance``."""
        return bool(np.linalg.norm(objective.gradient(theta)) < self.tolerance)
