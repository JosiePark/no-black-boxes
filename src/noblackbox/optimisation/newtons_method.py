"""Newton's method, which uses the curvature of the objective to choose each step."""

from __future__ import annotations

import numpy as np

from .base import Objective, Optimiser, TwiceDifferentiableObjective


class NewtonsMethod(Optimiser):
    """Newton's method with full steps and no safeguards.

    :meth:`minimise` needs a
    :class:`~noblackbox.optimisation.base.TwiceDifferentiableObjective` and raises
    ``TypeError`` otherwise. Far from a minimum the run can diverge, or converge to a
    maximum or saddle point; :class:`DampedNewtonsMethod` guards against this. See the
    Newton's method note.

    Parameters
    ----------
    n_iter : int, default 100
    tolerance : float, default 1e-5

    Raises
    ------
    ValueError
        If ``n_iter`` is less than 1 or ``tolerance`` is negative.
    """

    def __init__(self, n_iter: int = 100, tolerance: float = 1e-5) -> None:
        super().__init__(n_iter=n_iter, tolerance=tolerance)

    def _reset(self, objective: Objective, theta: np.ndarray) -> None:
        """Check that the objective provides a Hessian, before the first iteration."""
        self._check_objective(objective)

    def _step(self, objective: Objective, theta: np.ndarray) -> np.ndarray:
        """Move to the flat point of the local quadratic approximation to the objective."""
        objective = self._check_objective(objective)
        # solve H delta = -grad J for the step, rather than computing the inverse of H
        delta = np.linalg.solve(objective.hessian(theta), -objective.gradient(theta))
        return theta + delta

    @staticmethod
    def _check_objective(objective: Objective) -> TwiceDifferentiableObjective:
        """Return the objective, or raise ``TypeError`` if it does not provide a Hessian."""
        if not isinstance(objective, TwiceDifferentiableObjective):
            raise TypeError(
                "Newton's method needs the Hessian, so objective must be a "
                f"TwiceDifferentiableObjective, got {type(objective).__name__}"
            )
        return objective


class DampedNewtonsMethod(NewtonsMethod):
    """Newton's method with a backtracking line search.

    Halves each step until the objective decreases enough, and falls back to the gradient
    descent direction when the Newton direction is not downhill. Like
    :class:`NewtonsMethod`, :meth:`minimise` raises ``TypeError`` for an objective without
    a Hessian. See the Newton's method note.

    Parameters
    ----------
    n_iter : int, default 100
    tolerance : float, default 1e-5

    Raises
    ------
    ValueError
        If ``n_iter`` is less than 1 or ``tolerance`` is negative.
    """

    _SUFFICIENT_DECREASE = 1e-4  # c in the Armijo condition
    _MAX_HALVINGS = 50  # by then alpha is about 1e-15

    def _step(self, objective: Objective, theta: np.ndarray) -> np.ndarray:
        """Move along the Newton direction, halving the step until J decreases enough."""
        objective = self._check_objective(objective)
        J = objective.value(theta)
        gradient = objective.gradient(theta)

        delta = np.linalg.solve(objective.hessian(theta), -gradient)
        slope = gradient @ delta
        if not slope < 0:  # not downhill, so use the gradient descent direction instead
            delta = -gradient
            slope = gradient @ delta

        alpha = 1.0
        for _ in range(self._MAX_HALVINGS):
            theta_new = theta + alpha * delta
            J_new = objective.value(theta_new)
            # the Armijo condition, which is false if J_new overflows to infinity or is NaN
            if J_new <= J + self._SUFFICIENT_DECREASE * alpha * slope:
                return theta_new
            alpha /= 2
        return theta  # no step was good enough, so stay put
