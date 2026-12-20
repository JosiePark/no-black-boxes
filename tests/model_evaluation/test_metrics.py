"""Tests for ``noblackbox.model_evaluation.metrics``."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest

from noblackbox.model_evaluation.base import Split
from noblackbox.model_evaluation.cross_validation import cross_validation_error
from noblackbox.model_evaluation.metrics import error_rate, mean_squared_error
from noblackbox.supervised_learning.base import SupervisedModel

Metric = Callable[[np.ndarray, np.ndarray], float]

# The expected values are exact up to round-off in a sum of a few terms.
RTOL = 1e-12

both_metrics = pytest.mark.parametrize("metric", [mean_squared_error, error_rate])


class _FirstTargetModel(SupervisedModel):
    """Predicts the first training target for every example."""

    def _fit(self, X: np.ndarray, y: np.ndarray) -> None:
        self.target_ = y[0]

    def _predict(self, X: np.ndarray) -> np.ndarray:
        return np.full(X.shape[0], self.target_)


def test_mean_squared_error_matches_hand_computed_value() -> None:
    """Residuals -1, 2 and 3 give (1 + 4 + 9) / 3 = 14/3."""
    y = np.array([1.0, 2.0, 3.0])
    y_hat = np.array([2.0, 0.0, 0.0])

    result = mean_squared_error(y, y_hat)

    np.testing.assert_allclose(result, 14 / 3, rtol=RTOL)


def test_mean_squared_error_of_constant_prediction_is_bias_squared_plus_variance() -> None:
    """Predicting c for every example gives (mean(y) - c)^2 + var(y)."""
    y = np.random.default_rng(42).normal(size=30)

    result = mean_squared_error(y, np.full(30, 1.5))

    np.testing.assert_allclose(result, (y.mean() - 1.5) ** 2 + y.var(), rtol=RTOL)


@pytest.mark.parametrize(
    ("y", "y_hat", "expected"),
    [
        ([0, 1, 1, 0], [0, 1, 0, 0], 1 / 4),
        ([0, 0, 1, 1, 1], [1, 0, 0, 1, 0], 3 / 5),
        ([-1, 1, 1], [1, 1, -1], 2 / 3),
        # Wrong by 5, 3 and 2, but each wrong prediction counts as 1 however far off it is.
        ([2, 5, 7, 7], [7, 2, 5, 7], 3 / 4),
    ],
    ids=["one-wrong", "both-kinds-of-mistake", "minus-one-and-one", "three-classes"],
)
def test_error_rate_matches_hand_counted_fraction(
    y: list[int], y_hat: list[int], expected: float
) -> None:
    result = error_rate(np.array(y), np.array(y_hat))

    np.testing.assert_allclose(result, expected, rtol=RTOL)


def test_error_rate_is_one_when_every_prediction_is_wrong() -> None:
    result = error_rate(np.array([0, 1, 2]), np.array([1, 2, 0]))

    np.testing.assert_allclose(result, 1.0, rtol=RTOL)


@both_metrics
def test_perfect_predictions_give_zero(metric: Metric) -> None:
    y = np.array([3.0, -1.0, 2.0])

    result = metric(y, y.copy())

    # Every term is exactly 0, so there is no round-off to allow for.
    np.testing.assert_allclose(result, 0.0, atol=0.0)


@pytest.mark.parametrize(
    ("metric", "expected"), [(mean_squared_error, 9.0), (error_rate, 1.0)], ids=["mse", "error"]
)
def test_single_example_gives_its_own_loss(metric: Metric, expected: float) -> None:
    result = metric(np.array([5.0]), np.array([2.0]))

    np.testing.assert_allclose(result, expected, rtol=RTOL)


@both_metrics
@pytest.mark.parametrize("dtype", [int, float])
def test_returns_python_float(metric: Metric, dtype: type) -> None:
    """``type`` rather than ``isinstance``, because ``np.float64`` is a subclass of float."""
    result = metric(np.array([0, 1, 1], dtype=dtype), np.array([0, 1, 0], dtype=dtype))

    assert type(result) is float


@both_metrics
def test_does_not_modify_inputs(metric: Metric) -> None:
    y, y_hat = np.array([1.0, 2.0, 3.0]), np.array([1.0, 0.0, 5.0])
    y_copy, y_hat_copy = y.copy(), y_hat.copy()

    metric(y_copy, y_hat_copy)

    np.testing.assert_array_equal(y_copy, y)
    np.testing.assert_array_equal(y_hat_copy, y_hat)


@both_metrics
@pytest.mark.parametrize("shape", [(), (3, 1), (1, 3)], ids=["0d", "column", "row"])
def test_y_not_1d_raises(metric: Metric, shape: tuple[int, ...]) -> None:
    """``y_hat`` has the same shape, so only the number of dimensions is wrong."""
    with pytest.raises(ValueError, match=f"y is expected to be 1-D.*got a {len(shape)}-D"):
        metric(np.ones(shape), np.ones(shape))


@both_metrics
@pytest.mark.parametrize(
    ("y_hat_shape", "shown"),
    [((4,), r"\(4,\)"), ((3, 1), r"\(3, 1\)"), ((1,), r"\(1,\)"), ((0,), r"\(0,\)")],
    ids=["too-long", "column", "length-one", "empty"],
)
def test_y_hat_of_different_shape_raises(
    metric: Metric, y_hat_shape: tuple[int, ...], shown: str
) -> None:
    """NumPy would broadcast the column and length-one cases to a wrong answer."""
    with pytest.raises(ValueError, match=rf"same shape as y: expected \(3,\), got {shown}"):
        metric(np.ones(3), np.ones(y_hat_shape))


@both_metrics
def test_no_examples_raises(metric: Metric) -> None:
    with pytest.raises(ValueError, match="y has no examples"):
        metric(np.array([]), np.array([]))


@pytest.mark.parametrize(
    ("metric", "expected_fold_errors", "expected_error"),
    [(mean_squared_error, [8 / 3, 1 / 2], 19 / 12), (error_rate, [2 / 3, 1 / 2], 7 / 12)],
    ids=["mse", "error-rate"],
)
def test_works_as_loss_in_cross_validation_error(
    metric: Metric, expected_fold_errors: list[float], expected_error: float
) -> None:
    """The folds have targets (1, 3, 3) and (1, 2), and every prediction is 1.

    The squared errors are (0, 4, 4) and (0, 1), and the zero-one losses (0, 1, 1) and (0, 1).
    """
    X = np.arange(6.0).reshape(6, 1)
    y = np.array([1, 3, 3, 1, 2, 100])
    fold_1, fold_2, test = np.array([0, 1, 2]), np.array([3, 4]), np.array([5])
    splits = [Split(fold_2, fold_1, test), Split(fold_1, fold_2, test)]

    result = cross_validation_error(_FirstTargetModel(), X, y, splits, metric)

    np.testing.assert_allclose(result.fold_errors, expected_fold_errors, rtol=RTOL)
    np.testing.assert_allclose(result.error, expected_error, rtol=RTOL)
