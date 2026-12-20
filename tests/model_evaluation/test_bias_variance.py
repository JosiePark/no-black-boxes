"""Tests for the bias-variance split in ``noblackbox.model_evaluation.bias_variance``."""

from __future__ import annotations

import numpy as np
import pytest

from noblackbox.model_evaluation.bias_variance import BiasVariance, bias_variance

# Exact closed-form calculations, so only floating-point rounding is allowed for.
RTOL = 1e-10


@pytest.mark.parametrize(
    ("predictions", "truth", "expected_bias_squared", "expected_variance"),
    [
        # Average fit 300: bias² = (300 - 350)², variance = (20² + 0² + 20²) / 3
        ([[280.0], [300.0], [320.0]], [350.0], 2500.0, 800 / 3),
        # Average fit [300, 110]: bias² = (50² + 10²) / 2,
        # variance = (800/3 + (20² + 10² + 30²) / 3) / 2
        ([[280.0, 90.0], [300.0, 100.0], [320.0, 140.0]], [350.0, 100.0], 1300.0, 1100 / 3),
        # One fit is its own average, so it has no spread: bias² = (2² + 4²) / 2
        ([[3.0, 6.0]], [1.0, 2.0], 10.0, 0.0),
    ],
    ids=["one_input", "two_inputs", "one_fit"],
)
def test_matches_hand_worked_values(
    predictions: list[list[float]],
    truth: list[float],
    expected_bias_squared: float,
    expected_variance: float,
) -> None:
    result = bias_variance(np.array(predictions), np.array(truth))

    np.testing.assert_allclose(result.bias_squared, expected_bias_squared, rtol=RTOL)
    np.testing.assert_allclose(result.variance, expected_variance, rtol=RTOL)


def test_identical_correct_fits_have_no_bias_or_variance() -> None:
    truth = np.array([1.0, -2.0, 5.0])

    result = bias_variance(np.tile(truth, (4, 1)), truth)

    # atol because rtol has no effect when the expected value is 0
    np.testing.assert_allclose([result.bias_squared, result.variance], 0.0, atol=1e-12)


def test_bias_squared_and_variance_sum_to_mean_squared_gap() -> None:
    rng = np.random.default_rng(0)
    predictions = rng.normal(loc=1.0, size=(20, 7))
    truth = rng.normal(size=7)

    result = bias_variance(predictions, truth)

    mean_squared_gap = np.mean((predictions - truth) ** 2)
    np.testing.assert_allclose(result.bias_squared + result.variance, mean_squared_gap, rtol=RTOL)


def test_returns_dataclass_of_floats() -> None:
    result = bias_variance(np.array([[1, 2], [3, 4]]), np.array([1, 2]))

    assert isinstance(result, BiasVariance)
    # Exact type, because np.float64 is a subclass of float
    assert type(result.bias_squared) is float
    assert type(result.variance) is float


def test_inputs_are_not_modified() -> None:
    predictions = np.array([[280.0, 90.0], [300.0, 100.0]])
    truth = np.array([350.0, 100.0])
    predictions_before, truth_before = predictions.copy(), truth.copy()

    bias_variance(predictions, truth)

    np.testing.assert_array_equal(predictions, predictions_before)
    np.testing.assert_array_equal(truth, truth_before)


@pytest.mark.parametrize(
    "shape", [(3,), (2, 3, 1), (0, 3), (2, 0)], ids=["1d", "3d", "no_fits", "no_examples"]
)
def test_predictions_not_2d_or_empty_raises(shape: tuple[int, ...]) -> None:
    with pytest.raises(ValueError, match="predictions must be non-empty with shape"):
        bias_variance(np.zeros(shape), np.zeros(3))


@pytest.mark.parametrize(
    "shape", [(2,), (1,), (3, 1), ()], ids=["one_per_fit", "broadcastable", "column", "scalar"]
)
def test_truth_without_one_value_per_input_raises(shape: tuple[int, ...]) -> None:
    """Some of these shapes would broadcast silently if they were not checked."""
    with pytest.raises(ValueError, match=r"truth must have shape \(3,\)"):
        bias_variance(np.zeros((2, 3)), np.zeros(shape))
