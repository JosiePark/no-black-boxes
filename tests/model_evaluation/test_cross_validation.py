"""Tests for ``noblackbox.model_evaluation.cross_validation``."""

from __future__ import annotations

import numpy as np
import pytest

from noblackbox.model_evaluation.base import Split
from noblackbox.model_evaluation.cross_validation import (
    CrossValidationResult,
    KFoldSplit,
    StratifiedKFoldSplit,
    cross_validation_error,
)
from noblackbox.optimisation.gradient_descent import BatchGradientDescent
from noblackbox.supervised_learning.base import SupervisedModel
from noblackbox.supervised_learning.linear_regression import LinearRegression
from noblackbox.supervised_learning.logistic_regression import LogisticRegression

# (n_examples, test_fraction, n_folds), reused by the checks that hold for every dataset size
CONFIGS = [(20, 0.2, 4), (13, 0.25, 4), (10, 0.2, 2), (10, 0.2, 8)]
CONFIG_IDS = ["even", "uneven", "two-folds", "leave-one-out"]


def _make_data(n_examples: int, n_features: int = 3) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(42)
    X = rng.normal(size=(n_examples, n_features))
    y = rng.normal(size=n_examples)
    return X, y


def _assert_same_splits(actual: list[Split], expected: list[Split]) -> None:
    """Check that two lists of splits hold the same indices in the same order."""
    assert len(actual) == len(expected)
    for a, e in zip(actual, expected, strict=True):
        np.testing.assert_array_equal(a.train, e.train)
        np.testing.assert_array_equal(a.val, e.val)
        np.testing.assert_array_equal(a.test, e.test)


class TestKFoldSplit:
    @pytest.mark.parametrize("n_folds", [2, 3, 5])
    def test_returns_list_of_one_split_per_fold(self, n_folds: int) -> None:
        X, _ = _make_data(20)

        splits = KFoldSplit(0.2, n_folds, rng=np.random.default_rng(0)).split(X)

        assert isinstance(splits, list)
        assert len(splits) == n_folds
        assert all(isinstance(split, Split) for split in splits)

    @pytest.mark.parametrize(
        ("n_examples", "test_fraction", "n_folds", "n_test", "fold_sizes"),
        [
            (20, 0.2, 4, 4, [4, 4, 4, 4]),
            (10, 0.2, 2, 2, [4, 4]),
            (10, 0.2, 3, 2, [3, 3, 2]),
            # 3.25 rounds to 3 test examples. The parent's n_val is round(2.4375) = 2, so
            # this also checks that the sizes come from dividing up the 10 examples left.
            (13, 0.25, 4, 3, [3, 3, 2, 2]),
        ],
        ids=["even", "two-folds", "one-smaller-fold", "two-larger-folds"],
    )
    def test_sets_have_hand_computed_sizes(
        self,
        n_examples: int,
        test_fraction: float,
        n_folds: int,
        n_test: int,
        fold_sizes: list[int],
    ) -> None:
        """Fold sizes differ by at most 1, larger first; the other folds are for training."""
        X, _ = _make_data(n_examples)

        splits = KFoldSplit(test_fraction, n_folds, rng=np.random.default_rng(0)).split(X)

        n_left = n_examples - n_test
        assert [len(split.val) for split in splits] == fold_sizes
        assert [len(split.train) for split in splits] == [n_left - size for size in fold_sizes]
        assert [len(split.test) for split in splits] == [n_test] * n_folds

    @pytest.mark.parametrize(("n_examples", "test_fraction", "n_folds"), CONFIGS, ids=CONFIG_IDS)
    def test_each_non_test_example_is_validated_exactly_once(
        self, n_examples: int, test_fraction: float, n_folds: int
    ) -> None:
        X, _ = _make_data(n_examples)

        splits = KFoldSplit(test_fraction, n_folds, rng=np.random.default_rng(0)).split(X)

        validated = np.concatenate([split.val for split in splits])
        not_test = np.setdiff1d(np.arange(n_examples), splits[0].test)
        np.testing.assert_array_equal(np.sort(validated), not_test)

    @pytest.mark.parametrize(("n_examples", "test_fraction", "n_folds"), CONFIGS, ids=CONFIG_IDS)
    def test_sets_are_disjoint_and_cover_every_index_once_in_every_split(
        self, n_examples: int, test_fraction: float, n_folds: int
    ) -> None:
        X, _ = _make_data(n_examples)

        splits = KFoldSplit(test_fraction, n_folds, rng=np.random.default_rng(0)).split(X)

        for split in splits:
            all_indices = np.concatenate([split.train, split.val, split.test])
            np.testing.assert_array_equal(np.sort(all_indices), np.arange(n_examples))

    def test_test_set_is_the_same_in_every_split(self) -> None:
        X, _ = _make_data(30)

        splits = KFoldSplit(0.2, 4, rng=np.random.default_rng(0)).split(X)

        for split in splits[1:]:
            np.testing.assert_array_equal(split.test, splits[0].test)

    def test_indices_are_integers(self) -> None:
        X, _ = _make_data(20)

        splits = KFoldSplit(0.2, 4, rng=np.random.default_rng(0)).split(X)

        for split in splits:
            for indices in (split.train, split.val, split.test):
                assert np.issubdtype(indices.dtype, np.integer)

    def test_sets_are_shuffled_not_sorted(self) -> None:
        """With 10 or more indices per set, a sorted set has negligible probability."""
        X, _ = _make_data(60)

        splits = KFoldSplit(0.2, 4, rng=np.random.default_rng(0)).split(X)

        for split in splits:
            for indices in (split.train, split.val, split.test):
                assert not np.array_equal(indices, np.sort(indices))

    def test_same_seed_gives_same_splits(self) -> None:
        X, _ = _make_data(30)
        first = KFoldSplit(0.2, 4, rng=np.random.default_rng(7)).split(X)

        second = KFoldSplit(0.2, 4, rng=np.random.default_rng(7)).split(X)

        _assert_same_splits(second, first)

    def test_different_seeds_give_different_splits(self) -> None:
        """With n = 30 the chance two seeds give the same test set is negligible."""
        X, _ = _make_data(30)
        first = KFoldSplit(0.2, 4, rng=np.random.default_rng(0)).split(X)

        second = KFoldSplit(0.2, 4, rng=np.random.default_rng(1)).split(X)

        assert not np.array_equal(np.sort(first[0].test), np.sort(second[0].test))

    def test_each_call_shuffles_again(self) -> None:
        X, _ = _make_data(30)
        splitter = KFoldSplit(0.2, 4, rng=np.random.default_rng(0))
        first = splitter.split(X)

        second = splitter.split(X)

        assert not np.array_equal(np.sort(first[0].test), np.sort(second[0].test))

    def test_rng_defaults_to_a_new_generator(self) -> None:
        first = KFoldSplit(0.2, 4)

        second = KFoldSplit(0.2, 4)

        assert isinstance(first.rng, np.random.Generator)
        assert first.rng is not second.rng

    def test_stores_n_folds_and_derived_val_fraction(self) -> None:
        splitter = KFoldSplit(test_fraction=0.2, n_folds=5)

        assert splitter.n_folds == 5
        # (1 - 0.2) / 5 = 0.16, exact up to round-off.
        np.testing.assert_allclose(splitter.val_fraction, 0.16, rtol=1e-12)

    @pytest.mark.parametrize(
        "ignored",
        [
            {"y": np.repeat([0, 1], 15)},
            {"times": np.arange(30)[::-1]},
            {"groups": np.repeat(np.arange(6), 5)},
        ],
        ids=["y", "times", "groups"],
    )
    def test_y_times_and_groups_are_ignored(self, ignored: dict[str, np.ndarray]) -> None:
        """Passing sorted labels, decreasing times or groups does not change the splits."""
        X, _ = _make_data(30)
        without = KFoldSplit(0.2, 4, rng=np.random.default_rng(7)).split(X)

        with_ignored = KFoldSplit(0.2, 4, rng=np.random.default_rng(7)).split(X, **ignored)

        _assert_same_splits(with_ignored, without)

    def test_does_not_modify_inputs(self) -> None:
        X, y = _make_data(20)
        times, groups = np.arange(20), np.repeat(np.arange(5), 4)
        originals = (X, y, times, groups)
        copies = tuple(array.copy() for array in originals)

        KFoldSplit(0.2, 4, rng=np.random.default_rng(0)).split(*copies)

        for copy, original in zip(copies, originals, strict=True):
            np.testing.assert_array_equal(copy, original)

    def test_as_many_folds_as_examples_left_gives_leave_one_out(self) -> None:
        """n = 10 leaves 8 examples after the test set, so 8 folds hold one example each."""
        X, _ = _make_data(10)

        splits = KFoldSplit(0.2, 8, rng=np.random.default_rng(0)).split(X)

        assert [len(split.val) for split in splits] == [1] * 8
        assert [len(split.train) for split in splits] == [7] * 8

    def test_one_more_fold_than_examples_left_raises(self) -> None:
        """One fold past the leave-one-out boundary: 8 examples cannot fill 9 folds."""
        X, _ = _make_data(10)
        splitter = KFoldSplit(0.2, 9, rng=np.random.default_rng(0))

        with pytest.raises(ValueError, match="at least one example per fold: 8 .*n_folds=9"):
            splitter.split(X)

    @pytest.mark.parametrize("n_folds", [1, 0, -3])
    def test_fewer_than_two_folds_raises(self, n_folds: int) -> None:
        with pytest.raises(ValueError, match=f"n_folds must be at least 2, got {n_folds}"):
            KFoldSplit(test_fraction=0.2, n_folds=n_folds)

    @pytest.mark.parametrize("test_fraction", [-0.1, 0.0, 1.0, 1.5])
    def test_test_fraction_outside_open_unit_interval_raises(self, test_fraction: float) -> None:
        with pytest.raises(ValueError, match=r"test_fraction must be in \(0, 1\)"):
            KFoldSplit(test_fraction=test_fraction, n_folds=5)

    def test_test_set_rounding_to_zero_raises(self) -> None:
        """0.1 * 4 = 0.4 rounds to 0 test examples."""
        X, _ = _make_data(4)
        splitter = KFoldSplit(0.1, 2, rng=np.random.default_rng(0))

        with pytest.raises(ValueError, match="rounds to 0 test examples"):
            splitter.split(X)


def _make_labels(counts: list[int], seed: int = 3) -> np.ndarray:
    """Class labels 0, 1, ... with the given counts, in a fixed shuffled order."""
    y = np.repeat(np.arange(len(counts)), counts)
    return np.random.default_rng(seed).permutation(y)


# (class counts, test_fraction, n_folds), reused by the checks that hold for every dataset
STRATIFIED_CONFIGS = [
    ([8, 6, 6], 0.25, 4),
    ([7, 5, 3], 0.2, 2),
    ([10, 10], 0.2, 4),
    ([12, 5], 0.3, 3),
]
STRATIFIED_IDS = ["tie", "three-classes", "balanced", "imbalanced"]


class TestStratifiedKFoldSplit:
    @pytest.mark.parametrize("n_folds", [2, 3, 4])
    def test_returns_list_of_one_split_per_fold(self, n_folds: int) -> None:
        y = _make_labels([10, 10])
        X, _ = _make_data(20)

        splits = StratifiedKFoldSplit(0.2, n_folds, rng=np.random.default_rng(0)).split(X, y)

        assert isinstance(splits, list)
        assert len(splits) == n_folds
        assert all(isinstance(split, Split) for split in splits)

    @pytest.mark.parametrize(
        ("counts", "test_fraction", "test_counts"),
        [
            # n_test = 3; ideal shares 1.4, 1.0, 0.6; floors 1, 1, 0; the spare example
            # goes to the largest remainder, 0.6.
            ([7, 5, 3], 0.2, [1, 1, 1]),
            # n_test = 5; ideal shares 2, 1.5, 1.5; floors 2, 1, 1; the remainders tie and
            # the spare example goes to the class that comes first.
            ([8, 6, 6], 0.25, [2, 2, 1]),
            # n_test = round(2.6) = 3; ideal shares 2.31 and 0.69; floors 2 and 0.
            ([10, 3], 0.2, [2, 1]),
            # n_test = 4; ideal shares 2 and 2, already whole.
            ([10, 10], 0.2, [2, 2]),
        ],
        ids=["largest-remainder", "tie-to-first-class", "rounded-n-test", "exact"],
    )
    def test_test_set_has_hand_computed_largest_remainder_share_of_each_class(
        self, counts: list[int], test_fraction: float, test_counts: list[int]
    ) -> None:
        y = _make_labels(counts)
        X, _ = _make_data(len(y))

        splits = StratifiedKFoldSplit(test_fraction, 2, rng=np.random.default_rng(0)).split(X, y)

        test = splits[0].test
        assert len(test) == round(test_fraction * len(y))
        assert np.bincount(y[test], minlength=len(counts)).tolist() == test_counts

    def test_dealing_gives_hand_computed_class_counts_in_each_fold(self) -> None:
        """Counts 8, 6, 6 with 5 test examples (2, 2, 1) leave 6, 4, 5 rows for 4 folds.

        Dealt in class order, class 0 takes positions 0-5 (folds 0, 1, 2, 3, 0, 1), class 1
        positions 6-9 (folds 2, 3, 0, 1) and class 2 positions 10-14 (folds 2, 3, 0, 1, 2).
        So class 2's extra example goes to fold 2, not fold 0.
        """
        y = _make_labels([8, 6, 6])
        X, _ = _make_data(20)

        splits = StratifiedKFoldSplit(0.25, 4, rng=np.random.default_rng(0)).split(X, y)

        counts = [np.bincount(y[split.val], minlength=3).tolist() for split in splits]
        assert counts == [[2, 1, 1], [2, 1, 1], [1, 1, 2], [1, 1, 1]]

    @pytest.mark.parametrize(
        ("counts", "test_fraction", "n_folds"), STRATIFIED_CONFIGS, ids=STRATIFIED_IDS
    )
    def test_fold_sizes_differ_by_at_most_one_with_larger_folds_first(
        self, counts: list[int], test_fraction: float, n_folds: int
    ) -> None:
        y = _make_labels(counts)
        X, _ = _make_data(len(y))

        splits = StratifiedKFoldSplit(test_fraction, n_folds, rng=np.random.default_rng(0)).split(
            X, y
        )

        sizes = [len(split.val) for split in splits]
        assert max(sizes) - min(sizes) <= 1
        assert sizes == sorted(sizes, reverse=True)

    @pytest.mark.parametrize(
        ("counts", "test_fraction", "n_folds"), STRATIFIED_CONFIGS, ids=STRATIFIED_IDS
    )
    def test_each_class_count_differs_by_at_most_one_between_folds(
        self, counts: list[int], test_fraction: float, n_folds: int
    ) -> None:
        """This also checks that every fold has at least one example of every class."""
        y = _make_labels(counts)
        X, _ = _make_data(len(y))

        splits = StratifiedKFoldSplit(test_fraction, n_folds, rng=np.random.default_rng(0)).split(
            X, y
        )

        per_fold = np.array([np.bincount(y[split.val], minlength=len(counts)) for split in splits])
        assert np.all(per_fold.max(axis=0) - per_fold.min(axis=0) <= 1)
        assert np.all(per_fold >= 1)

    @pytest.mark.parametrize(
        ("counts", "test_fraction", "n_folds"), STRATIFIED_CONFIGS, ids=STRATIFIED_IDS
    )
    def test_each_non_test_example_is_validated_exactly_once(
        self, counts: list[int], test_fraction: float, n_folds: int
    ) -> None:
        y = _make_labels(counts)
        X, _ = _make_data(len(y))

        splits = StratifiedKFoldSplit(test_fraction, n_folds, rng=np.random.default_rng(0)).split(
            X, y
        )

        validated = np.concatenate([split.val for split in splits])
        not_test = np.setdiff1d(np.arange(len(y)), splits[0].test)
        np.testing.assert_array_equal(np.sort(validated), not_test)

    @pytest.mark.parametrize(
        ("counts", "test_fraction", "n_folds"), STRATIFIED_CONFIGS, ids=STRATIFIED_IDS
    )
    def test_sets_are_disjoint_and_cover_every_index_once_in_every_split(
        self, counts: list[int], test_fraction: float, n_folds: int
    ) -> None:
        y = _make_labels(counts)
        X, _ = _make_data(len(y))

        splits = StratifiedKFoldSplit(test_fraction, n_folds, rng=np.random.default_rng(0)).split(
            X, y
        )

        for split in splits:
            all_indices = np.concatenate([split.train, split.val, split.test])
            np.testing.assert_array_equal(np.sort(all_indices), np.arange(len(y)))

    def test_test_set_is_the_same_in_every_split(self) -> None:
        y = _make_labels([12, 8, 10])
        X, _ = _make_data(30)

        splits = StratifiedKFoldSplit(0.2, 4, rng=np.random.default_rng(0)).split(X, y)

        for split in splits[1:]:
            np.testing.assert_array_equal(split.test, splits[0].test)

    def test_test_set_and_folds_are_in_class_order(self) -> None:
        y = _make_labels([12, 8, 10])
        X, _ = _make_data(30)

        splits = StratifiedKFoldSplit(0.2, 4, rng=np.random.default_rng(0)).split(X, y)

        for indices in [splits[0].test] + [split.val for split in splits]:
            labels = y[indices]
            np.testing.assert_array_equal(labels, np.sort(labels))

    def test_indices_are_integers(self) -> None:
        y = _make_labels([10, 10])
        X, _ = _make_data(20)

        splits = StratifiedKFoldSplit(0.2, 4, rng=np.random.default_rng(0)).split(X, y)

        for split in splits:
            for indices in (split.train, split.val, split.test):
                assert np.issubdtype(indices.dtype, np.integer)

    def test_same_seed_gives_same_splits(self) -> None:
        y = _make_labels([12, 8, 10])
        X, _ = _make_data(30)
        first = StratifiedKFoldSplit(0.2, 4, rng=np.random.default_rng(7)).split(X, y)

        second = StratifiedKFoldSplit(0.2, 4, rng=np.random.default_rng(7)).split(X, y)

        _assert_same_splits(second, first)

    def test_different_seeds_give_different_splits(self) -> None:
        """With 30 examples, the chance two seeds give the same test set is negligible."""
        y = _make_labels([12, 8, 10])
        X, _ = _make_data(30)
        first = StratifiedKFoldSplit(0.2, 4, rng=np.random.default_rng(0)).split(X, y)

        second = StratifiedKFoldSplit(0.2, 4, rng=np.random.default_rng(1)).split(X, y)

        assert not np.array_equal(np.sort(first[0].test), np.sort(second[0].test))

    def test_string_labels_are_classes_in_sorted_order(self) -> None:
        """Same counts and seed as integer labels 0, 1, 2, so the splits are the same.

        Sorted, "bird" < "cat" < "dog" take the roles of 0, 1 and 2.
        """
        y_int = _make_labels([8, 6, 6])
        y_str = np.array(["bird", "cat", "dog"])[y_int]
        X, _ = _make_data(20)
        expected = StratifiedKFoldSplit(0.25, 4, rng=np.random.default_rng(0)).split(X, y_int)

        splits = StratifiedKFoldSplit(0.25, 4, rng=np.random.default_rng(0)).split(X, y_str)

        _assert_same_splits(splits, expected)

    @pytest.mark.parametrize(
        "ignored",
        [{"times": np.arange(30)[::-1]}, {"groups": np.repeat(np.arange(6), 5)}],
        ids=["times", "groups"],
    )
    def test_times_and_groups_are_ignored(self, ignored: dict[str, np.ndarray]) -> None:
        y = _make_labels([12, 8, 10])
        X, _ = _make_data(30)
        without = StratifiedKFoldSplit(0.2, 4, rng=np.random.default_rng(7)).split(X, y)

        with_ignored = StratifiedKFoldSplit(0.2, 4, rng=np.random.default_rng(7)).split(
            X, y, **ignored
        )

        _assert_same_splits(with_ignored, without)

    def test_does_not_modify_inputs(self) -> None:
        X, _ = _make_data(20)
        y = _make_labels([10, 10])
        times, groups = np.arange(20), np.repeat(np.arange(5), 4)
        originals = (X, y, times, groups)
        copies = tuple(array.copy() for array in originals)

        StratifiedKFoldSplit(0.2, 4, rng=np.random.default_rng(0)).split(*copies)

        for copy, original in zip(copies, originals, strict=True):
            np.testing.assert_array_equal(copy, original)

    def test_stores_n_folds_and_derived_val_fraction(self) -> None:
        splitter = StratifiedKFoldSplit(test_fraction=0.2, n_folds=5)

        assert splitter.n_folds == 5
        # (1 - 0.2) / 5 = 0.16, exact up to round-off.
        np.testing.assert_allclose(splitter.val_fraction, 0.16, rtol=1e-12)

    def test_rng_defaults_to_a_new_generator(self) -> None:
        first = StratifiedKFoldSplit(0.2, 4)

        second = StratifiedKFoldSplit(0.2, 4)

        assert isinstance(first.rng, np.random.Generator)
        assert first.rng is not second.rng

    @pytest.mark.parametrize("n_folds", [1, 0, -3])
    def test_fewer_than_two_folds_raises(self, n_folds: int) -> None:
        with pytest.raises(ValueError, match=f"n_folds must be at least 2, got {n_folds}"):
            StratifiedKFoldSplit(test_fraction=0.2, n_folds=n_folds)

    @pytest.mark.parametrize("test_fraction", [-0.1, 0.0, 1.0, 1.5])
    def test_test_fraction_outside_open_unit_interval_raises(self, test_fraction: float) -> None:
        with pytest.raises(ValueError, match=r"test_fraction must be in \(0, 1\)"):
            StratifiedKFoldSplit(test_fraction=test_fraction, n_folds=5)

    def test_test_set_rounding_to_zero_raises(self) -> None:
        """0.1 * 4 = 0.4 rounds to 0 test examples."""
        X, _ = _make_data(4)
        splitter = StratifiedKFoldSplit(0.1, 2, rng=np.random.default_rng(0))

        with pytest.raises(ValueError, match="rounds to 0 test examples"):
            splitter.split(X, np.array([0, 0, 1, 1]))

    def test_y_none_raises(self) -> None:
        X, _ = _make_data(20)
        splitter = StratifiedKFoldSplit(0.2, 4, rng=np.random.default_rng(0))

        with pytest.raises(ValueError, match="needs the class labels y, got None"):
            splitter.split(X)

    def test_class_with_exactly_n_folds_left_after_test_share_is_allowed(self) -> None:
        """Counts 10 and 3 give test shares 2 and 1, leaving class 1 with 2 rows for 2 folds."""
        y = _make_labels([10, 3])
        X, _ = _make_data(13)

        splits = StratifiedKFoldSplit(0.2, 2, rng=np.random.default_rng(0)).split(X, y)

        assert [np.sum(y[split.val] == 1) for split in splits] == [1, 1]

    def test_class_with_fewer_than_n_folds_left_after_test_share_raises(self) -> None:
        """Class 1 has 3 rows, enough for 3 folds, but only 2 are left after its test share."""
        y = _make_labels([10, 3])
        X, _ = _make_data(13)
        splitter = StratifiedKFoldSplit(0.2, 3, rng=np.random.default_rng(0))

        with pytest.raises(
            ValueError, match="class 1 has 2 examples left after the test set, fewer than n_folds=3"
        ):
            splitter.split(X, y)

    def test_string_label_is_named_in_the_error(self) -> None:
        y = np.array(["cat", "dog"])[_make_labels([10, 3])]
        X, _ = _make_data(13)
        splitter = StratifiedKFoldSplit(0.2, 3, rng=np.random.default_rng(0))

        with pytest.raises(ValueError, match="class 'dog' has 2 examples left"):
            splitter.split(X, y)

    def test_continuous_targets_raise(self) -> None:
        """Every value of a normal sample appears once, so every class is too small."""
        X, y = _make_data(20)
        splitter = StratifiedKFoldSplit(0.2, 4, rng=np.random.default_rng(0))

        with pytest.raises(ValueError, match="examples left after the test set, fewer than"):
            splitter.split(X, y)

    def test_nan_labels_raise(self) -> None:
        """Each NaN is counted as a class of its own with one example."""
        y = _make_labels([10, 10]).astype(float)
        y[[0, 1]] = np.nan
        X, _ = _make_data(20)
        splitter = StratifiedKFoldSplit(0.2, 2, rng=np.random.default_rng(0))

        with pytest.raises(ValueError, match="class nan has [01] examples left after the test"):
            splitter.split(X, y)


class _MeanModel(SupervisedModel):
    """Predicts the mean training target, and records the data passed to it."""

    def __init__(self) -> None:
        self.fit_calls: list[tuple[np.ndarray, np.ndarray]] = []
        self.predict_calls: list[np.ndarray] = []

    def _fit(self, X: np.ndarray, y: np.ndarray) -> None:
        self.fit_calls.append((X.copy(), y.copy()))
        self.mean_ = float(np.mean(y))

    def _predict(self, X: np.ndarray) -> np.ndarray:
        self.predict_calls.append(X.copy())
        return np.full(X.shape[0], self.mean_)


def _mse(y: np.ndarray, y_hat: np.ndarray) -> float:
    return float(np.mean((y - y_hat) ** 2))


def _error_rate(y: np.ndarray, y_hat: np.ndarray) -> float:
    return float(np.mean(y != y_hat))


def _make_unequal_folds() -> tuple[np.ndarray, np.ndarray, list[Split]]:
    """Six examples: folds {4, 0, 2} and {1, 3}, and row 5 as the test set.

    The fold targets are (0, 3, 3), with mean 2, and (4, 6), with mean 5.
    """
    X = np.arange(12.0).reshape(6, 2)
    y = np.array([3.0, 4.0, 3.0, 6.0, 0.0, 100.0])
    fold_1, fold_2, test = np.array([4, 0, 2]), np.array([1, 3]), np.array([5])
    splits = [
        Split(train=fold_2, val=fold_1, test=test),
        Split(train=fold_1, val=fold_2, test=test),
    ]
    return X, y, splits


def test_unequal_folds_give_hand_computed_errors_and_their_plain_average() -> None:
    """Each fold is predicted by the other fold's mean.

    Fold 1: (25 + 4 + 4) / 3 = 11. Fold 2: (4 + 16) / 2 = 10. The plain average is 10.5,
    whereas the average over the five examples would be 53 / 5 = 10.6.
    """
    X, y, splits = _make_unequal_folds()

    result = cross_validation_error(_MeanModel(), X, y, splits, _mse)

    np.testing.assert_allclose(result.fold_errors, [11.0, 10.0], rtol=1e-12)
    np.testing.assert_allclose(result.error, 10.5, rtol=1e-12)


def test_fold_errors_follow_the_order_of_the_splits() -> None:
    X, y, splits = _make_unequal_folds()

    result = cross_validation_error(_MeanModel(), X, y, splits[::-1], _mse)

    np.testing.assert_allclose(result.fold_errors, [10.0, 11.0], rtol=1e-12)


def test_matches_least_squares_fitted_and_scored_by_hand_on_each_fold() -> None:
    X, y = _make_data(23)
    splits = KFoldSplit(0.2, 4, rng=np.random.default_rng(0)).split(X)
    X_bias = np.column_stack([X, np.ones(23)])
    expected = []
    for split in splits:
        theta = np.linalg.lstsq(X_bias[split.train], y[split.train], rcond=None)[0]
        expected.append(np.mean((y[split.val] - X_bias[split.val] @ theta) ** 2))

    result = cross_validation_error(LinearRegression(), X, y, splits, _mse)

    # Both are closed-form solutions of a well-conditioned problem, equal up to round-off.
    np.testing.assert_allclose(result.fold_errors, expected, rtol=1e-10)
    np.testing.assert_allclose(result.error, sum(expected) / 4, rtol=1e-10)


def test_leave_one_out_matches_the_closed_form_for_least_squares() -> None:
    """Leaving out example i gives the residual e_i / (1 - h_ii), from one fit to all the rows.

    Here h_ii is the i-th diagonal entry of H = X (X^T X)^{-1} X^T, with a bias column in X.
    """
    X, y = _make_data(15)
    splits = KFoldSplit(0.2, 12, rng=np.random.default_rng(0)).split(X)
    rows = np.concatenate([split.val for split in splits])
    X_bias = np.column_stack([X[rows], np.ones(12)])
    H = X_bias @ np.linalg.solve(X_bias.T @ X_bias, X_bias.T)
    residuals = y[rows] - H @ y[rows]
    expected = (residuals / (1 - np.diag(H))) ** 2

    result = cross_validation_error(LinearRegression(), X, y, splits, _mse)

    # Exact identity on a well-conditioned problem, so only round-off separates the two.
    np.testing.assert_allclose(result.fold_errors, expected, rtol=1e-8)


def test_exactly_linear_data_gives_zero_error() -> None:
    X, _ = _make_data(20)
    y = X @ np.array([2.0, -1.0, 0.5]) + 1.0
    splits = KFoldSplit(0.2, 4, rng=np.random.default_rng(0)).split(X)

    result = cross_validation_error(LinearRegression(), X, y, splits, _mse)

    # Residuals are round-off (about 1e-15), so their squares are far below 1e-20.
    np.testing.assert_allclose(result.fold_errors, 0.0, atol=1e-20)
    np.testing.assert_allclose(result.error, 0.0, atol=1e-20)


def test_logistic_regression_is_scored_by_error_rate_on_predicted_classes() -> None:
    """Fold 1 has x = -4, 4 with classes 0, 1; fold 2 has x = -3, -1, 1, 3 with 0, 0, 0, 1.

    Trained on fold 2, the boundary is between 1 and 3, so fold 1 has no errors. Trained on
    fold 1, the boundary is 0 by symmetry, so only x = 1 is wrong: an error rate of 1/4.
    """
    X = np.array([[-4.0], [4.0], [-3.0], [-1.0], [1.0], [3.0], [0.0]])
    y = np.array([0, 1, 0, 0, 0, 1, 1])
    fold_1, fold_2, test = np.array([0, 1]), np.array([2, 3, 4, 5]), np.array([6])
    splits = [Split(fold_2, fold_1, test), Split(fold_1, fold_2, test)]
    # The data is separable, so there is no minimum to converge to. 500 steps are ample to
    # put the boundary between the classes, which is all the predicted classes depend on.
    model = LogisticRegression(BatchGradientDescent(learning_rate=0.5, n_iter=500))

    result = cross_validation_error(model, X, y, splits, _error_rate)

    np.testing.assert_allclose(result.fold_errors, [0.0, 0.25], rtol=1e-12)
    np.testing.assert_allclose(result.error, 0.125, rtol=1e-12)


def test_corrupting_the_test_set_does_not_change_the_result() -> None:
    """NaN in any test row would spread to the errors if it were used anywhere."""
    X, y = _make_data(20)
    splits = KFoldSplit(0.2, 4, rng=np.random.default_rng(0)).split(X)
    clean = cross_validation_error(LinearRegression(), X, y, splits, _mse)
    X[splits[0].test] = np.nan
    y[splits[0].test] = np.nan

    corrupted = cross_validation_error(LinearRegression(), X, y, splits, _mse)

    # The same calculation on the same rows, so the results are identical.
    np.testing.assert_array_equal(corrupted.fold_errors, clean.fold_errors)


def test_fits_on_training_rows_and_predicts_validation_rows_once_per_split() -> None:
    X, y, splits = _make_unequal_folds()
    model = _MeanModel()

    cross_validation_error(model, X, y, splits, _mse)

    assert len(model.fit_calls) == len(model.predict_calls) == 2
    for (X_fit, y_fit), X_predict, split in zip(
        model.fit_calls, model.predict_calls, splits, strict=True
    ):
        np.testing.assert_array_equal(X_fit, X[split.train])
        np.testing.assert_array_equal(y_fit, y[split.train])
        np.testing.assert_array_equal(X_predict, X[split.val])


def test_loss_receives_true_targets_then_predictions() -> None:
    X, y, splits = _make_unequal_folds()
    calls = []

    def recording_loss(y: np.ndarray, y_hat: np.ndarray) -> float:
        calls.append((y.copy(), y_hat.copy()))
        return 0.0

    cross_validation_error(_MeanModel(), X, y, splits, recording_loss)

    # Targets of each fold, then the mean of the other fold: 5 for fold 1 and 2 for fold 2.
    expected = [([0.0, 3.0, 3.0], [5.0, 5.0, 5.0]), ([4.0, 6.0], [2.0, 2.0])]
    assert len(calls) == 2
    for (y_val, y_hat), (expected_y, expected_y_hat) in zip(calls, expected, strict=True):
        np.testing.assert_array_equal(y_val, expected_y)
        np.testing.assert_allclose(y_hat, expected_y_hat, rtol=1e-12)


def test_model_is_left_fitted_to_the_last_training_set() -> None:
    X, y = _make_data(20)
    splits = KFoldSplit(0.2, 4, rng=np.random.default_rng(0)).split(X)
    model = LinearRegression()
    last = splits[-1].train
    X_bias = np.column_stack([X[last], np.ones(len(last))])
    theta = np.linalg.lstsq(X_bias, y[last], rcond=None)[0]

    cross_validation_error(model, X, y, splits, _mse)

    # Both are closed-form solutions; atol covers parameters that happen to be near 0.
    np.testing.assert_allclose(np.append(model.w_, model.b_), theta, rtol=1e-10, atol=1e-12)


def test_earlier_fit_is_replaced() -> None:
    """The earlier fit has a different number of features, so it cannot be reused."""
    X, y, splits = _make_unequal_folds()
    model = _MeanModel()
    model.fit(np.ones((3, 5)), np.full(3, 1000.0))

    result = cross_validation_error(model, X, y, splits, _mse)

    np.testing.assert_allclose(result.fold_errors, [11.0, 10.0], rtol=1e-12)


def test_cross_validation_error_does_not_modify_inputs() -> None:
    X, y = _make_data(20)
    splits = KFoldSplit(0.2, 4, rng=np.random.default_rng(0)).split(X)
    X_copy, y_copy = X.copy(), y.copy()

    cross_validation_error(LinearRegression(), X_copy, y_copy, splits, _mse)

    np.testing.assert_array_equal(X_copy, X)
    np.testing.assert_array_equal(y_copy, y)


@pytest.mark.parametrize("n_splits", [1, 2])
def test_result_has_one_error_per_split_and_a_float_average(n_splits: int) -> None:
    X, y, splits = _make_unequal_folds()

    result = cross_validation_error(_MeanModel(), X, y, splits[:n_splits], _mse)

    assert isinstance(result, CrossValidationResult)
    assert isinstance(result.fold_errors, np.ndarray)
    assert result.fold_errors.shape == (n_splits,)
    assert np.issubdtype(result.fold_errors.dtype, np.floating)
    assert isinstance(result.error, float)


def test_empty_list_of_splits_raises() -> None:
    X, y, _ = _make_unequal_folds()

    with pytest.raises(ValueError, match="splits must contain at least one split"):
        cross_validation_error(_MeanModel(), X, y, [], _mse)


def test_split_without_validation_set_raises() -> None:
    """The message names the position of the bad split, here the second one."""
    X, y, splits = _make_unequal_folds()
    no_val = Split(train=np.arange(5), val=np.array([], dtype=int), test=np.array([5]))

    with pytest.raises(ValueError, match=r"needs a validation set, but splits\[1\] has none"):
        cross_validation_error(_MeanModel(), X, y, [splits[0], no_val], _mse)


def test_empty_training_set_raises() -> None:
    X, y, _ = _make_unequal_folds()
    no_train = Split(train=np.array([], dtype=int), val=np.arange(5), test=np.array([5]))

    with pytest.raises(ValueError, match="X must have at least one example"):
        cross_validation_error(_MeanModel(), X, y, [no_train], _mse)


@pytest.mark.parametrize(
    ("X_shape", "y_shape", "message"),
    [
        ((6,), (6,), r"X must be 2-D .*got shape \(6,\)"),
        ((6, 2), (6, 1), r"y must be 1-D .*got shape \(6, 1\)"),
        ((5, 2), (6,), r"X must have one row per example in the split: expected 6 rows"),
        ((6, 2), (7,), r"y must have one entry per example in the split: expected 6"),
    ],
    ids=["1d-X", "2d-y", "X-too-short", "y-too-long"],
)
def test_data_not_matching_the_splits_raises(
    X_shape: tuple[int, ...], y_shape: tuple[int, ...], message: str
) -> None:
    _, _, splits = _make_unequal_folds()

    with pytest.raises(ValueError, match=message):
        cross_validation_error(_MeanModel(), np.ones(X_shape), np.ones(y_shape), splits, _mse)
