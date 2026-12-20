"""Cross-validation: splitting a dataset into folds, and scoring a model on them."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.random import Generator

from ..supervised_learning.base import SupervisedModel
from .base import Split, Splitter
from .splitting import StratifiedSplit


@dataclass
class CrossValidationResult:
    """Errors from cross-validation, as returned by :func:`cross_validation_error`.

    Attributes
    ----------
    fold_errors : ndarray of shape (n_folds,)
        Average loss on each split's validation set, in the order the splits were given.
    error : float
        The cross-validation error: the mean of ``fold_errors``.
    """

    fold_errors: np.ndarray
    error: float


def cross_validation_error(
    model: SupervisedModel,
    X: np.ndarray,
    y: np.ndarray,
    splits: list[Split],
    loss: Callable[[np.ndarray, np.ndarray], float],
) -> CrossValidationResult:
    """Cross-validation error of a model, averaged over a list of splits.

    Fits on each split's training set and scores on its validation set; test sets are
    not used. ``model`` is left fitted to the last split's training set, so refit it
    before use. See the cross-validation note.

    Parameters
    ----------
    model : SupervisedModel
    X : ndarray of shape (n_examples, n_features)
        The whole dataset the splits index into.
    y : ndarray of shape (n_examples,)
    splits : list of Split
        E.g. from :meth:`KFoldSplit.split`. Pass the same splits to compare settings.
    loss : callable
        ``loss(y, y_hat)`` returning the average loss, e.g.
        :func:`~noblackbox.model_evaluation.metrics.mean_squared_error`. ``y_hat``
        comes from ``model.predict``.

    Returns
    -------
    CrossValidationResult

    Raises
    ------
    ValueError
        If ``splits`` is empty or a split has no validation set.
    """
    if not splits:
        raise ValueError("splits must contain at least one split")

    fold_errors = []
    for v, split in enumerate(splits):
        data = split.apply(X, y)
        if len(data.y_val) == 0:
            raise ValueError(f"every split needs a validation set, but splits[{v}] has none")

        # Train on the other folds, then score on the held-out fold
        model.fit(data.X_train, data.y_train)
        y_hat = model.predict(data.X_val)
        fold_errors.append(loss(data.y_val, y_hat))

    return CrossValidationResult(
        fold_errors=np.array(fold_errors), error=float(np.mean(fold_errors))
    )


class KFoldSplit(Splitter):
    """Split a dataset into folds for k-fold cross-validation.

    :meth:`split` returns one split per fold, with that fold as the validation set and
    the same test set in each. Each call shuffles again, so reuse one result to compare
    settings. ``self.val_fraction`` is set to ``(1 - test_fraction) / n_folds``.

    Parameters
    ----------
    test_fraction : float
        In (0, 1).
    n_folds : int
        At least 2.
    rng : numpy.random.Generator or None, default None

    Raises
    ------
    ValueError
        If ``n_folds < 2`` or ``test_fraction`` is out of range. From :meth:`split`, if
        fewer than ``n_folds`` examples are left after the test set.
    """

    def __init__(self, test_fraction: float, n_folds: int, rng: Generator | None = None) -> None:
        if n_folds < 2:
            raise ValueError(f"n_folds must be at least 2, got {n_folds}")
        super().__init__(
            test_fraction=test_fraction, val_fraction=(1 - test_fraction) / n_folds, rng=rng
        )
        self.n_folds = n_folds

    def _split(
        self,
        n_examples: int,
        n_train: int,
        n_val: int,
        n_test: int,
        y: np.ndarray | None,
        times: np.ndarray | None,
        groups: np.ndarray | None,
    ) -> list[Split]:
        # Shuffle once, so the folds do not overlap and the test set is the same every round
        indices = self.rng.permutation(n_examples)
        test = indices[:n_test]
        fold_indices = indices[n_test:]

        if len(fold_indices) < self.n_folds:
            raise ValueError(
                f"need at least one example per fold: {len(fold_indices)} examples are left "
                f"after the test set, for n_folds={self.n_folds}"
            )

        # Fold sizes differ by at most 1 when the examples do not divide evenly
        folds = np.array_split(fold_indices, self.n_folds)

        return _make_splits(folds, test)


class StratifiedKFoldSplit(KFoldSplit):
    """Split a dataset into folds for k-fold cross-validation, keeping the class proportions.

    Like :class:`KFoldSplit`, but :meth:`split` needs the class labels ``y``. Every
    class must have at least ``n_folds`` examples left after the test set. The indices
    in each set are grouped by class, not shuffled.

    Parameters
    ----------
    test_fraction : float
        In (0, 1).
    n_folds : int
        At least 2.
    rng : numpy.random.Generator or None, default None

    Raises
    ------
    ValueError
        If ``n_folds < 2`` or ``test_fraction`` is out of range. From :meth:`split`, if
        ``y`` is None or a class has too few examples for the folds.
    """

    def _split(
        self,
        n_examples: int,
        n_train: int,
        n_val: int,
        n_test: int,
        y: np.ndarray | None,
        times: np.ndarray | None,
        groups: np.ndarray | None,
    ) -> list[Split]:
        if y is None:
            raise ValueError("StratifiedKFoldSplit needs the class labels y, got None")

        classes = np.unique_counts(y)
        test_allocated = StratifiedSplit._allocate(classes.counts, n_test)

        # Every fold needs at least one example of every class
        left_for_folds = classes.counts - test_allocated
        if np.any(left_for_folds < self.n_folds):
            k = int(np.argmin(left_for_folds))
            raise ValueError(
                f"class {classes.values[k].item()!r} has {left_for_folds[k]} examples left after"
                f" the test set, fewer than n_folds={self.n_folds}"
            )

        # Sort each class's rows into the test set and the rest
        test_blocks: list[np.ndarray] = []
        fold_blocks: list[np.ndarray] = []
        for k, c in enumerate(classes.values):
            shuffled = self.rng.permutation(np.flatnonzero(y == c))
            test_blocks.append(shuffled[: test_allocated[k]])
            fold_blocks.append(shuffled[test_allocated[k] :])

        test = np.concatenate(test_blocks)

        # The rest are in class order. Dealing them out like cards spreads every class,
        # and the fold sizes, as evenly as possible
        rows = np.concatenate(fold_blocks)
        folds = [rows[v :: self.n_folds] for v in range(self.n_folds)]

        return _make_splits(folds, test)


def _make_splits(folds: list[np.ndarray], test: np.ndarray) -> list[Split]:
    """Make one split per fold, with that fold as the validation set and the rest as training."""
    splits = []
    for v, val in enumerate(folds):
        train = np.concatenate(folds[:v] + folds[v + 1 :])
        splits.append(Split(train=train, val=val, test=test))
    return splits
