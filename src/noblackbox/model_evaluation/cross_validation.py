"""Cross-validation: splitting a dataset into folds, and scoring a model on them."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.random import Generator

from ..supervised_learning.base import SupervisedModel
from .base import Split, Splitter


@dataclass
class CrossValidationResult:
    r"""Errors from cross-validation, as returned by :func:`cross_validation_error`.

    See :func:`cross_validation_error` for the full equations.

    Attributes
    ----------
    fold_errors : ndarray of shape (n_folds,)
        Average loss :math:`\hat{E}_v` on the validation set of each split, in the order
        the splits were given.
    error : float
        Cross-validation error :math:`\hat{E}_{\text{CV}}`: the average of
        ``fold_errors``.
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
    r"""Cross-validation error of a model, averaged over a list of splits.

    For each split :math:`v = 1, \dots, V`, fits the model to the training set, predicts
    the targets of the validation set (fold :math:`v`), and records the average loss on
    it, :math:`\hat{E}_v`. The cross-validation error is the average over the splits:

    .. math::

        \hat{E}_{\text{CV}} = \frac{1}{V} \sum_{v=1}^{V} \hat{E}_v

    Every fold counts equally, even when the fold sizes differ. The test set in each
    split is never used, for fitting or for scoring.

    The result scores a setting of the model, such as its hyperparameters or features,
    not one fitted model. To compare settings, pass the same ``splits`` each time, so that
    differences in the error do not come from different folds.

    The same ``model`` object is refitted for each split, so afterwards it is left fitted
    to the training set of the last one. Before using the chosen model, refit it to all
    the examples outside the test set.

    Parameters
    ----------
    model : SupervisedModel
        Model to score. It is refitted in place, replacing any earlier fit.
    X : ndarray of shape (n_examples, n_features)
        Design matrix :math:`\mathbf{X}` of the whole dataset, including the test set.
        Not modified.
    y : ndarray of shape (n_examples,)
        Targets :math:`\mathbf{y}` of the whole dataset. Not modified.
    splits : list of Split
        The :math:`V` splits of this dataset, e.g. from :meth:`KFoldSplit.split`. Each
        needs a validation set.
    loss : callable
        Function ``loss(y, y_hat)`` that takes the true targets and the predictions, both
        of shape ``(n_val,)``, and returns the average loss as a float, e.g.
        :func:`~noblackbox.model_evaluation.metrics.mean_squared_error` for regression or
        :func:`~noblackbox.model_evaluation.metrics.error_rate` for classification. The
        predictions come from ``model.predict``. For ``LogisticRegression`` these are
        classes, not probabilities, so the error rate works but the cross-entropy does
        not.

    Returns
    -------
    CrossValidationResult
        The error on each fold and their average, in the units of ``loss``.

    Raises
    ------
    ValueError
        If ``splits`` is empty, or if a split has no validation set. Also raised by
        :meth:`Split.apply` if ``X`` is not 2-D, ``y`` is not 1-D, or either does not
        have one row per example in the split, and by the model if a training set is
        empty. The model may raise further errors; see each model.

    See Also
    --------
    KFoldSplit : Makes the splits for k-fold cross-validation.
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
    r"""Split a dataset into folds for k-fold cross-validation.

    Shuffles the row indices :math:`0, \dots, n - 1` once with ``self.rng``, and holds
    out the first :math:`n_{\text{test}}` of them as the test set. The other
    :math:`n - n_{\text{test}}` are cut into :math:`V` consecutive blocks, called folds,
    where :math:`V` is ``n_folds`` (the "k" in "k-fold"). When they do not divide evenly,
    the fold sizes differ by at most 1, with the larger folds first.

    :meth:`split` returns a list of :math:`V` splits, one for each fold
    :math:`v = 1, \dots, V`. In split :math:`v`, fold :math:`v` is the validation set and
    the other :math:`V - 1` folds together are the training set. Every example outside
    the test set is therefore used for validation exactly once. The test set is the same
    in every split. The indices in each set are in shuffled order, not sorted.

    Training a model on each split and taking its average loss :math:`\hat{E}_v` on fold
    :math:`v` gives the cross-validation error

    .. math::

        \hat{E}_{\text{CV}} = \frac{1}{V} \sum_{v=1}^{V} \hat{E}_v

    This class only makes the splits. To fit a model on each one and compute
    :math:`\hat{E}_{\text{CV}}`, pass them to :func:`cross_validation_error`. To
    compare settings on the same folds, call :meth:`split` once and reuse the result,
    because each call shuffles again.

    Unlike the other splitters, there is no ``val_fraction`` argument. The fraction of
    the examples in each fold follows from the other two arguments, and is stored as
    ``self.val_fraction``:

    .. math::

        \texttt{val\_fraction} = \frac{1 - \texttt{test\_fraction}}{V}

    The fold sizes come from dividing up the examples left after the test set, so the
    training and validation sets may not have exactly the sizes
    :math:`n_{\text{train}}` and :math:`n_{\text{val}}` worked out by
    :meth:`Splitter.split`. The test set always has :math:`n_{\text{test}}` examples.

    Like a random split, this assumes the examples are i.i.d. The targets ``y``,
    ``times`` and ``groups`` passed to :meth:`split` are ignored: which examples go
    where does not depend on them.

    Parameters
    ----------
    test_fraction : float
        Fraction of the examples to put in the test set, in :math:`(0, 1)`.
    n_folds : int
        Number of folds :math:`V`, at least 2.
    rng : numpy.random.Generator or None, default None
        Random number generator used to shuffle. Pass a seeded generator for
        reproducible splits. If None, a new unseeded generator is created.

    Raises
    ------
    ValueError
        If ``n_folds`` is less than 2, or if ``test_fraction`` is not in
        :math:`(0, 1)`. Also raised by :meth:`split` if the test set rounds to no
        examples, or if fewer than ``n_folds`` examples are left after the test set, so
        that some fold would be empty.

    See Also
    --------
    Splitter : The parent class, which checks the inputs and works out the set sizes.
    RandomSplit : Makes a single random split, with one validation set.
    cross_validation_error : Fits and scores a model on the splits.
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

        # Each fold is the validation set once, with the other folds for training
        splits = []
        for v, val in enumerate(folds):
            train = np.concatenate(folds[:v] + folds[v + 1 :])
            splits.append(Split(train=train, val=val, test=test))

        return splits
