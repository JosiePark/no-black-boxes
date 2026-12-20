"""Abstract parent class for splitting a dataset into training, validation and test sets."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np


@dataclass
class Split:
    """One split of a dataset, as row indices into the data.

    Use :meth:`apply`, or index directly, e.g. ``X[split.train]``.

    Attributes
    ----------
    train : ndarray of int, shape (n_train,)
    val : ndarray of int, shape (n_val,)
        Empty when there is no validation set.
    test : ndarray of int, shape (n_test,)
    """

    train: np.ndarray
    val: np.ndarray
    test: np.ndarray

    def apply(self, X: np.ndarray, y: np.ndarray | None = None) -> SplitData:
        """Select the rows of the data that belong to each set.

        Pass the dataset the split was made for: only its number of rows is checked.

        Parameters
        ----------
        X : ndarray of shape (n_examples, n_features)
        y : ndarray of shape (n_examples,) or None, default None
            If None, the ``y_`` fields of the result are None.

        Returns
        -------
        SplitData
            Copies, so changing them does not change ``X`` or ``y``.

        Raises
        ------
        ValueError
            If ``X`` is not 2-D, ``y`` is not 1-D, or either has the wrong number of rows.
        """
        if X.ndim != 2:
            raise ValueError(f"X must be 2-D (n_examples, n_features), got shape {X.shape}")
        if y is not None and y.ndim != 1:
            raise ValueError(f"y must be 1-D (n_examples,), got shape {y.shape}")

        n_examples = len(self.train) + len(self.val) + len(self.test)
        if X.shape[0] != n_examples:
            raise ValueError(
                f"X must have one row per example in the split: expected {n_examples} rows, "
                f"got shape {X.shape}"
            )
        if y is not None and y.shape[0] != n_examples:
            raise ValueError(
                f"y must have one entry per example in the split: expected {n_examples} "
                f"entries, got shape {y.shape}"
            )

        return SplitData(
            X_train=X[self.train],
            X_val=X[self.val],
            X_test=X[self.test],
            y_train=None if y is None else y[self.train],
            y_val=None if y is None else y[self.val],
            y_test=None if y is None else y[self.test],
        )


@dataclass
class SplitData:
    """The data in each set of a :class:`Split`, as returned by :meth:`Split.apply`.

    The ``y_`` fields are None if no targets were given. The ``_val`` fields are empty
    when there is no validation set.

    Attributes
    ----------
    X_train : ndarray of shape (n_train, n_features)
    X_val : ndarray of shape (n_val, n_features)
    X_test : ndarray of shape (n_test, n_features)
    y_train : ndarray of shape (n_train,) or None
    y_val : ndarray of shape (n_val,) or None
    y_test : ndarray of shape (n_test,) or None
    """

    X_train: np.ndarray
    X_val: np.ndarray
    X_test: np.ndarray
    y_train: np.ndarray | None
    y_val: np.ndarray | None
    y_test: np.ndarray | None


class Splitter(ABC):
    """Abstract parent class for splitting a dataset into training, validation and test sets.

    Subclasses implement :meth:`_split`. See the data splitting and leakage note.

    Parameters
    ----------
    test_fraction : float
        In (0, 1).
    val_fraction : float, default 0.0
        In [0, 1); 0 means no validation set. Must leave some examples for training.
    rng : numpy.random.Generator or None, default None
        Used by subclasses that shuffle.

    Raises
    ------
    ValueError
        If a fraction is out of range, or ``test_fraction + val_fraction >= 1``.
    """

    def __init__(
        self,
        test_fraction: float,
        val_fraction: float = 0.0,
        rng: np.random.Generator | None = None,
    ) -> None:
        if not (0 < test_fraction < 1):
            raise ValueError(f"test_fraction must be in (0, 1), got {test_fraction}")
        if not (0 <= val_fraction < 1):
            raise ValueError(
                f"val_fraction must be in [0, 1) (0 means no validation set), got {val_fraction}"
            )
        if test_fraction + val_fraction >= 1:
            raise ValueError(
                "test_fraction + val_fraction must be less than 1, to leave examples for "
                f"training, got {test_fraction} + {val_fraction} = {test_fraction + val_fraction}"
            )
        self.test_fraction = test_fraction
        self.val_fraction = val_fraction
        self.rng = rng if rng is not None else np.random.default_rng()

    def split(
        self,
        X: np.ndarray,
        y: np.ndarray | None = None,
        times: np.ndarray | None = None,
        groups: np.ndarray | None = None,
    ) -> list[Split]:
        """Split a dataset into training, validation and test sets.

        Set sizes are the fractions of ``n_examples``, rounded with Python's ``round``
        (halves go to even). Each subclass uses only the arguments it needs.

        Parameters
        ----------
        X : ndarray of shape (n_examples, n_features)
            Only its number of rows is used.
        y : ndarray of shape (n_examples,) or None, default None
        times : ndarray of shape (n_examples,) or None, default None
            Time of each example.
        groups : ndarray of shape (n_examples,) or None, default None
            Group label of each example, e.g. the patient it came from.

        Returns
        -------
        list of Split
            Of length 1 for splitters that make one split.

        Raises
        ------
        ValueError
            If an array has the wrong shape, or a set would be empty after rounding.
        """
        if X.ndim != 2:
            raise ValueError(f"X must be 2-D (n_examples, n_features), got shape {X.shape}")
        if y is not None and y.ndim != 1:
            raise ValueError(f"y must be 1-D (n_examples,), got shape {y.shape}")

        n_examples, _ = X.shape

        if y is not None and y.shape[0] != n_examples:
            raise ValueError(
                f"y must have one entry per example in X: expected shape ({n_examples},), "
                f"got {y.shape}"
            )
        if times is not None and times.shape != (n_examples,):
            raise ValueError(
                f"times must be 1-D with one entry per example in X: expected shape "
                f"({n_examples},), got {times.shape}"
            )
        if groups is not None and groups.shape != (n_examples,):
            raise ValueError(
                f"groups must be 1-D with one entry per example in X: expected shape "
                f"({n_examples},), got {groups.shape}"
            )

        # Each set must get at least one example once its fraction is rounded
        n_test = round(self.test_fraction * n_examples)
        n_val = round(self.val_fraction * n_examples)
        n_train = n_examples - n_val - n_test
        if n_test < 1:
            raise ValueError(
                f"test_fraction={self.test_fraction} of {n_examples} examples rounds to "
                f"{n_test} test examples; need at least 1"
            )
        if self.val_fraction > 0 and n_val < 1:
            raise ValueError(
                f"val_fraction={self.val_fraction} of {n_examples} examples rounds to "
                f"{n_val} validation examples; need at least 1 (or set val_fraction=0)"
            )
        if n_train < 1:
            raise ValueError(
                f"{n_examples} examples leave {n_train} for training after {n_test} test "
                f"and {n_val} validation examples; need at least 1"
            )

        return self._split(n_examples, n_train, n_val, n_test, y, times, groups)

    @abstractmethod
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
        """Choose which examples go into each set, given the checked inputs and set sizes."""
