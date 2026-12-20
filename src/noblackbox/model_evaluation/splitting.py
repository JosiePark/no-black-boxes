"""Ways of splitting a dataset into training, validation and test sets."""

from __future__ import annotations

import numpy as np

from .base import Split, Splitter


class RandomSplit(Splitter):
    """Split a dataset at random.

    Only suits i.i.d. examples: with groups or time order it leaks (see the data
    splitting and leakage note). Ignores ``y``, ``times`` and ``groups``.

    Parameters
    ----------
    test_fraction : float
        In (0, 1).
    val_fraction : float, default 0.0
        In [0, 1); 0 means no validation set.
    rng : numpy.random.Generator or None, default None

    Raises
    ------
    ValueError
        If a fraction is out of range, or ``test_fraction + val_fraction >= 1``.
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
        indices = self.rng.permutation(n_examples)
        train = indices[:n_train]
        val = indices[n_train : n_train + n_val]
        test = indices[n_train + n_val :]

        return [Split(train=train, val=val, test=test)]


class StratifiedSplit(Splitter):
    """Split a dataset at random within each class, keeping the class proportions.

    :meth:`split` needs the class labels ``y``, which must not contain NaN. The sets
    have exactly the sizes worked out by :meth:`Splitter.split`.

    Parameters
    ----------
    test_fraction : float
        In (0, 1).
    val_fraction : float, default 0.0
        In [0, 1); 0 means no validation set.
    rng : numpy.random.Generator or None, default None

    Raises
    ------
    ValueError
        If a fraction is out of range, or ``test_fraction + val_fraction >= 1``. From
        :meth:`split`, if ``y`` is None or a class is too small for its share of the
        test and validation sets.
    """

    @staticmethod
    def _allocate(class_counts: np.ndarray, total: int) -> np.ndarray:
        """Share ``total`` examples between classes in proportion, summing exactly to it."""
        ideal = total * class_counts / class_counts.sum()
        allocated = np.floor(ideal).astype(int)

        leftover = total - allocated.sum()
        remainders = ideal - allocated
        largest = np.argsort(-remainders, kind="stable")[:leftover]
        allocated[largest] += 1

        return allocated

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
        """Choose the examples in each set, class by class."""
        if y is None:
            raise ValueError("y must not be None to use StratifiedSplit")

        classes = np.unique_counts(y)

        class_counts = classes.counts

        test_allocated = self._allocate(class_counts, n_test)

        val_allocated = self._allocate(class_counts, n_val)

        train_allocated = class_counts - test_allocated - val_allocated
        if np.any(train_allocated < 0):
            raise ValueError(
                "A class is too small to split: its shares of the test and validation "
                "examples add up to more examples than it has. Classes and counts: "
                f"{dict(zip(classes.values.tolist(), class_counts.tolist(), strict=True))}"
            )

        all_examples = np.arange(n_examples)
        train_blocks: list[np.ndarray] = []
        val_blocks: list[np.ndarray] = []
        test_blocks: list[np.ndarray] = []
        for k, c in enumerate(classes.values):
            rows_c = all_examples[y == c]
            shuffled = self.rng.permutation(rows_c)

            n_train_c = train_allocated[k]
            n_val_c = val_allocated[k]
            train_blocks.append(shuffled[:n_train_c])
            val_blocks.append(shuffled[n_train_c : n_train_c + n_val_c])
            test_blocks.append(shuffled[n_train_c + n_val_c :])

        train = self.rng.permutation(np.concatenate(train_blocks))
        val = self.rng.permutation(np.concatenate(val_blocks))
        test = self.rng.permutation(np.concatenate(test_blocks))

        return [Split(train=train, val=val, test=test)]


class TemporalSplit(Splitter):
    """Split a dataset in time order: train on the past, test on the future.

    Does not sort: the rows must already be in time order, earliest first. If ``times``
    is given to :meth:`split`, the order is checked; otherwise it is taken on trust.
    Nothing is shuffled. See the data splitting and leakage note.

    Parameters
    ----------
    test_fraction : float
        In (0, 1). The test set is the latest examples.
    val_fraction : float, default 0.0
        In [0, 1); 0 means no validation set.
    rng : numpy.random.Generator or None, default None
        Not used.

    Raises
    ------
    ValueError
        If a fraction is out of range, or ``test_fraction + val_fraction >= 1``. From
        :meth:`split`, if ``times`` decreases anywhere.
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
        if times is not None and np.any(times[1:] < times[:-1]):
            first_bad = int(np.flatnonzero(times[1:] < times[:-1])[0]) + 1
            raise ValueError(
                "TemporalSplit needs the rows in time order, but times decreases at row "
                f"{first_bad}: {times[first_bad - 1]} then {times[first_bad]}"
            )

        train = np.arange(n_train)
        val = np.arange(n_train, n_train + n_val)
        test = np.arange(n_train + n_val, n_examples)

        return [Split(train=train, val=val, test=test)]


class GroupSplit(Splitter):
    """Split a dataset by group, so that no group appears in more than one set.

    :meth:`split` needs ``groups``, which must not contain NaN. The set sizes are
    approximate: the test and validation sets take whole groups until they reach their
    size, so may overshoot, and training gets the rest.

    Parameters
    ----------
    test_fraction : float
        In (0, 1).
    val_fraction : float, default 0.0
        In [0, 1); 0 means no validation set.
    rng : numpy.random.Generator or None, default None

    Raises
    ------
    ValueError
        If a fraction is out of range, or ``test_fraction + val_fraction >= 1``. From
        :meth:`split`, if ``groups`` is None or there are too few groups to fill every set.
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
        """Choose the examples in each set, group by group."""
        if groups is None:
            raise ValueError("Argument groups is required for GroupSplit")

        unique_groups = np.unique_counts(groups)
        group_labels = unique_groups.values
        group_counts = unique_groups.counts

        order = self.rng.permutation(len(group_labels))
        group_labels = group_labels[order]
        group_counts = group_counts[order]

        n_test_groups = self._n_groups_to_reach(group_counts, n_test)

        n_val_groups = self._n_groups_to_reach(group_counts[n_test_groups:], n_val)

        n_groups = len(group_labels)
        n_train_groups = n_groups - n_test_groups - n_val_groups
        if n_val > 0 and n_val_groups < 1:
            raise ValueError(
                f"Not enough groups: all {n_groups} groups went to the test set, "
                "leaving none for validation"
            )
        if n_train_groups < 1:
            raise ValueError(
                f"Not enough groups: {n_test_groups} test and {n_val_groups} validation "
                f"groups use all {n_groups} groups, leaving none for training"
            )

        test_groups = group_labels[:n_test_groups]
        val_groups = group_labels[n_test_groups : n_test_groups + n_val_groups]
        train_groups = group_labels[n_test_groups + n_val_groups :]

        all_examples = np.arange(n_examples)
        test = all_examples[np.isin(groups, test_groups)]
        val = all_examples[np.isin(groups, val_groups)]
        train = all_examples[np.isin(groups, train_groups)]

        train = self.rng.permutation(train)
        val = self.rng.permutation(val)
        test = self.rng.permutation(test)

        return [Split(train=train, val=val, test=test)]

    @staticmethod
    def _n_groups_to_reach(group_counts: np.ndarray, target: int) -> int:
        """Number of groups, from the front, to hold ``target`` examples (all if too few)."""
        if target == 0:
            return 0
        reached = np.cumsum(group_counts) >= target
        if not np.any(reached):
            return len(group_counts)
        # argmax of a boolean array is the position of its first True
        return int(np.argmax(reached)) + 1
