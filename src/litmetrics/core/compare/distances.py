"""Distances between the values of a column in A and in B, from 0 (the same) to 1.

Only arithmetic on arrays and counts: which distance suits a column is in ``structure``, and where
its values come from in ``side``.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from litmetrics.core.values import as_integers


@dataclass(frozen=True)
class KsResult:
    """Kolmogorov-Smirnov distance between two sets of values, and where it is measured.

    Attributes:
        distance: Largest gap between the cumulative shares of A and B, from 0 to 1.
        at: Value where that gap is (the first one, on ties). NaN when a side has no values.
        share_a: Share of the values of A at or below ``at``.
        share_b: Same for B.
    """

    distance: float
    at: float
    share_a: float
    share_b: float


@dataclass(frozen=True)
class SharedValues:
    """Distinct values of A, of B and in both."""

    distinct_a: int
    distinct_b: int
    shared: int

    @property
    def union(self) -> int:
        """Distinct values of A and B together."""
        return self.distinct_a + self.distinct_b - self.shared

    @property
    def distance(self) -> float:
        """1 - Jaccard: share of the distinct values that are only in one side."""
        return 1.0 - self.shared / self.union if self.union else 0.0


def ks_distance(a: np.ndarray, b: np.ndarray) -> KsResult:
    """Two-sample Kolmogorov-Smirnov distance between ``a`` and ``b``, sorted and without NaN.

    0 when both are empty, 1 when only one is.
    """
    nan = float("nan")
    if a.size == 0 or b.size == 0:
        return KsResult(0.0 if a.size == b.size else 1.0, nan, nan, nan)
    # The gap can only change at a value of A or B: measuring there finds the largest one.
    points = np.concatenate([a, b])
    share_a, share_b = cumulative_share(a, points), cumulative_share(b, points)
    gaps = np.abs(share_a - share_b)
    # The lowest point with the largest gap, so ties always give the same answer.
    top = gaps.max()
    i = int(np.flatnonzero(gaps == top)[np.argmin(points[gaps == top])])
    return KsResult(float(top), float(points[i]), float(share_a[i]), float(share_b[i]))


def cumulative_share(ordered: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Share of the values of ``ordered`` (sorted) at or below each of ``points``; 0 if none."""
    if ordered.size == 0:
        return np.zeros(points.size)
    return np.searchsorted(ordered, points, side="right") / ordered.size


def tvd(counts_a: pd.Series, counts_b: pd.Series) -> float:
    """Total variation distance between two counts of values (``measures.value_counts``).

    Half the sum of the differences of the shares: the share of rows that would have to
    change for B to look like A. 0 when both are empty, 1 when only one is.
    """
    total_a, total_b = counts_a.sum(), counts_b.sum()
    if not total_a or not total_b:
        return 0.0 if total_a == total_b else 1.0
    share_a, share_b = (counts_a / total_a).align(counts_b / total_b, fill_value=0.0)
    return float(np.abs(share_a - share_b).sum() / 2)


def shared_values(a: pd.Series, b: pd.Series) -> SharedValues:
    """Distinct non-missing values of ``a`` and ``b``, and how many are in both.

    Values are compared as text when the two columns are stored differently (ids read as
    numbers in one file and as text in the other). Whole numbers are integers also when a missing
    value made them floats: 1 and 1.0 are one id.
    """
    a, b = as_integers(a.dropna()), as_integers(b.dropna())
    distinct_a, distinct_b = pd.unique(a), pd.unique(b)
    if a.dtype != b.dtype:
        distinct_a, distinct_b = distinct_a.astype(str), distinct_b.astype(str)
    shared = int(pd.Index(distinct_a).isin(distinct_b).sum())
    return SharedValues(len(distinct_a), len(distinct_b), shared)
