"""Unit tests of ``core/compare/distances.py``: checked against values worked out by hand, since a
wrong distance looks plausible on screen.
"""

import numpy as np
import pandas as pd
import pytest

from litmetrics.core import compare


def test_ks_distance_is_the_largest_gap_between_cumulative_shares():
    """KS is the largest gap between the shares of A and B at or below a value, and says where.

    Case: ``searchsorted`` with ``side="left"`` counts the value itself out, which shifts every
    share by one value and gives 0.25 here instead of 0.5.
    Affects: core/compare/distances.py (ks_distance)
    How: A = 1..4, B = 3..6: at 2, A has 50% of its values and B none.
    """
    result = compare.ks_distance(np.array([1.0, 2, 3, 4]), np.array([3.0, 4, 5, 6]))
    assert result.distance == pytest.approx(0.5)
    assert (result.at, result.share_a, result.share_b) == (2.0, 0.5, 0.0)


@pytest.mark.parametrize(
    ("a", "b", "expected"),
    [
        ([1.0, 2.0, 3.0], [1.0, 2.0, 3.0], 0.0),
        ([1.0, 2.0], [10.0, 20.0], 1.0),
        ([], [], 0.0),
        ([1.0], [], 1.0),
    ],
    ids=["same-values", "disjoint", "both-empty", "one-side-empty"],
)
def test_ks_distance_edge_cases(a, b, expected):
    """Same values give 0, values that never overlap 1, and an empty side does not crash.

    Case: ``max()`` of an empty array when a column has no values in one of the files.
    Affects: core/compare/distances.py (ks_distance)
    How: compares pairs of small arrays with known distances.
    """
    assert compare.ks_distance(np.array(a), np.array(b)).distance == pytest.approx(expected)


def test_tvd_counts_categories_missing_from_one_side():
    """A category that disappears from B counts as moved rows.

    Case: shares aligned on the categories of B only: "y" is dropped and the distance is 0.
    Affects: core/compare/distances.py (tvd)
    How: A is half "x" and half "y", B is all "x": half the rows must change, TVD = 0.5.
    """
    a = pd.Series({"x": 5, "y": 5})
    b = pd.Series({"x": 10})
    assert compare.tvd(a, b) == pytest.approx(0.5)
    assert compare.tvd(b, a) == pytest.approx(0.5)


def test_shared_values_match_ids_stored_as_numbers_and_as_text():
    """Ids read as numbers in one file and as text in the other are still the same ids.

    Case: comparing ``1`` with ``"1"`` finds nothing in common, and every id looks new.
    Affects: core/compare/distances.py (shared_values)
    How: A holds 1, 2, 3 as integers, B holds "2", "3", "4" as text: 3 and 3 distinct, 2 shared, so
    half of the 4 ids are only in one side.
    """
    a = pd.Series([1, 2, 3, 3])
    b = pd.Series(["2", "3", "4", None])
    found = compare.shared_values(a, b)
    assert (found.distinct_a, found.distinct_b, found.shared) == (3, 3, 2)
    assert found.distance == pytest.approx(0.5)  # 1 and 4 of 1, 2, 3, 4
