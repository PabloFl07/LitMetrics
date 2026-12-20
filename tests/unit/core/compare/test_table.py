"""Unit tests of ``core/compare/table.py``: the verdict of every common column."""

import numpy as np
import pandas as pd
import pytest
from fixtures.compare_sides import side
from fixtures.samples import clean_frame, original_frame

from litmetrics.core import compare

# As in ``CompareConfig``.
_THRESHOLDS = compare.Thresholds(same_below=0.05, large_above=0.15)


def _compare_all(df_a: pd.DataFrame, df_b: pd.DataFrame) -> dict[str, compare.ColumnChange]:
    """Every common column of two frames compared, by name, in the order of the result."""
    a, b = side(df_a), side(df_b)
    common = compare.compare_structure(a.schema, b.schema).common
    return {c.name: c for c in compare.compare_columns(a, b, common, _THRESHOLDS)}


@pytest.mark.parametrize(
    ("distance", "expected"),
    [
        (0.0, "Same"),
        (0.0499, "Same"),
        (0.05, "Small change"),
        (0.15, "Small change"),
        (0.1501, "Large change"),
        (1.0, "Large change"),
    ],
    ids=["zero", "just-below-same", "at-same", "at-large", "just-above-large", "one"],
)
def test_verdict_bounds(distance, expected):
    """Same < 0.05 <= Small change <= 0.15 < Large change, as the page explains it.

    Case: ``<=`` and ``<`` swapped at a bound, so a column at exactly 0.05 says "Same".
    Affects: core/compare/table.py (Thresholds)
    How: checks the verdict on both sides of each threshold.
    """
    assert _THRESHOLDS.verdict(distance) == expected


def test_relative_change_is_undefined_when_a_is_zero():
    """A change relative to 0 has no meaning: NaN, not an infinite percentage.

    Case: a mean of 0 in A turns any change into ``inf``, shown as "+inf%" in the matrix.
    Affects: core/compare/table.py (relative_change)
    How: checks a normal change, one from 0 and one from a negative value.
    """
    assert compare.relative_change(200.0, 250.0) == pytest.approx(0.25)
    assert np.isnan(compare.relative_change(0.0, 5.0))
    assert compare.relative_change(-10.0, -5.0) == pytest.approx(0.5)


def test_a_dataset_compared_with_itself_is_the_same_everywhere():
    """Every column of a dataset against itself has distance 0 and no change.

    Case: A and B sampled on different rows, or a bias in a distance, so identical data
    shows up as changed.
    Affects: core/compare/table.py (compare_columns), core/compare/distances.py (ks_distance, tvd,
    shared_values)
    How: compares ``original_frame`` with itself, typed as a loaded file.
    """
    table = _compare_all(original_frame(), original_frame())
    assert {(c.distance, c.verdict) for c in table.values()} == {(0.0, "Same")}
    assert table["price"].changes["mean"] == 0


def test_cleaned_file_shows_what_the_cleaning_changed():
    """The original and the cleaned file differ where the cleaning acted, and only there.

    Case: the column with a new type, or the filled prices, come out "Same"; or the table is
    not sorted from the most changed column.
    Affects: core/compare/table.py (compare_columns)
    How: compares ``original_frame`` with ``clean_frame`` (duplicates dropped, prices filled
    with the median, ``paid`` written as 1 / 0).
    """
    table = _compare_all(original_frame(), clean_frame())
    assert table["paid"].verdict == "Large change"
    assert table["paid"].method is compare.Method.CATEGORIES
    assert table["price"].verdict != "Same"
    assert table["city"].verdict == "Same"
    distances = [c.distance for c in table.values()]
    assert distances == sorted(distances, reverse=True)
    # Numeric measures only for numeric columns.
    assert not table["city"].changes
    assert not np.isnan(table["price"].changes["mean"])


def test_one_missing_id_is_not_a_large_change():
    """An id column with one value missing in B is almost the same column.

    Case: the gap makes pandas store B as floats: its ids were no longer ids for the schema, and
    "1.0" is not "1", so identical columns had distance 1. Same for codes compared as text.
    Affects: core/compare/structure.py (comparison_type), distances.py (shared_values),
    side.py (KeptColumns.counts), core/values.py (as_integers)
    How: 100 ids with one missing in B, and a number column that is text in A.
    """
    ids = pd.Series(range(1, 101))
    codes = pd.Series([1, 2] * 50)
    a = pd.DataFrame({"user_id": ids, "code": codes.astype("str").astype("category")})
    b = pd.DataFrame({"user_id": ids.where(ids != 50), "code": codes.where(ids > 1)})
    found = _compare_all(a, b)
    assert found["user_id"].distance == pytest.approx(0.01)
    assert found["code"].distance < 0.05
