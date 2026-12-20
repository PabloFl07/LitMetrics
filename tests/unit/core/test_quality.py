"""Unit tests of ``core/quality.py``: the definitions of a data problem every page shares."""

import numpy as np
import pandas as pd
import pytest

from litmetrics.core import columns, profile, quality
from litmetrics.core.clean.detectors import Context, duplicate_rows, useless_columns
from litmetrics.core.clean.stats import StatsBook
from litmetrics.core.clean.vocabulary import Action


@pytest.mark.parametrize(
    "note",
    [
        pytest.param(["a b", "A  B ", "c"], id="text"),
        pytest.param(pd.Categorical(["a b", "A  B ", "c"]), id="category"),
    ],
)
def test_profile_counts_the_duplicates_cleaning_drops(note):
    """Profile and Cleaning say the same number of duplicate rows.

    Case: Profile counts exact copies and Cleaning ignores case and spaces, so a dataset with
    0 duplicates loses rows when cleaned; or the shortcut of Profile for a column where every
    value is different skips a text one that only differs in case.
    Affects: core/quality.py (duplicated_rows), core/profile.py (base_profile),
    core/clean/detectors/structure.py (duplicate_rows)
    How: two rows equal but for case and spaces, counted by both.
    """
    df = pd.DataFrame({"n": [1, 1, 2], "note": note})
    (finding,) = duplicate_rows(df, StatsBook.of(df), Context())
    assert profile.base_profile(df).duplicate_rows == finding.affected == 1


def test_duplicates_are_found_with_a_repeated_column_name():
    """Rows are compared column by column even when two columns share a name.

    Case: ``df[name]`` gives two columns and the comparison raises.
    Affects: core/quality.py (duplicated_rows)
    How: a frame with two columns "a", one of them text.
    """
    df = pd.DataFrame([[1, "x"], [1, "X "], [1, "y"]], columns=["a", "a"])
    assert quality.duplicated_rows(df).tolist() == [False, True, False]


def test_constant_column_with_gaps_is_reported_by_both_pages():
    """A column with one value and some missing is constant everywhere, and dropped nowhere
    on its own.

    Case: Profile lists it as constant and Cleaning does not show it; or Cleaning drops a
    column where having the value is the information (a tick or nothing).
    Affects: core/quality.py (is_constant), core/profile.py, core/clean/detectors/structure.py
    (useless_columns)
    How: a column of "x" and missing values, seen by the base pass and by the detector.
    """
    df = pd.DataFrame({"tick": ["x", None, "x"], "n": [1, 2, 3]})
    (finding,) = useless_columns(df, StatsBook.of(df), Context())
    assert profile.base_profile(df).constant_columns == 1
    assert (finding.column, finding.default) == ("tick", Action.SKIP)
    assert "every row that has one" in finding.reason


def test_spelling_groups_join_accents_and_case_but_not_numbers():
    """Spellings of one value go together; values with no letter never do.

    Case: "Coruña" and "CORUNA" listed as two categories by Profile, or "1,5" and "15" joined
    as spellings of one value.
    Affects: core/quality.py (spelling_groups), core/columns (categorical_stats)
    How: groups both kinds of value, and counts the variants of the column.
    """
    values = ["Coruña", "1,5", "CORUNA", "15"]
    assert quality.spelling_groups(values) == [["Coruña", "CORUNA"], ["1,5"], ["15"]]
    table = columns.categorical_stats(pd.DataFrame({"c": values}), ("c",))
    assert table.loc[0, "variants"] == 1


def test_tukey_fences_leave_a_column_of_equal_values_without_outliers():
    """With no spread, only other values are outside the fences.

    Case: strict and loose comparisons mixed, so a constant column is all outliers.
    Affects: core/quality.py (tukey_fences), core/columns (numeric_stats)
    How: computes the stats of a column of 5s.
    """
    assert quality.tukey_fences(5.0, 5.0) == (5.0, 5.0)
    stats = columns.numeric_stats(pd.DataFrame({"a": np.full(10, 5.0)}), ("a",), 100)
    assert stats.loc[0, "outliers"] == 0
