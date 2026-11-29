"""Unit tests of ``core/clean/values.py``: computing on distinct values and category codes."""

import numpy as np
import pandas as pd

from litmetrics.core.clean import values as vals


def test_map_text_merges_categories_and_keeps_missing():
    """Values that become equal merge into one category; missing rows stay missing.

    Case: ``rename_categories`` refusing duplicate names, or codes shifted so that missing
    rows (code -1) pick up the last category.
    Affects: core/clean/values.py (map_text)
    How: maps "VIGO" and "vigo " to "Vigo" in a category with a missing value.
    """
    column = pd.Series(["Vigo", "VIGO", None, "vigo ", "Lugo"], dtype="category")
    mapped = vals.map_text(column, lambda u: u.str.strip().str.title())
    assert isinstance(mapped.dtype, pd.CategoricalDtype)
    assert list(mapped.cat.categories) == ["Lugo", "Vigo"]
    assert mapped.isna().tolist() == [False, False, True, False, False]
    assert mapped.dropna().tolist() == ["Vigo", "Vigo", "Vigo", "Lugo"]


def test_spread_converts_type_from_distinct_values():
    """A conversion on the distinct texts reaches every row, with missing ones missing.

    Case: ``take`` filling missing rows with the first value instead of NA.
    Affects: core/clean/values.py (spread)
    How: converts a ``str`` column of yes/no with a missing value to ``boolean``.
    """
    column = pd.Series(["yes", None, "no", "yes"], dtype="str")
    out = vals.spread(column, lambda u: (u == "yes").astype("boolean"))
    assert str(out.dtype) == "boolean"
    assert out.tolist() == [True, pd.NA, False, True]


def test_normalized_codes_ignore_case_and_spaces_only_in_text():
    """Text equal but for case and spaces gets one code; numbers are compared as they are.

    Case: duplicate rows hidden by "Ana " / "ana", or numbers "normalized" as text.
    Affects: core/clean/values.py (normalized_codes)
    How: compares the codes of a text and a number column.
    """
    text = vals.normalized_codes(pd.Series(["Ana ", "ana", "ANA  ", "Eva", None], dtype="str"))
    assert text[0] == text[1] == text[2] != text[3]
    assert text[4] == -1
    numbers = vals.normalized_codes(pd.Series([1.0, 1.0, 2.0, np.nan]))
    assert numbers[0] == numbers[1] != numbers[2]
