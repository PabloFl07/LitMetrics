"""Unit tests of ``core/values.py``: computing on distinct values and category codes."""

import numpy as np
import pandas as pd
import pytest

from litmetrics.core import values as vals


def test_map_text_merges_categories_and_keeps_missing():
    """Values that become equal merge into one category; missing rows stay missing.

    Case: ``rename_categories`` refusing duplicate names, or codes shifted so that missing
    rows (code -1) pick up the last category.
    Affects: core/values.py (map_text)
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
    Affects: core/values.py (spread)
    How: converts a ``str`` column of yes/no with a missing value to ``boolean``.
    """
    column = pd.Series(["yes", None, "no", "yes"], dtype="str")
    out = vals.spread(column, lambda u: (u == "yes").astype("boolean"))
    assert str(out.dtype) == "boolean"
    assert out.tolist() == [True, pd.NA, False, True]


def test_normalized_codes_ignore_case_and_spaces_only_in_text():
    """Text equal but for case and spaces gets one code; numbers are compared as they are.

    Case: duplicate rows hidden by "Ana " / "ana", or numbers "normalized" as text.
    Affects: core/values.py (normalized_codes)
    How: compares the codes of a text and a number column.
    """
    text = vals.normalized_codes(pd.Series(["Ana ", "ana", "ANA  ", "Eva", None], dtype="str"))
    assert text[0] == text[1] == text[2] != text[3]
    assert text[4] == -1
    numbers = vals.normalized_codes(pd.Series([1.0, 1.0, 2.0, np.nan]))
    assert numbers[0] == numbers[1] != numbers[2]


@pytest.mark.parametrize(
    ("texts", "codes"),
    [
        pytest.param(["28001", "01001", "08012"], True, id="postal-codes"),
        pytest.param(["612 34 56 78", "699 11 22 33"], True, id="phones-in-pairs"),
        pytest.param(["612 345 678", "699 111 222"], True, id="phones-in-threes"),
        pytest.param(["+34612345678", "+34699111222"], True, id="international-phones"),
        pytest.param(["1234567890123456", "1234567890123457"], True, id="long-ids"),
        pytest.param(["1 200", "12 500", "1 200 000"], False, id="thousands"),
        pytest.param(["05 %", "10 %"], False, id="unit-after-the-zero"),
        pytest.param(["0", "0.5", "-3", "10"], False, id="amounts"),
        pytest.param(["10", "20", "30", "1234567890123456"], False, id="one-odd-value"),
        pytest.param([], False, id="empty"),
    ],
)
def test_codes_are_told_from_amounts(texts, codes):
    """Postal codes, phones and long ids are codes; amounts with spaces or units are not.

    Case: phones converted to numbers by default, or "1 200 000" no longer offered as one.
    Affects: core/values.py (are_codes), used by the CSV reader, schema.py and Cleaning
    How: classifies short lists of texts of each kind.
    """
    assert vals.are_codes(pd.Series(texts, dtype="str")) is codes
