"""The kind of values a column holds, and work on its distinct values instead of on its rows.

``kind_of`` and the ``is_*`` functions say how a column is *stored*, from its dtype: what can be
done with its values. What they *mean* is its semantic type (``schema.SemanticType``): an
identifier and a price are both numbers here.

Text operations (strip, case, mapping) cost per value, not per row. A column of 1 M rows has
a few hundred or a few thousand distinct texts, so the functions below compute on those and
spreads the result back with the integer codes (``pd.factorize``, or the codes a ``category``
already has). Stripping spaces on 1 M rows: 33x faster for ``str`` names (224 distinct) and
140x for a ``category`` (``scripts/bench_clean.py`` data), than ``.str`` on the rows (R-P5).

A ``category`` column stays ``category``: its categories are rewritten and merged, never its
rows turned into text and back.
"""

from collections.abc import Callable

import numpy as np
import pandas as pd
from pandas.api import types as ptypes

# A function on the distinct texts of a column (a ``str`` Series): returns one value for each,
# in the same order. Missing results make the value missing.
type OnUniques = Callable[[pd.Series], pd.Series]

# Kinds of column, from its dtype. Part of the ruleset format (the scope of a rule).
KINDS = ("number", "text", "category", "date", "boolean", "other")

# Digits a float64 always holds exactly. A column of longer integers loses its last digits as
# soon as one value is missing, and different ids become the same number.
EXACT_DIGITS = 15
# Digits from which a "+" or groups of digits read as a phone number, not as an amount.
_PHONE_DIGITS = 9
# A zero before other digits ("01234", "0 800 123"), without a unit after them ("05 %").
_LEADING_ZERO = r"\s*0 ?\d[^%€$]*$"
_LONG_INTEGER = rf"\s*[+-]?\d{{{EXACT_DIGITS + 1},}}\s*$"
_INTERNATIONAL = r"\s*\+\d[\d ]{7,}$"
_GROUPED = r"\s*\d+(?: \d+)+\s*$"
_THOUSANDS = r"\s*\d{1,3}(?: \d{3})+\s*$"


def kind_of(column: pd.Series) -> str:
    """The kind of ``column`` (``KINDS``) from its dtype."""
    if ptypes.is_bool_dtype(column):
        return "boolean"
    if is_number(column):
        return "number"
    if is_date(column):
        return "date"
    if is_category(column):
        return "category" if is_text(column) else "other"
    return "text" if is_text(column) else "other"


def is_category(column: pd.Series) -> bool:
    return isinstance(column.dtype, pd.CategoricalDtype)


def is_text(column: pd.Series) -> bool:
    """Text values (``str`` or ``category`` of text), not numbers, dates or booleans."""
    if is_category(column):
        categories = column.cat.categories
        return categories.empty or ptypes.is_string_dtype(categories)
    return ptypes.is_string_dtype(column) and not ptypes.is_bool_dtype(column)


def is_number(column: pd.Series) -> bool:
    """Numbers, not true/false: pandas counts booleans as numeric."""
    return ptypes.is_numeric_dtype(column) and not ptypes.is_bool_dtype(column)


def is_date(column: pd.Series) -> bool:
    return ptypes.is_datetime64_any_dtype(column)


def are_codes(texts: pd.Series) -> bool:
    """Whether distinct ``texts`` that read as numbers are codes, which a number would spoil:
    postal codes, phone numbers, long ids.

    The one definition for who turns text into numbers: the CSV reader, ``schema`` when a file
    is loaded, and Cleaning. One value with a leading zero is enough: a column of postal codes
    may have only a couple of them. The other signs must be in most of the values, since a
    single odd one among amounts is a typo.
    """
    if texts.empty:
        return False
    if texts.str.match(_LEADING_ZERO).any():
        return True
    grouped = texts.str.match(_GROUPED)
    # "612 34 56 78" is not how thousands are written. "612 345 678" is, but amounts are not
    # all as long as each other.
    digits = texts[grouped].str.count(r"\d")
    phones = not digits.empty and digits.min() == digits.max() >= _PHONE_DIGITS
    odd = grouped if phones else grouped & ~texts.str.match(_THOUSANDS)
    code = odd | texts.str.match(_LONG_INTEGER) | texts.str.match(_INTERNATIONAL)
    return bool(code.mean() > 0.5)


def is_whole(column: pd.Series) -> bool:
    """Whether ``column`` holds only whole numbers, stored as integers or not: a missing value
    makes pandas store integers as floats."""
    if ptypes.is_integer_dtype(column):
        return True
    if not ptypes.is_float_dtype(column):
        return False
    values = column.to_numpy(dtype="float64", na_value=np.nan)
    # A few values first: they dismiss almost every column of measures.
    return all(np.all((v == np.trunc(v)) | np.isnan(v)) for v in (values[:1_000], values))


def as_integers(present: pd.Series) -> pd.Series:
    """``present``, without missing values, as ``int64`` if it holds whole numbers; else as it is.

    So a column gives the same values, also as text ("1", not "1.0"), whether another row of it
    is missing or not.
    """
    if not is_number(present) or not is_whole(present):
        return present
    if len(present) and not -(2**63) <= float(present.min()) <= float(present.max()) < 2**63:
        return present
    return present.astype("int64")


def codes_and_uniques(column: pd.Series) -> tuple[np.ndarray, pd.Series]:
    """Integer code of each row (-1 = missing) and the distinct texts the codes point to.

    A ``category`` gives its own codes and categories without counting anything.
    """
    if is_category(column):
        return column.cat.codes.to_numpy(), pd.Series(column.cat.categories, dtype="str")
    codes, uniques = pd.factorize(column)
    return codes, pd.Series(uniques, dtype="str")


def spread(column: pd.Series, func: OnUniques) -> pd.Series:
    """``func`` applied to each distinct text of ``column`` once, then given to every row.

    The result has the dtype ``func`` returns (``boolean``, ``Float64``, ``str``...): use it to
    convert text to another type. Missing rows stay missing.
    """
    codes, uniques = codes_and_uniques(column)
    mapped = func(uniques)
    values = pd.api.extensions.take(mapped.array, codes, allow_fill=True)
    return pd.Series(values, index=column.index, name=column.name)


def map_text(column: pd.Series, func: OnUniques) -> pd.Series:
    """``column`` with each distinct text replaced by ``func``'s result, in the same kind.

    A ``category`` is recoded: values that become equal merge into one category, and
    categories that become missing make their rows missing. ``str`` stays ``str``.
    """
    if not is_category(column):
        return spread(column, lambda u: func(u).astype("str"))
    categories = pd.Series(column.cat.categories, dtype="str")
    new_codes, new_categories = pd.factorize(func(categories).astype("str"))
    # Index -1 (a missing row) reads the appended -1, so it stays missing.
    remap = np.append(new_codes, -1).astype(np.int64)
    codes = remap[column.cat.codes.to_numpy()]
    recoded = pd.Categorical.from_codes(codes, categories=pd.Index(new_categories, dtype="str"))
    return pd.Series(recoded, index=column.index, name=column.name)


def normalized_codes(column: pd.Series) -> np.ndarray:
    """An integer per row that is equal for values equal but for case and spaces in text.

    What duplicate rows are compared on: comparing codes is faster than comparing texts, and
    the normalization runs once per distinct text.
    """
    if is_text(column):
        codes, uniques = codes_and_uniques(column)
        folded = uniques.str.casefold().str.strip().str.replace(r"\s+", " ", regex=True)
        new_codes, _ = pd.factorize(folded)
        return np.append(new_codes, -1)[codes]
    codes, _ = pd.factorize(column)
    return codes
