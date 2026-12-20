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
