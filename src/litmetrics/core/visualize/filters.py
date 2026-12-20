"""Row filters applied to a dataset: whether one fits it, and the rows that pass (R-V8)."""

from collections.abc import Collection, Sequence
from typing import Any

import numpy as np
import pandas as pd
from pandas.api import types as ptypes

from litmetrics.core.values import is_number
from litmetrics.core.visualize.spec import DateFilter, RangeFilter, RowFilter, ValuesFilter


def check_filter(df: pd.DataFrame, f: RowFilter) -> None:
    """Raise if filter ``f`` cannot apply to ``df``.

    Raises:
        ValueError: Its column does not exist or is not of the type the filter compares.
    """
    if f.column not in df.columns:
        raise ValueError(f"There is no column {f.column!r} to filter.")
    column = df[f.column]
    if isinstance(f, DateFilter) and not ptypes.is_datetime64_any_dtype(column):
        raise ValueError(f"{f.column!r} has no dates to filter by.")
    if isinstance(f, RangeFilter) and not is_number(column):
        raise ValueError(f"{f.column!r} has no numbers to filter by.")


def filter_mask(df: pd.DataFrame, filters: Sequence[RowFilter]) -> np.ndarray:
    """Rows of ``df`` that pass every filter. A missing value never passes a filter on it.

    Each mask has the length of the dataset: it is built here and dropped by the caller once
    the rows are picked, never cached (R-V8).
    """
    keep = np.ones(len(df), dtype=bool)
    for f in filters:
        column = df[f.column]
        match f:
            case DateFilter(start=start, end=end):
                # Whole last day: before the next midnight.
                after = None if end is None else pd.Timestamp(end) + pd.Timedelta(days=1)
                if start is not None:
                    keep &= _true(column >= pd.Timestamp(start))
                if after is not None:
                    keep &= _true(column < after)
            case RangeFilter(low=low, high=high):
                if low is not None:
                    keep &= _true(column >= low)
                if high is not None:
                    keep &= _true(column <= high)
            case ValuesFilter(values=values):
                keep &= column.isin(_kept_values(column, values)).to_numpy(dtype=bool)
    return keep


def _true(comparison: pd.Series) -> np.ndarray:
    """``comparison`` as a mask where a missing value is not True."""
    return comparison.to_numpy(dtype=bool, na_value=False)


def _kept_values(column: pd.Series, values: tuple[str, ...]) -> Collection[Any]:
    """The values of ``column`` whose text is one of ``values``."""
    if ptypes.is_string_dtype(column) and not isinstance(column.dtype, pd.CategoricalDtype):
        # Text is its own label: no need to list the distinct values of an id column with
        # millions of them.
        return values
    # Compares the few distinct values as text, not every row.
    wanted = set(values)
    return [v for v in column.dropna().unique() if str(v) in wanted]
