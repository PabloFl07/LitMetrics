"""Elementary measures of one column: what its values are, and how they are counted.

The only place that decides which values a measure looks at (finite numbers, real dates, text by
its length) and how distinct ones are counted and binned. Profile, Compare, Cleaning and
Visualization build their tables and charts on these, so a column gives the same numbers on every
page; what each page keeps of them is its own (``columns`` describes a column for its type,
``clean.stats`` keeps what rules test and updates it after each operation, ``visualize.hints``
decides what a chart can use).

Counts read every row. ``sample_*`` functions take the non-missing values first and sample after
(R-P2): a sample of the rows of a sparse column could keep one value or none.
"""

import math
from collections.abc import Iterable

import numpy as np
import pandas as pd
from pandas.api import types as ptypes

from litmetrics.core.sampling import sample, sample_array


def finite_values(series: pd.Series) -> np.ndarray:
    """Finite, non-missing values of a numeric column, as a ``float64`` array."""
    values = series.to_numpy(dtype="float64", na_value=np.nan)
    return values[np.isfinite(values)]


def rounded(value: float, scale: float, decimals: int, digits: int) -> float:
    """``value`` with ``decimals`` decimals, or as many more as ``digits`` significant digits of
    ``scale`` need: two decimals are enough for a price and nothing for a column around 0.01."""
    if scale and math.isfinite(scale):
        decimals = max(decimals, digits - 1 - math.floor(math.log10(abs(scale))))
    return round(value, decimals)


def numeric_sample(series: pd.Series, n: int) -> np.ndarray:
    """Up to ``n`` random finite values of a numeric column (fixed seed).

    The quantiles of ``numeric_stats``, the histogram of ``numeric_bars`` and the outliers of
    ``outlier_values`` use this same sample, so they agree with each other.
    """
    return sample_array(finite_values(series), n)


def sample_values(series: pd.Series, n: int) -> pd.Series:
    """Up to ``n`` random non-missing values of a column (fixed seed).

    Missing values are dropped before sampling, not after: a sample of rows of a sparse column
    could keep one value or none, and every measure computed on it would be wrong.
    """
    return sample(series.dropna(), n)


def text_lengths(series: pd.Series) -> pd.Series:
    """Characters of each non-missing value."""
    return series.dropna().astype(str).str.len()


def datetime_values(series: pd.Series) -> pd.Series:
    """Non-missing values of a date column. Empty if the column is not ``datetime64``.

    Columns are converted when the file is loaded (``schema.apply_schema``), so a date column
    that is still text here could not be read as dates; it is not parsed again (R-L2).
    """
    if not ptypes.is_datetime64_any_dtype(series):
        return pd.Series([], dtype="datetime64[ns]")
    return series.dropna()


def value_counts(series: pd.Series) -> pd.Series:
    """Rows of each distinct value, as text, the most frequent first. Counted on every row."""
    counts = series.value_counts()
    # A category column also lists the categories that never appear.
    counts = counts[counts > 0]
    if not ptypes.is_string_dtype(counts.index):
        labels = counts.index.astype(str)
        # Values that look the same as text (1 and "1") are one value for the user. Usually
        # (categories, booleans, numbers) there is nothing to merge and relabelling is enough.
        counts = counts.set_axis(labels) if labels.is_unique else counts.groupby(labels).sum()
    return counts.sort_values(ascending=False, kind="stable")


def run_lengths(ordered: np.ndarray) -> np.ndarray:
    """Rows of each distinct value of ``ordered``, sorted numbers without NaN.

    Equal neighbours in a sorted array are copies of one value: no hash table (R-P4).
    """
    if ordered.size == 0:
        return np.zeros(0, dtype=np.int64)
    starts_value = np.empty(ordered.size, dtype=bool)
    starts_value[0] = True
    np.not_equal(ordered[1:], ordered[:-1], out=starts_value[1:])
    return np.diff(np.flatnonzero(starts_value), append=ordered.size)


def histogram(
    values: np.ndarray, bins: int, low: float, high: float
) -> tuple[list[int], list[float]]:
    """Counts and bin edges of ``values`` between ``low`` and ``high`` (values outside ignored)."""
    if values.size == 0:
        return [], []
    if low == high:
        # A single value: one bar, so the chart is not empty.
        return [int(np.count_nonzero(values == low))], [low, high]
    counts, edges = np.histogram(values, bins=bins, range=(low, high))
    return [int(c) for c in counts], [float(e) for e in edges]


def value_labels(values: Iterable[float]) -> tuple[str, ...]:
    """Short labels for distinct numbers, with as many digits as needed to tell them apart.

    ``,.4g`` alone writes 123451 and 123452 as "1.235e+05" both.
    """
    values = list(values)
    for digits in (4, 6, 10):
        labels = tuple(f"{v:,.{digits}g}" for v in values)
        if len(set(labels)) == len(labels):
            return labels
    return tuple(repr(v) for v in values)
