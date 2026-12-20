"""Small charts of one column, already aggregated: ``Bars`` and how each type gets its own."""

from dataclasses import dataclass
from itertools import pairwise

import numpy as np
import pandas as pd

from litmetrics.core import measures
from litmetrics.core.sampling import sample


@dataclass(frozen=True)
class Bars:
    """Data of a small bar chart, already aggregated.

    Attributes:
        counts: Height of each bar.
        labels: Label of each bar: a value, or a range such as ``"10 to 12.5"``.
        per_value: True if each bar is one value (short labels), False if it is a range.
        edges: Numeric columns only, to place a value on the chart (``bar_index``): the value
            of each bar if ``per_value``, else the bin edges (one more than ``counts``).
    """

    counts: tuple[int, ...] = ()
    labels: tuple[str, ...] = ()
    per_value: bool = False
    edges: tuple[float, ...] = ()


def bar_index(bars: Bars, value: float) -> int | None:
    """Position of the bar where ``value`` falls, or None if it is outside the chart.

    With one bar per value, the bar of the closest value. Without ``edges``, always None.
    """
    if not bars.edges or pd.isna(value):
        return None
    edges = np.asarray(bars.edges)
    if bars.per_value:
        return int(np.abs(edges - value).argmin())
    if not edges[0] <= value <= edges[-1]:
        return None
    # The last bin includes its right edge, as in np.histogram.
    return int(min(np.searchsorted(edges, value, side="right") - 1, len(bars.counts) - 1))


def numeric_bars(
    series: pd.Series, stats: pd.Series, unique: int, bins: int, sample_rows: int
) -> Bars:
    """Bars of the distribution of a numeric column.

    With at most ``bins`` distinct values (counts, ratings, codes), one bar per value, outliers
    included, counted on every row. Otherwise a histogram of the sample between the whiskers:
    outliers are left out so they do not flatten the bars.

    Args:
        stats: The row of ``numeric_stats`` for this column.
        unique: Distinct values of the column (from ``BaseProfile``), to choose between both.
    """
    if unique <= bins:
        values, counts = np.unique(measures.finite_values(series), return_counts=True)
        return Bars(
            tuple(int(c) for c in counts),
            measures.value_labels(values.tolist()),
            per_value=True,
            edges=tuple(float(v) for v in values),
        )
    values = measures.numeric_sample(series, sample_rows)
    heights, edges = measures.histogram(values, bins, stats["whisker_low"], stats["whisker_high"])
    labels = [f"{a:,.4g} to {b:,.4g}" for a, b in pairwise(edges)]
    return Bars(tuple(heights), tuple(labels), edges=tuple(edges))


def outlier_values(
    series: pd.Series, stats: pd.Series, limit: int, sample_rows: int
) -> list[float]:
    """Up to ``limit`` outliers of the sample, the most extreme first (R-P2, R-V2)."""
    values = measures.numeric_sample(series, sample_rows)
    outside = values[(values < stats["whisker_low"]) | (values > stats["whisker_high"])]
    # Stable, so equal distances keep the order of the sample.
    order = np.argsort(-np.abs(outside - stats["median"]), kind="stable")[:limit]
    return [float(v) for v in outside[order]]


def top_bars(counts: pd.Series, k: int) -> tuple[Bars, int, int]:
    """Bars of the ``k`` most frequent values, and the distinct values and rows left out, from
    the output of ``measures.value_counts``.

    The rest is not a bar: it usually adds up to far more rows than any single value and would
    flatten the others.
    """
    top, rest = counts.head(k), counts.iloc[k:]
    bars = Bars(tuple(int(c) for c in top), tuple(str(v) for v in top.index), True)
    return bars, len(rest), int(rest.sum())


def datetime_bars(series: pd.Series, bins: int, sample_rows: int) -> Bars:
    """Rows over time: histogram of the sample between the first and the last date."""
    values = measures.datetime_values(series)
    if values.empty:
        return Bars()
    # Integers in the unit the column is stored in (s, ms, us or ns), never converted to ns:
    # placeholder dates such as 9999-12-31 or 0001-01-01 only fit in the coarser units.
    unit = values.dt.unit
    ticks = values.astype("int64")
    # Exact bounds, so the chart spans the whole column; the heights come from the sample.
    low, high = float(ticks.min()), float(ticks.max())
    counts, edges = measures.histogram(sample(ticks, sample_rows).to_numpy(), bins, low, high)
    dates = [pd.Timestamp(np.datetime64(round(e), unit)) for e in edges]
    labels = [f"{a:%Y-%m-%d} to {b:%Y-%m-%d}" for a, b in pairwise(dates)]
    return Bars(tuple(counts), tuple(labels))


def text_bars(series: pd.Series, bins: int, sample_rows: int) -> Bars:
    """Histogram of the length of the values, on the sample."""
    lengths = measures.text_lengths(measures.sample_values(series, sample_rows))
    if lengths.empty:
        return Bars()
    counts, edges = measures.histogram(
        lengths.to_numpy(), bins, float(lengths.min()), float(lengths.max())
    )
    labels = [f"{a:.0f} to {b:.0f}" for a, b in pairwise(edges)]
    return Bars(tuple(counts), tuple(labels))
