"""One column in detail, for the column inspector: its measures and the data of its charts."""

from collections.abc import Mapping
from dataclasses import dataclass, field

import pandas as pd

from litmetrics.core import measures
from litmetrics.core.columns.bars import (
    Bars,
    datetime_bars,
    numeric_bars,
    outlier_values,
    text_bars,
    top_bars,
)
from litmetrics.core.columns.tables import (
    CATEGORICAL_TYPES,
    DATE_TYPES,
    NUMERIC_TYPES,
    TEXT_STATS_COLUMNS,
    TOP_K,
    categorical_stats,
    datetime_stats,
    numeric_stats,
    spelling_variants,
    text_row,
)
from litmetrics.core.profile import BaseProfile
from litmetrics.core.sampling import positions
from litmetrics.core.schema import SemanticType

# Bars of the histograms of a single column.
DETAIL_BINS = 30


@dataclass(frozen=True)
class DetailLimits:
    """How much of a column its detail looks at and returns.

    Attributes:
        sample_rows: Values sampled for quantiles, histograms and text lengths (R-P2).
        outliers: Most outliers returned for a numeric column, to keep the chart light (R-V2).
        examples: Example values returned for text and identifier columns.
    """

    sample_rows: int
    outliers: int
    examples: int


@dataclass(frozen=True, eq=False)
class ColumnDetail:
    """Chart data of one column, for the inspector of the Columns tab.

    Attributes:
        bars: Main chart: values or histogram (numeric), most common values (categorical),
            rows over time (dates) or length of the values (text).
        outliers: Numeric only: the most extreme outliers, to draw as dots.
        variants: Categorical only: values written in different ways (``quality.spelling_groups``).
        examples: Text only: a few values with their length (``value``, ``length``).
        other_values: Categorical only: distinct values left out of ``bars``.
        other_rows: Categorical only: rows with those values.
    """

    bars: Bars = field(default_factory=Bars)
    outliers: tuple[float, ...] = ()
    variants: tuple[tuple[str, ...], ...] = ()
    examples: pd.DataFrame | None = None
    other_values: int = 0
    other_rows: int = 0


def inspect_column(
    df: pd.DataFrame,
    name: str,
    kind: SemanticType,
    base: BaseProfile,
    limits: DetailLimits,
    *,
    unparsed: Mapping[str, int],
    now: pd.Timestamp | None,
) -> tuple[pd.DataFrame, ColumnDetail]:
    """Measures and chart data of column ``name``, for the column inspector.

    Only that column is computed: the row is the same as in the table of its type, without
    describing every column of that type.

    Args:
        base: Output of ``profile.base_profile(df)``.
        unparsed: ``LoadedDataset.unparsed``, for numeric and date columns.
        now: Date columns only: see ``datetime_stats``.

    Returns:
        The one-row table of the type of the column (a row of ``numeric_stats``,
        ``categorical_stats``, ``datetime_stats`` or ``text_stats``) and its chart data.
    """
    series = df[name]
    if kind in NUMERIC_TYPES:
        table = numeric_stats(df, (name,), limits.sample_rows, unparsed=unparsed)
        unique = int(base.by_column.loc[name, "unique"])
        return table, _numeric_detail(series, table.iloc[0], unique, limits)
    if kind in CATEGORICAL_TYPES:
        return categorical_stats(df, (name,)), _categorical_detail(series)
    if kind in DATE_TYPES:
        bars = datetime_bars(series, DETAIL_BINS, limits.sample_rows)
        return datetime_stats(df, (name,), unparsed, now), ColumnDetail(bars=bars)
    row = text_row(series, kind, base, limits.sample_rows)
    return pd.DataFrame([row], columns=TEXT_STATS_COLUMNS), ColumnDetail(
        bars=text_bars(series, DETAIL_BINS, limits.sample_rows),
        examples=text_examples(series, limits.examples),
    )


def _numeric_detail(
    series: pd.Series, stats: pd.Series, unique: int, limits: DetailLimits
) -> ColumnDetail:
    return ColumnDetail(
        bars=numeric_bars(series, stats, unique, DETAIL_BINS, limits.sample_rows),
        outliers=tuple(outlier_values(series, stats, limits.outliers, limits.sample_rows)),
    )


def _categorical_detail(series: pd.Series) -> ColumnDetail:
    # One count for the bars and the variants.
    counts = measures.value_counts(series)
    bars, other_values, other_rows = top_bars(counts, TOP_K)
    return ColumnDetail(
        bars=bars,
        variants=tuple(tuple(g) for g in spelling_variants(counts)),
        other_values=other_values,
        other_rows=other_rows,
    )


def text_examples(series: pd.Series, n: int) -> pd.DataFrame:
    """``n`` random values (fixed seed) and their length, as ``value`` and ``length`` (R-P7)."""
    # Pick first and convert after: converting a whole column to text is slow.
    values = series.dropna()
    picked = values.iloc[positions(len(values), min(n, len(values)))].astype(str)
    return pd.DataFrame({"value": picked.to_numpy(), "length": picked.str.len().to_numpy()})
