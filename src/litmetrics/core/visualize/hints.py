"""Which columns of a dataset can go in a chart (``column_hints``), which chart kinds it can
draw, and a reasonable first chart of each kind (``default_spec``).
"""

import datetime as dt
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from pandas.api import types as ptypes

from litmetrics.core.measures import finite_values, value_counts
from litmetrics.core.sampling import sample
from litmetrics.core.schema import Schema, SemanticType, is_row_number
from litmetrics.core.values import is_number
from litmetrics.core.visualize.limits import HintLimits
from litmetrics.core.visualize.spec import (
    AXIS_INTERVALS,
    CATEGORICAL,
    DATETIME,
    NUMERIC,
    Accepts,
    Agg,
    ChartKind,
    DataSpec,
    DateFilter,
    RangeFilter,
    RowFilter,
    ValuesFilter,
)

# Categorical columns with this many values or fewer read well as bars and colors.
_FEW_VALUES = 12
# A categorical column where one value has a larger share of the rows than this says little.
_DOMINANT_SHARE = 0.9
# Why the columns of these semantic types are never offered.
_NOT_CHARTED = {
    SemanticType.IDENTIFIER: "identifier",
    SemanticType.TEXT: "free text",
}
# Why a column without two different values is not offered.
_EMPTY, _CONSTANT = "no values", "constant"


# What a filter on a column offers: one type per type of filter.


@dataclass(frozen=True)
class Dates:
    """First and last day of a date column."""

    first: dt.date
    last: dt.date


@dataclass(frozen=True)
class Numbers:
    """Lowest and highest value of a column of numbers; ``integer`` ones step by 1."""

    low: float
    high: float
    integer: bool


@dataclass(frozen=True)
class Values:
    """Values of a column as text, the most frequent first. ``partial`` when they are only the
    most frequent ones of a sample (free text, identifiers): others exist and can be typed in."""

    listed: tuple[str, ...]
    partial: bool = False


type FilterOffer = Dates | Numbers | Values

# The filter each offer makes.
_FILTER_OF: dict[type, type[RowFilter]] = {
    Dates: DateFilter,
    Numbers: RangeFilter,
    Values: ValuesFilter,
}


@dataclass(frozen=True)
class ColumnHint:
    """What one column can do in the chart builder.

    Attributes:
        name: The column.
        semantic_type: Its type in the schema.
        left_out: Why it is not offered for a chart ("constant", "row number"...), or "".
        offer: What a row filter on it offers, or None when it has fewer than two values. Also
            for columns never offered for a chart (identifiers, free text, row numbers): rows
            can be picked by a column that is not drawn.
        distinct: Distinct values, for a categorical column offered.
        dominated: Whether one value is almost every row ("España" in 99% of rows): a chart of
            it is one bar.
    """

    name: str
    semantic_type: SemanticType
    left_out: str = ""
    offer: FilterOffer | None = None
    distinct: int = 0
    dominated: bool = False


@dataclass(frozen=True)
class ColumnHints:
    """The columns of a dataset as the chart builder sees them, in dataset order.

    Attributes:
        columns: Every column.
        best_pair: The two numeric columns with the highest absolute correlation, and it.
    """

    columns: tuple[ColumnHint, ...] = ()
    best_pair: tuple[str, str, float] | None = None

    def columns_for(self, accepts: Accepts) -> tuple[str, ...]:
        """Columns offered for a role that ``accepts`` those types, in dataset order."""
        return tuple(c.name for c in self.columns if not c.left_out and c.semantic_type in accepts)

    @property
    def numeric(self) -> tuple[str, ...]:
        """Numeric columns offered."""
        return self.columns_for(NUMERIC)

    @property
    def categorical(self) -> tuple[str, ...]:
        """Categorical and boolean columns offered."""
        return self.columns_for(CATEGORICAL)

    @property
    def datetime(self) -> tuple[str, ...]:
        """Date columns offered."""
        return self.columns_for(DATETIME)

    @property
    def ranked(self) -> tuple[str, ...]:
        """The categorical columns, best first, only to pick the first chart (``default_spec``):
        those with 2 to 12 values first (they read well as bars and colors), then by number of
        values; the dominated ones last.
        """
        found = [c for c in self.columns if c.name in self.categorical]
        found.sort(key=lambda c: (c.dominated, c.distinct > _FEW_VALUES, c.distinct))
        return tuple(c.name for c in found)

    @property
    def left_out(self) -> tuple[tuple[str, str], ...]:
        """Columns not offered and why."""
        return tuple((c.name, c.left_out) for c in self.columns if c.left_out)

    @property
    def filter_columns(self) -> tuple[str, ...]:
        """Columns a row filter can use."""
        return tuple(c.name for c in self.columns if c.offer is not None)

    def column(self, name: str) -> ColumnHint | None:
        return next((c for c in self.columns if c.name == name), None)

    def offer(self, name: str) -> FilterOffer | None:
        """What a filter on column ``name`` offers, or None if it cannot be filtered."""
        column = self.column(name)
        return column.offer if column is not None else None

    def accepts(self, row_filter: RowFilter) -> bool:
        """Whether ``row_filter`` is the kind of filter its column takes."""
        offer = self.offer(row_filter.column)
        return offer is not None and _FILTER_OF[type(offer)] is type(row_filter)


def column_hints(df: pd.DataFrame, schema: Schema, limits: HintLimits) -> ColumnHints:
    """The columns of ``df`` that can go in a chart. Cheap: one pass per column, once.

    Only leaves columns out, never ranks the selectors: a person knows which columns mean
    something (latitude, a postal code) better than any rule. Left out are columns with fewer
    than two values (constant, or all missing) and integer columns that count rows (1, 2, 3...,
    almost all distinct over a range as long as the column), which the schema does not mark as
    identifiers when their name has no "id".
    """
    columns = tuple(_hint(df[c.name], c.name, c.semantic_type, limits) for c in schema.columns)
    hints = ColumnHints(columns)
    return ColumnHints(columns, _best_pair(df, hints.numeric, limits))


def _hint(
    column: pd.Series, name: str, semantic_type: SemanticType, limits: HintLimits
) -> ColumnHint:
    """``ColumnHint`` of ``column``."""
    if semantic_type in _NOT_CHARTED:
        offer = _uncharted_offer(column, limits)
        return ColumnHint(name, semantic_type, _NOT_CHARTED[semantic_type], offer)
    if semantic_type in CATEGORICAL:
        counts = value_counts(column)
        if len(counts) < 2:
            return ColumnHint(name, semantic_type, _CONSTANT if len(counts) else _EMPTY)
        return ColumnHint(
            name, semantic_type, offer=Values(tuple(counts.index)), distinct=len(counts),
            dominated=bool(counts.iloc[0] > _DOMINANT_SHARE * counts.sum()),
        )  # fmt: skip
    # Cheaper than ``nunique``, and needed anyway for the filter.
    low, high = _ends(column)
    if pd.isna(low):
        return ColumnHint(name, semantic_type, _EMPTY)
    if low == high:
        return ColumnHint(name, semantic_type, _CONSTANT)
    if semantic_type is SemanticType.DATETIME:
        return ColumnHint(name, semantic_type, offer=Dates(low.date(), high.date()))
    # A row number is no axis, but a range of rows is a filter ("rows 1 to 1,000").
    counts_rows = is_row_number(column, float(low), float(high))
    return ColumnHint(
        name, semantic_type, "row number" if counts_rows else "", _numbers(column, low, high)
    )


def _ends(column: pd.Series) -> tuple[Any, Any]:
    """Lowest and highest value of ``column``, missing when it has none. Infinite numbers are not
    looked at: no axis and no slider can reach them."""
    low, high = column.min(), column.max()
    if is_number(column) and pd.notna(low) and np.isinf([float(low), float(high)]).any():
        finite = finite_values(column)
        return (finite.min(), finite.max()) if finite.size else (np.nan, np.nan)
    return low, high


def _numbers(column: pd.Series, low: float, high: float) -> Numbers:
    return Numbers(float(low), float(high), ptypes.is_integer_dtype(column))


def _uncharted_offer(column: pd.Series, limits: HintLimits) -> FilterOffer | None:
    """How a column never offered for a chart (identifier, free text) is filtered: by range when
    it holds numbers, else by the most frequent values of a sample. None when it has fewer than
    two values.

    Counting the values of a sample, not of the column: an id column of 3 M rows has 3 M of
    them, and the list only helps to pick; any value can be typed in.
    """
    if is_number(column):
        low, high = _ends(column)
        return _numbers(column, low, high) if low < high else None
    counts = value_counts(sample(column, limits.filter_sample))
    if len(counts) < 2:
        return None
    return Values(tuple(counts.index[: limits.filter_values]), partial=True)


def _best_pair(
    df: pd.DataFrame, numeric: Sequence[str], limits: HintLimits
) -> tuple[str, str, float] | None:
    """The two most correlated numeric columns, on a sample (R-P2). None if fewer than two."""
    if len(numeric) < 2:
        return None
    names = list(numeric[: limits.pair_columns])
    corr = sample(df[names], limits.correlation_sample).corr().abs().to_numpy(copy=True)
    np.fill_diagonal(corr, np.nan)
    if np.isnan(corr).all():
        return (names[0], names[1], 0.0)
    i, j = np.unravel_index(np.nanargmax(corr), corr.shape)
    return (names[int(i)], names[int(j)], float(corr[i, j]))


def available_kinds(hints: ColumnHints) -> tuple[ChartKind, ...]:
    """Chart kinds the dataset has columns for, in the order of ``ChartKind``."""
    return tuple(k for k in ChartKind if default_spec(k, hints) is not None)


def default_spec(kind: ChartKind, hints: ColumnHints) -> DataSpec | None:
    """A reasonable first chart of ``kind``, or None if the dataset has no columns for it.

    Only the starting point when a kind is opened: the person changes it from there.
    """
    num, cat, dates = hints.numeric, hints.ranked, hints.datetime
    first_num = num[0] if num else None
    match kind:
        case ChartKind.BAR if cat:
            return DataSpec(kind, x=cat[0])
        case ChartKind.BAR if num:
            return DataSpec(kind, x=num[0], bins=AXIS_INTERVALS)
        case ChartKind.LINE if dates:
            agg = Agg.MEAN if first_num else Agg.COUNT
            return DataSpec(kind, x=dates[0], value=first_num, agg=agg)
        case ChartKind.LINE if len(num) >= 2:
            return DataSpec(kind, x=num[0], value=num[1], agg=Agg.MEAN, bins=AXIS_INTERVALS)
        case ChartKind.HISTOGRAM if num or dates:
            return DataSpec(kind, x=(num or dates)[0])
        case ChartKind.SCATTER if hints.best_pair:
            a, b, _ = hints.best_pair
            return DataSpec(kind, x=a, y=b)
        case ChartKind.BOXPLOT if num:
            best = hints.column(cat[0]) if cat else None
            group = best.name if best is not None and best.distinct <= _FEW_VALUES else None
            return DataSpec(kind, value=num[0], x=group)
        case ChartKind.PIE if cat:
            return DataSpec(kind, x=cat[0])
        case ChartKind.HEATMAP if len(cat) >= 2:
            return DataSpec(kind, x=cat[0], y=cat[1])
    return None
