"""One common column compared in detail: one result type per way of comparing it."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from litmetrics.core import columns, measures
from litmetrics.core.compare.distances import (
    KsResult,
    SharedValues,
    cumulative_share,
    ks_distance,
    shared_values,
)
from litmetrics.core.compare.side import Side
from litmetrics.core.compare.structure import Method, ValueKind, method_of
from litmetrics.core.compare.table import relative_change

# Measures of the table of one column: key of ``columns.numeric_stats`` -> label.
_MEASURES: dict[str, str] = {
    "mean": "Mean",
    "median": "Median",
    "std": "Std. dev.",
    "min": "Min",
    "max": "Max",
}
# Percentiles of the Quantiles chart.
_QUANTILES: dict[str, str] = {
    "p5": "p5",
    "q1": "p25",
    "median": "p50",
    "q3": "p75",
    "p95": "p95",
}


@dataclass(frozen=True)
class DetailSize:
    """How much the detail of a column returns: aggregates, never rows (R-V2).

    Attributes:
        bins: Bins of the histogram, the same edges for A and B.
        cdf_points: Points of each cumulative curve.
        categories: Categories listed; the rest are only counted.
    """

    bins: int
    cdf_points: int
    categories: int


@dataclass(frozen=True)
class MeasureChange:
    """One measure in A and in B.

    Attributes:
        key: Its name in ``columns.numeric_stats``.
        label: Its name for the user.
        a: Its value in A.
        b: Its value in B.
    """

    key: str
    label: str
    a: float
    b: float

    @property
    def diff(self) -> float:
        return self.b - self.a

    @property
    def change(self) -> float:
        """Change relative to A (``relative_change``)."""
        return relative_change(self.a, self.b)


@dataclass(frozen=True)
class DistributionComparison:
    """A column compared by its distribution: numbers, dates or text lengths.

    Every tuple of shares is empty when neither side has values.

    Attributes:
        name: The column.
        value_kind: What the values are.
        gap: The KS distance and where it is.
        measures: Mean, median, std. dev., min and max.
        quantiles: p5, p25, p50, p75 and p95.
        hist_edges: Edges of the bins of the histogram, the same for A and B.
        hist_a: Share of the values of A in each bin (adds up to 1).
        hist_b: Same for B.
        cdf_x: Points where the cumulative shares are given.
        cdf_a: Share of the values of A at or below each point.
        cdf_b: Same for B.
    """

    name: str
    value_kind: ValueKind
    gap: KsResult
    measures: tuple[MeasureChange, ...]
    quantiles: tuple[MeasureChange, ...]
    hist_edges: tuple[float, ...]
    hist_a: tuple[float, ...]
    hist_b: tuple[float, ...]
    cdf_x: tuple[float, ...]
    cdf_a: tuple[float, ...]
    cdf_b: tuple[float, ...]


@dataclass(frozen=True, eq=False)
class CategoryComparison:
    """A column compared by the share of each category.

    Attributes:
        name: The column.
        table: ``category``, ``pct_a``, ``pct_b`` (% of the non-missing values) and
            ``change_pp`` (B - A in percentage points), the most common categories first.
        others: Categories left out of ``table``.
    """

    name: str
    table: pd.DataFrame
    others: int


@dataclass(frozen=True)
class IdentifierComparison:
    """A column compared by the values both sides have."""

    name: str
    ids: SharedValues


type ColumnComparison = DistributionComparison | CategoryComparison | IdentifierComparison


def compare_column(a: Side, b: Side, name: str, size: DetailSize) -> ColumnComparison:
    """What the detail of common column ``name`` shows, for the way it is compared."""
    method = method_of(name, a.schema, b.schema)
    if method.value_kind is not None:
        return _distributions(a, b, name, method, size)
    if method is Method.IDENTIFIERS:
        return IdentifierComparison(name, shared_values(a.df[name], b.df[name]))
    table, others = category_shares(a.counts(name), b.counts(name), size.categories)
    return CategoryComparison(name, table, others)


def _distributions(
    a: Side, b: Side, name: str, method: Method, size: DetailSize
) -> DistributionComparison:
    kind = method.value_kind
    values_a, values_b = a.values(name, kind), b.values(name, kind)
    stats_a, stats_b = _stats(a, name, method), _stats(b, name, method)
    edges, hist_a, hist_b = shared_histogram(values_a, values_b, size.bins)
    cdf_x, cdf_a, cdf_b = cumulative_shares(values_a, values_b, size.cdf_points)
    return DistributionComparison(
        name, kind, ks_distance(values_a, values_b),
        _measured(stats_a, stats_b, _MEASURES), _measured(stats_a, stats_b, _QUANTILES),
        edges, hist_a, hist_b, cdf_x, cdf_a, cdf_b,
    )  # fmt: skip


def _stats(side: Side, name: str, method: Method) -> pd.Series:
    """Measures of a column of one side, with the definitions of ``columns.numeric_stats``:
    numbers have theirs already; dates and lengths are measured on the values compared."""
    if method is Method.NUMBERS:
        return side.stats_of(name)
    frame = pd.DataFrame({name: side.values(name, method.value_kind)})
    return columns.numeric_stats(frame, (name,), side.kept.sample_rows).iloc[0]


def _measured(a: pd.Series, b: pd.Series, labels: dict[str, str]) -> tuple[MeasureChange, ...]:
    return tuple(MeasureChange(k, label, float(a[k]), float(b[k])) for k, label in labels.items())


def shared_histogram(
    a: np.ndarray, b: np.ndarray, bins: int
) -> tuple[tuple[float, ...], tuple[float, ...], tuple[float, ...]]:
    """Edges of ``bins`` bins over the values of both sides, and the share of each side per bin.

    The same edges for A and B, from the lowest to the highest value of either, so the bars
    can be drawn on top of each other. No bins when both sides are empty.
    """
    both = np.concatenate([a, b])
    if both.size == 0:
        return (), (), ()
    low, high = float(both.min()), float(both.max())
    counts_a, edges = measures.histogram(a, bins, low, high) if a.size else ([], [])
    counts_b, edges_b = measures.histogram(b, bins, low, high) if b.size else ([], [])
    edges = edges or edges_b
    return (
        tuple(edges),
        _shares(counts_a, a.size, len(edges) - 1),
        _shares(counts_b, b.size, len(edges) - 1),
    )


def _shares(counts: list[int], total: int, n_bins: int) -> tuple[float, ...]:
    """``counts`` as shares of ``total``; zeros when the side has no values."""
    return tuple(c / total for c in counts) if total else (0.0,) * n_bins


def cumulative_shares(
    a: np.ndarray, b: np.ndarray, points: int
) -> tuple[tuple[float, ...], tuple[float, ...], tuple[float, ...]]:
    """``points`` values evenly spread over both sides, and the share of A and of B (sorted) at
    or below each one. Empty when both sides are; a side with no values stays at 0.
    """
    both = np.concatenate([a, b])
    if both.size == 0:
        return (), (), ()
    grid = np.linspace(both.min(), both.max(), points)
    return (
        tuple(grid.tolist()),
        tuple(cumulative_share(a, grid).tolist()),
        tuple(cumulative_share(b, grid).tolist()),
    )


def category_shares(counts_a: pd.Series, counts_b: pd.Series, top: int) -> tuple[pd.DataFrame, int]:
    """Share of each category in A and in B, the ``top`` largest in either side first.

    A category missing from one side has 0 there. Shares are % of the non-missing values.

    Returns:
        ``category``, ``pct_a``, ``pct_b`` and ``change_pp`` (B - A, percentage points), and
        how many categories were left out.
    """

    def pct(counts: pd.Series) -> pd.Series:
        total = counts.sum()
        return counts / total * 100 if total else counts.astype(float)

    pct_a, pct_b = pct(counts_a).align(pct(counts_b), fill_value=0.0)
    table = pd.DataFrame(
        {
            "category": pct_a.index.astype(str),
            "pct_a": pct_a.to_numpy(dtype=float),
            "pct_b": pct_b.to_numpy(dtype=float),
        }
    )
    table = table.assign(
        change_pp=table["pct_b"] - table["pct_a"],
        largest=np.maximum(table["pct_a"], table["pct_b"]),
    )
    # Stable on the category name, so ties always come out in the same order.
    table = table.sort_values(["largest", "category"], ascending=[False, True], kind="stable")
    shown = table.head(top).drop(columns="largest").reset_index(drop=True)
    return shown, len(table) - len(shown)
