"""Two datasets compared: which columns they share, and how much each shared column changed.

A is the reference and B the dataset compared with it. Each common column gets one distance
from 0 (same values) to 1 (nothing in common), measured for its semantic type:

| Type | Distance |
|---|---|
| Numeric | Kolmogorov-Smirnov (KS): largest gap between the cumulative shares of A and B |
| Date | KS over the dates as seconds |
| Categorical, boolean | Total variation distance (TVD): share of rows that would have to change |
| Text | KS over the length of the values ("length only": the words are not compared) |
| Identifier | Share of the distinct values that are not in both (1 - Jaccard) |

Both KS and TVD read as "share of the values that moved", so one pair of thresholds gives the
verdict of every column (``verdict``). A column whose type differs between A and B is compared
as categorical: the values as text.

Built for large datasets (docs/performance.md):
- KS runs on a sample of up to ``sample_rows`` finite values per side (R-P2), the same sample
  as Profile's quantiles (``columns.numeric_sample``): sampling moves KS by less than 0.01.
- Numeric measures (mean, quantiles...) come from ``columns.numeric_stats``, so Compare and
  Profile give the same numbers for the same column.
- Categories are counted on every row, once per column (``columns.value_counts``).
- KS sorts numpy arrays, which releases the GIL: ``compare_columns`` runs it one column per
  thread (R-P8).
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import pandas as pd

from litmetrics.core import columns as cols
from litmetrics.core.parallel import map_columns
from litmetrics.core.sampling import sample_array
from litmetrics.core.schema import Schema, SemanticType

type Verdict = Literal["Same", "Small change", "Large change"]
# What the values compared by KS are, so the page can write them: numbers, dates as seconds,
# or lengths of text in characters.
type ValueKind = Literal["number", "date", "length"]

VERDICTS: tuple[Verdict, ...] = ("Same", "Small change", "Large change")

# Name of the measure of each type, as the page shows it ("compared with KS").
METHODS: dict[SemanticType, str] = {
    SemanticType.NUMERIC: "KS",
    SemanticType.DATETIME: "KS",
    SemanticType.CATEGORICAL: "TVD",
    SemanticType.BOOLEAN: "TVD",
    SemanticType.TEXT: "KS on lengths",
    SemanticType.IDENTIFIER: "shared values",
}
# Types compared with KS, and what their values are.
KS_TYPES: dict[SemanticType, ValueKind] = {
    SemanticType.NUMERIC: "number",
    SemanticType.DATETIME: "date",
    SemanticType.TEXT: "length",
}
# Measures of the matrix view: the key of ``columns.numeric_stats`` and the name of the column
# of ``compare_columns`` with the relative change of B.
CHANGE_MEASURES: dict[str, str] = {
    "mean": "mean_change",
    "median": "median_change",
    "std": "std_change",
    "p95": "p95_change",
}
# Measures of the table of one column (``measure_table``): key of ``numeric_stats`` and label.
TABLE_MEASURES: dict[str, str] = {
    "mean": "Mean",
    "median": "Median",
    "std": "Std. dev.",
    "min": "Min",
    "max": "Max",
}
# Percentiles of the Quantiles chart: key of ``numeric_stats`` and label.
QUANTILES: dict[str, str] = {
    "p5": "p5",
    "q1": "p25",
    "median": "p50",
    "q3": "p75",
    "p95": "p95",
}

COMPARE_COLUMNS = [
    "column", "semantic_type", "compared_as", "method", "distance", "verdict",
    *CHANGE_MEASURES.values(),
]  # fmt: skip


@dataclass(frozen=True)
class Structure:
    """Columns of A and B, by where they are.

    Attributes:
        common: Columns in both, in the order of A.
        only_a: Columns of A missing from B, in the order of A.
        only_b: Columns of B missing from A, in the order of B.
    """

    common: tuple[str, ...]
    only_a: tuple[str, ...]
    only_b: tuple[str, ...]


@dataclass(frozen=True)
class KsResult:
    """Kolmogorov-Smirnov distance between two sets of values, and where it is measured.

    Attributes:
        distance: Largest gap between the cumulative shares of A and B, from 0 to 1.
        at: Value where that gap is (the first one, on ties). NaN when a side has no values.
        share_a: Share of the values of A at or below ``at``.
        share_b: Same for B.
    """

    distance: float
    at: float
    share_a: float
    share_b: float


@dataclass(frozen=True, eq=False)
class ColumnComparison:
    """Everything the page shows about one common column, for its type.

    Distributions (KS types) fill ``measures``, ``quantiles``, ``hist_*``, ``cdf_*`` and
    ``gap``; categories (TVD) fill ``categories``; identifiers fill ``distinct_*`` and
    ``shared``. The rest keep their empty defaults.

    Attributes:
        name: The column.
        compared_as: Type it was compared as (``comparison_type``).
        method: Name of the measure (``METHODS``).
        distance: From 0 to 1, as in ``compare_columns``.
        value_kind: KS types only: what the values are (numbers, dates as seconds, lengths).
        measures: Mean, median, std. dev., min and max as ``measure``, ``a``, ``b``, ``diff``
            (B - A) and ``change`` (relative to A, NaN when A is 0).
        quantiles: p5, p25, p50, p75 and p95, with the same columns.
        hist_edges: Edges of the bins of the histogram, the same for A and B.
        hist_a: Share of the values of A in each bin (adds up to 1).
        hist_b: Same for B.
        cdf_x: Points where the cumulative shares are given.
        cdf_a: Share of the values of A at or below each point.
        cdf_b: Same for B.
        gap: The KS distance and where it is.
        categories: ``category``, ``pct_a``, ``pct_b`` (% of the non-missing values) and
            ``change_pp`` (B - A in percentage points), the most common categories first.
        other_categories: Categories left out of ``categories``.
        distinct_a: Identifiers: distinct values of A.
        distinct_b: Distinct values of B.
        shared: Distinct values in both.
    """

    name: str
    compared_as: SemanticType
    method: str
    distance: float
    value_kind: ValueKind | None = None
    measures: pd.DataFrame | None = None
    quantiles: pd.DataFrame | None = None
    hist_edges: tuple[float, ...] = ()
    hist_a: tuple[float, ...] = ()
    hist_b: tuple[float, ...] = ()
    cdf_x: tuple[float, ...] = ()
    cdf_a: tuple[float, ...] = ()
    cdf_b: tuple[float, ...] = ()
    gap: KsResult | None = None
    categories: pd.DataFrame | None = None
    other_categories: int = 0
    distinct_a: int = 0
    distinct_b: int = 0
    shared: int = 0


# Structure and verdict


def compare_structure(schema_a: Schema, schema_b: Schema) -> Structure:
    """Columns in both datasets and in only one of them."""
    names_a = [c.name for c in schema_a.columns]
    names_b = [c.name for c in schema_b.columns]
    in_a, in_b = set(names_a), set(names_b)
    return Structure(
        common=tuple(n for n in names_a if n in in_b),
        only_a=tuple(n for n in names_a if n not in in_b),
        only_b=tuple(n for n in names_b if n not in in_a),
    )


def comparison_type(type_a: SemanticType, type_b: SemanticType) -> SemanticType:
    """Type a common column is compared as: its type if both sides agree, else categorical.

    A column whose type changed ("yes" / "no" written as 1 / 0) holds other values: compared
    as text categories, the change shows as a large distance.
    """
    return type_a if type_a is type_b else SemanticType.CATEGORICAL


def verdict(distance: float, same_below: float, large_above: float) -> Verdict:
    """ "Same" below ``same_below``, "Large change" above ``large_above``, else "Small change"."""
    if distance < same_below:
        return "Same"
    if distance > large_above:
        return "Large change"
    return "Small change"


# Distances


def ks_distance(a: np.ndarray, b: np.ndarray) -> KsResult:
    """Two-sample Kolmogorov-Smirnov distance between the values ``a`` and ``b`` (no NaN).

    0 when both are empty, 1 when only one is.
    """
    nan = float("nan")
    if a.size == 0 or b.size == 0:
        return KsResult(0.0 if a.size == b.size else 1.0, nan, nan, nan)
    a, b = np.sort(a), np.sort(b)
    # The gap can only change at a value of A or B: measuring there finds the largest one.
    points = np.concatenate([a, b])
    share_a = np.searchsorted(a, points, side="right") / a.size
    share_b = np.searchsorted(b, points, side="right") / b.size
    gaps = np.abs(share_a - share_b)
    # The lowest point with the largest gap, so ties always give the same answer.
    top = gaps.max()
    i = int(np.flatnonzero(gaps == top)[np.argmin(points[gaps == top])])
    return KsResult(float(top), float(points[i]), float(share_a[i]), float(share_b[i]))


def tvd(counts_a: pd.Series, counts_b: pd.Series) -> float:
    """Total variation distance between two counts of values (``columns.value_counts``).

    Half the sum of the differences of the shares: the share of rows that would have to
    change for B to look like A. 0 when both are empty, 1 when only one is.
    """
    total_a, total_b = counts_a.sum(), counts_b.sum()
    if not total_a or not total_b:
        return 0.0 if total_a == total_b else 1.0
    share_a, share_b = (counts_a / total_a).align(counts_b / total_b, fill_value=0.0)
    return float(np.abs(share_a - share_b).sum() / 2)


def shared_values(a: pd.Series, b: pd.Series) -> tuple[int, int, int]:
    """Distinct non-missing values of ``a`` and ``b``, and how many are in both.

    Values are compared as text when the two columns are stored differently (ids read as
    numbers in one file and as text in the other).
    """
    distinct_a, distinct_b = pd.unique(a.dropna()), pd.unique(b.dropna())
    if a.dtype != b.dtype:
        distinct_a, distinct_b = distinct_a.astype(str), distinct_b.astype(str)
    shared = int(pd.Index(distinct_a).isin(distinct_b).sum())
    return len(distinct_a), len(distinct_b), shared


def _shared_distance(distinct_a: int, distinct_b: int, shared: int) -> float:
    """1 - Jaccard: share of the distinct values of A and B that are only in one of them."""
    union = distinct_a + distinct_b - shared
    return 1.0 - shared / union if union else 0.0


def compared_values(series: pd.Series, kind: ValueKind, sample_rows: int) -> np.ndarray:
    """Values of a column that KS compares, as ``float64``, from a sample of up to
    ``sample_rows`` of them (R-P2): finite numbers, dates as seconds, or text lengths.
    """
    if kind == "number":
        return cols.numeric_sample(series, sample_rows)
    if kind == "date":
        return sample_array(_seconds(series), sample_rows)
    return cols.text_lengths(cols.sample_values(series, sample_rows)).to_numpy(dtype="float64")


def _seconds(series: pd.Series) -> np.ndarray:
    """Non-missing dates of a column as seconds since 1970, in UTC when they have a timezone.

    In seconds, not nanoseconds: placeholder dates (9999-12-31) only fit in coarse units.
    """
    values = cols.datetime_values(series)
    if values.empty:
        return np.array([], dtype="float64")
    if values.dt.tz is not None:
        values = values.dt.tz_convert("UTC").dt.tz_localize(None)
    return values.dt.as_unit("s").astype("int64").to_numpy(dtype="float64")


# Every common column


def compare_columns(
    df_a: pd.DataFrame,
    df_b: pd.DataFrame,
    schema_a: Schema,
    schema_b: Schema,
    names: Sequence[str],
    *,
    sample_rows: int,
    same_below: float,
    large_above: float,
    workers: int = 1,
) -> pd.DataFrame:
    """Distance, verdict and change of the key measures of each column of ``names``.

    Args:
        names: Columns in both datasets (``Structure.common``).
        sample_rows: Values sampled per side for KS and the quantiles.
        same_below: Threshold of "Same" (``verdict``).
        large_above: Threshold of "Large change".
        workers: Threads for KS, one column each. Same result.

    Returns:
        One row per column, the most changed first (``COMPARE_COLUMNS``): ``semantic_type``
        is the type in A, ``compared_as`` the type it was compared as, and ``*_change`` the
        change of B relative to A of the mean, median, std. dev. and p95 (numeric columns only,
        NaN for the rest and where A is 0).
    """
    kinds = {n: comparison_type(schema_a.type_of(n), schema_b.type_of(n)) for n in names}
    numeric = [n for n in names if kinds[n] is SemanticType.NUMERIC]
    stats_a = cols.numeric_stats(df_a, numeric, sample_rows, workers).set_index("column")
    stats_b = cols.numeric_stats(df_b, numeric, sample_rows, workers).set_index("column")

    def distance(name: str) -> float:
        kind = kinds[name]
        a, b = df_a[name], df_b[name]
        if kind in KS_TYPES:
            value_kind = KS_TYPES[kind]
            return ks_distance(
                compared_values(a, value_kind, sample_rows),
                compared_values(b, value_kind, sample_rows),
            ).distance
        if kind is SemanticType.IDENTIFIER:
            return _shared_distance(*shared_values(a, b))
        return tvd(cols.value_counts(a), cols.value_counts(b))

    distances = map_columns(distance, names, workers)
    rows = []
    for name, d in zip(names, distances, strict=True):
        kind = kinds[name]
        changes = {
            change: (
                relative_change(stats_a.loc[name, key], stats_b.loc[name, key])
                if name in stats_a.index
                else float("nan")
            )
            for key, change in CHANGE_MEASURES.items()
        }
        rows.append(
            {
                "column": name,
                "semantic_type": schema_a.type_of(name).value,
                "compared_as": kind.value,
                "method": METHODS[kind],
                "distance": d,
                "verdict": verdict(d, same_below, large_above),
                **changes,
            }
        )
    table = pd.DataFrame(rows, columns=COMPARE_COLUMNS)
    # Stable: equal distances keep the order of A.
    return table.sort_values("distance", ascending=False, kind="stable", ignore_index=True)


def relative_change(a: float, b: float) -> float:
    """``(b - a) / |a|``: how much B moved, as a share of A. NaN when A is 0 or undefined."""
    if pd.isna(a) or pd.isna(b) or a == 0:
        return float("nan")
    return float((b - a) / abs(a))


# One column


def compare_column(
    df_a: pd.DataFrame,
    df_b: pd.DataFrame,
    name: str,
    kind: SemanticType,
    *,
    sample_rows: int,
    bins: int,
    cdf_points: int,
    top_categories: int,
) -> ColumnComparison:
    """What the detail of column ``name`` shows, compared as ``kind`` (``comparison_type``).

    Args:
        sample_rows: Values sampled per side for KS, the quantiles, the histogram and the
            cumulative curves (the same sample for all of them).
        bins: Bins of the histogram, the same edges for A and B.
        cdf_points: Points of the cumulative curves: an aggregate, not rows (R-V2).
        top_categories: Categories listed at most; the rest are counted in
            ``other_categories``.
    """
    a, b = df_a[name], df_b[name]
    method = METHODS[kind]
    if kind in KS_TYPES:
        return _compare_distributions(
            name, kind, a, b, sample_rows=sample_rows, bins=bins, cdf_points=cdf_points
        )
    if kind is SemanticType.IDENTIFIER:
        distinct_a, distinct_b, shared = shared_values(a, b)
        return ColumnComparison(
            name,
            kind,
            method,
            _shared_distance(distinct_a, distinct_b, shared),
            distinct_a=distinct_a,
            distinct_b=distinct_b,
            shared=shared,
        )
    counts_a, counts_b = cols.value_counts(a), cols.value_counts(b)
    table, other = category_shares(counts_a, counts_b, top_categories)
    return ColumnComparison(
        name, kind, method, tvd(counts_a, counts_b), categories=table, other_categories=other
    )


def _compare_distributions(
    name: str,
    kind: SemanticType,
    a: pd.Series,
    b: pd.Series,
    *,
    sample_rows: int,
    bins: int,
    cdf_points: int,
) -> ColumnComparison:
    """``compare_column`` of a type compared with KS: measures, histogram and curves."""
    value_kind = KS_TYPES[kind]
    values_a = compared_values(a, value_kind, sample_rows)
    values_b = compared_values(b, value_kind, sample_rows)
    gap = ks_distance(values_a, values_b)
    # Measures with the definitions of Profile (``numeric_stats``). Numbers use the column
    # itself; dates and lengths, the values compared, already sampled.
    if value_kind == "number":
        frame_a, frame_b = a.to_frame(), b.to_frame()
    else:
        frame_a, frame_b = pd.DataFrame({name: values_a}), pd.DataFrame({name: values_b})
    stats_a = cols.numeric_stats(frame_a, (name,), sample_rows).iloc[0]
    stats_b = cols.numeric_stats(frame_b, (name,), sample_rows).iloc[0]
    edges, hist_a, hist_b = shared_histogram(values_a, values_b, bins)
    cdf_x, cdf_a, cdf_b = cumulative_shares(values_a, values_b, cdf_points)
    return ColumnComparison(
        name,
        kind,
        METHODS[kind],
        gap.distance,
        value_kind=value_kind,
        measures=measure_table(stats_a, stats_b, TABLE_MEASURES),
        quantiles=measure_table(stats_a, stats_b, QUANTILES),
        hist_edges=edges,
        hist_a=hist_a,
        hist_b=hist_b,
        cdf_x=cdf_x,
        cdf_a=cdf_a,
        cdf_b=cdf_b,
        gap=gap,
    )


def measure_table(a: pd.Series, b: pd.Series, labels: dict[str, str]) -> pd.DataFrame:
    """``measure``, ``a``, ``b``, ``diff`` (B - A) and ``change`` (relative to A) of each
    measure in ``labels`` (key of the rows ``a`` and ``b`` of ``numeric_stats`` -> label).
    """
    rows: list[dict[str, Any]] = []
    for key, label in labels.items():
        value_a, value_b = float(a[key]), float(b[key])
        rows.append(
            {
                "measure": label,
                "a": value_a,
                "b": value_b,
                "diff": value_b - value_a,
                "change": relative_change(value_a, value_b),
            }
        )
    return pd.DataFrame(rows, columns=["measure", "a", "b", "diff", "change"])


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
    counts_a, edges = cols.histogram(a, bins, low, high) if a.size else ([], [])
    counts_b, edges_b = cols.histogram(b, bins, low, high) if b.size else ([], [])
    edges = edges or edges_b
    return (
        tuple(edges),
        _shares(counts_a, a.size, len(edges) - 1),
        _shares(counts_b, b.size, len(edges) - 1),
    )


def _shares(counts: list[int], total: int, n_bins: int) -> tuple[float, ...]:
    """``counts`` as shares of ``total``; zeros when the side has no values."""
    if not total:
        return (0.0,) * n_bins
    return tuple(c / total for c in counts)


def cumulative_shares(
    a: np.ndarray, b: np.ndarray, points: int
) -> tuple[tuple[float, ...], tuple[float, ...], tuple[float, ...]]:
    """``points`` values evenly spread over both sides, and the share of A and of B at or
    below each one. Empty when both sides are; a side with no values stays at 0.
    """
    both = np.concatenate([a, b])
    if both.size == 0:
        return (), (), ()
    grid = np.linspace(both.min(), both.max(), points)

    def shares(values: np.ndarray) -> tuple[float, ...]:
        if not values.size:
            return (0.0,) * len(grid)
        found = np.searchsorted(np.sort(values), grid, side="right") / values.size
        return tuple(float(s) for s in found)

    return tuple(float(x) for x in grid), shares(a), shares(b)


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
