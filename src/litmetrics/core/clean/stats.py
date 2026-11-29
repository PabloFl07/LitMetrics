"""Statistics of each column, computed once and updated only where an operation changed data.

Detectors and the conditions of ruleset rules read ``ColumnStats`` instead of going through the
column again: on 1 M rows a median or a ``value_counts`` costs tens of milliseconds, and a run
asks for them dozens of times. ``StatsBook.updated`` keeps the statistics of the columns an
operation did not touch (``Op.columns()``) and recomputes the others; an operation that drops
rows changes every column.

The metrics a ruleset can test (``METRICS``) are part of the ruleset format: renaming one breaks
the rulesets that use it.
"""

import dataclasses
from collections.abc import Iterator, Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd

from litmetrics.core.clean import values as vals
from litmetrics.core.clean.ops import Op
from litmetrics.core.parallel import map_columns

# Kinds of column, from its dtype: what a ruleset selector names (``select.type``).
KINDS = ("number", "text", "category", "date", "boolean", "other")
# A mean is "representative" when it is this close to the median, in robust standard
# deviations (MAD x 1.4826): a symmetric column without a long tail, where filling with the
# mean does not move the center.
MEAN_REPRESENTATIVE = 0.25
# Shares of the values that bound the "center" whose skewness says whether a column has a
# long tail: the 1 % at each end are left out so that one 999 does not decide it.
CENTER = (0.01, 0.99)
# Metrics a ruleset condition can test, with what they mean (shown when a ruleset is invalid).
METRICS: Mapping[str, str] = {
    "rows": "rows of the dataset",
    "missing": "missing values of the column",
    "missing_share": "missing values / rows (0-1)",
    "distinct": "distinct values",
    "distinct_share": "distinct values / values present (0-1)",
    "top_share": "rows with the most frequent value / values present (0-1)",
    "skew": "skewness of the central 98 % (numbers)",
    "nonnegative_share": "values >= 0 / values present (numbers, 0-1)",
    "mean_representative": "the mean is close to the median (numbers, true/false)",
}
# Metrics that are true or false: a condition compares them with ``==`` / ``!=`` and a boolean.
FLAG_METRICS = frozenset({"mean_representative"})


@dataclass(frozen=True, eq=False)
class ColumnStats:
    """What detectors and rules need to know about one column.

    Attributes:
        name: Column name.
        kind: One of ``KINDS``.
        rows: Rows of the dataset.
        missing: Missing values.
        distinct: Distinct values present.
        top_share: Share of the present values taken by the most frequent one (0 if none).
        counts: For text, category and boolean columns, the present values (as text) and
            their counts, most frequent first. What text detectors read, never the rows.
        min, max, mean, median, mad, skew, nonnegative_share: For numbers (None otherwise);
            ``min`` and ``max`` for dates too. ``mad`` is the median absolute deviation.
    """

    name: str
    kind: str
    rows: int
    missing: int
    distinct: int
    top_share: float
    counts: pd.Series | None = None
    min: object = None
    max: object = None
    mean: float | None = None
    median: float | None = None
    mad: float | None = None
    skew: float | None = None
    nonnegative_share: float | None = None

    @property
    def present(self) -> int:
        return self.rows - self.missing

    @property
    def mean_representative(self) -> bool:
        if self.mean is None or self.median is None or self.mad is None:
            return False
        spread = 1.4826 * self.mad
        if spread == 0:
            return self.mean == self.median
        return abs(self.mean - self.median) <= MEAN_REPRESENTATIVE * spread

    def light(self) -> ColumnStats:
        """These statistics without the value counts: small enough to keep with findings."""
        return dataclasses.replace(self, counts=None)

    def metric(self, name: str) -> float | bool | None:
        """The value of metric ``name`` (one of ``METRICS``), None when it does not apply."""
        match name:
            case "missing_share":
                return self.missing / self.rows if self.rows else 0.0
            case "distinct_share":
                return self.distinct / self.present if self.present else 0.0
            case "mean_representative":
                return self.mean_representative
            case _:
                return getattr(self, name)


def kind_of(column: pd.Series) -> str:
    """The kind of ``column`` (``KINDS``) from its dtype."""
    if pd.api.types.is_bool_dtype(column):
        return "boolean"
    if vals.is_number(column):
        return "number"
    if vals.is_date(column):
        return "date"
    if vals.is_category(column):
        return "category" if vals.is_text(column) else "other"
    if vals.is_text(column):
        return "text"
    return "other"


def column_stats(column: pd.Series) -> ColumnStats:
    """Compute the statistics of one column. Missing-only and empty columns give zeros."""
    name, kind, rows = str(column.name), kind_of(column), len(column)
    missing = int(column.isna().sum())
    if kind in ("text", "category", "boolean"):
        counts = column.value_counts(dropna=True, sort=True)
        counts = counts[counts > 0]  # unused categories
        counts.index = counts.index.astype("str")
        top = float(counts.iloc[0] / counts.sum()) if len(counts) else 0.0
        return ColumnStats(name, kind, rows, missing, len(counts), top, counts=counts)
    if kind == "number":
        return _number_stats(column, name, rows, missing)
    present = column.dropna()
    if kind == "date":
        low, high = (present.min(), present.max()) if len(present) else (None, None)
        return ColumnStats(
            name, kind, rows, missing, int(present.nunique()), 0.0, min=low, max=high
        )
    return ColumnStats(name, kind, rows, missing, int(present.nunique()), 0.0)


def _number_stats(column: pd.Series, name: str, rows: int, missing: int) -> ColumnStats:
    """Numbers: one sort gives the median, the center and the extremes (R-P5)."""
    values = column.to_numpy(dtype="float64", na_value=np.nan)
    values = np.sort(values[~np.isnan(values)])
    if values.size == 0:
        return ColumnStats(name, "number", rows, missing, 0, 0.0)
    median = float(np.median(values))
    mad = float(np.median(np.abs(values - median)))
    low, high = np.quantile(values, CENTER)
    center = values[(values >= low) & (values <= high)]
    skew = float(pd.Series(center).skew()) if center.size > 2 else 0.0
    # Distinct and top share from the sorted values: runs of equal values, no hash table.
    starts = np.flatnonzero(np.diff(values, prepend=np.nan) != 0)
    runs = np.diff(np.append(starts, values.size))
    return ColumnStats(
        name, "number", rows, missing, int(starts.size), float(runs.max() / values.size),
        min=float(values[0]), max=float(values[-1]), mean=float(values.mean()), median=median,
        mad=mad, skew=0.0 if np.isnan(skew) else skew,
        nonnegative_share=float((values >= 0).mean()),
    )  # fmt: skip


class StatsBook(Mapping[str, ColumnStats]):
    """The ``ColumnStats`` of every column of one state of the dataset, by name."""

    def __init__(self, stats: Mapping[str, ColumnStats]) -> None:
        self._stats = dict(stats)

    @classmethod
    def of(cls, df: pd.DataFrame, workers: int = 1) -> StatsBook:
        """Statistics of every column of ``df``. Sorting numbers releases the GIL (R-P8)."""
        names = [str(n) for n in df.columns]
        computed = map_columns(lambda n: column_stats(df[n]), names, workers)
        return cls(dict(zip(names, computed, strict=True)))

    def updated(self, df: pd.DataFrame, op: Op, workers: int = 1) -> StatsBook:
        """The statistics of ``df``, the result of ``op``: only changed columns are computed.

        Columns ``op`` changes, columns new to ``df`` and, after dropping rows, every column.
        """
        if op.drops_rows:
            return StatsBook.of(df, workers)
        changed = set(op.columns())
        names = [str(n) for n in df.columns]
        stale = [n for n in names if n in changed or n not in self._stats]
        fresh = dict(
            zip(stale, map_columns(lambda n: column_stats(df[n]), stale, workers), strict=True)
        )
        return StatsBook({n: fresh.get(n) or self._stats[n] for n in names})

    def __getitem__(self, name: str) -> ColumnStats:
        return self._stats[name]

    def __iter__(self) -> Iterator[str]:
        return iter(self._stats)

    def __len__(self) -> int:
        return len(self._stats)
