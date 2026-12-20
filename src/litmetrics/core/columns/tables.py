"""Tables of measures: one per semantic type (``*_stats``) and the overview of every column."""

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd
from pandas.api import types as ptypes

from litmetrics.core import measures
from litmetrics.core.columns.bars import Bars, datetime_bars, numeric_bars, text_bars, top_bars
from litmetrics.core.parallel import map_columns
from litmetrics.core.profile import BaseProfile
from litmetrics.core.quality import RARE_SHARE, SPELLING_MAX_DISTINCT, spelling_groups, tukey_fences
from litmetrics.core.sampling import sample_array
from litmetrics.core.schema import Schema, SemanticType

# Semantic types described by each per-type table.
NUMERIC_TYPES = (SemanticType.NUMERIC,)
CATEGORICAL_TYPES = (SemanticType.CATEGORICAL, SemanticType.BOOLEAN)
DATE_TYPES = (SemanticType.DATETIME,)
TEXT_TYPES = (SemanticType.TEXT, SemanticType.IDENTIFIER)

# Bars of the small distribution drawn in each row of the overview.
OVERVIEW_BINS = 16
# Categories listed for a single column.
TOP_K = 10
# Percentiles of the numeric table (quartiles included).
PERCENTILES = (0.05, 0.25, 0.5, 0.75, 0.95)
# Characters of the example value shown in the text table.
EXAMPLE_WIDTH = 60
# Values read at a time when looking for the first non-blank one.
_EXAMPLE_CHUNK = 1_000

NUMERIC_STATS_COLUMNS = [
    "column", "count", "mean", "std", "cv", "min", "p5", "q1", "median", "q3", "p95", "max",
    "iqr", "whisker_low", "whisker_high", "outliers", "outliers_pct", "zeros", "negatives",
    "infinite", "unparsed", "skew", "kurtosis", "shape",
]  # fmt: skip
CATEGORICAL_STATS_COLUMNS = [
    "column", "unique", "mode", "mode_pct", "top", "rare", "variants",
]  # fmt: skip
DATETIME_STATS_COLUMNS = [
    "column", "min", "max", "span_days", "frequency", "unparsed", "future",
]  # fmt: skip
TEXT_STATS_COLUMNS = [
    "column", "semantic_type", "len_min", "len_mean", "len_max", "blank", "unique_pct",
    "repeated", "example",
]  # fmt: skip
OVERVIEW_COLUMNS = ["column", "semantic_type", "missing_pct", "unique_pct", "distribution"]


# Numeric


def numeric_stats(
    df: pd.DataFrame,
    columns: Sequence[str],
    sample_rows: int,
    workers: int = 1,
    *,
    unparsed: Mapping[str, int] | None = None,
) -> pd.DataFrame:
    """Position, spread, outliers and shape of every numeric column in ``columns``.

    Missing values are ignored and infinite ones are counted apart (``infinite``) and then
    ignored too, so they do not turn the mean into ``inf``.

    Quantiles, skewness and kurtosis come from a sample of the finite values of each column
    (``numeric_sample``); the rest (counts, mean, min, max, outliers) is exact. The *whiskers*
    are the most extreme values that are not outliers by Tukey's rule (inside
    ``[Q1 - 1.5 IQR, Q3 + 1.5 IQR]``): the range of the column without its outliers, the same
    one a boxplot draws.

    Args:
        workers: Threads, one column each (``parallel.map_columns``). Same result.
        unparsed: Values of each column that were not numbers when the file was loaded
            (``LoadedDataset.unparsed``), now missing. Columns not listed count 0.
    """
    unparsed = unparsed or {}

    def row(name: str) -> dict[str, Any]:
        return _numeric_row(name, df[name], sample_rows, int(unparsed.get(name, 0)))

    return pd.DataFrame(map_columns(row, columns, workers), columns=NUMERIC_STATS_COLUMNS)


def _numeric_row(name: str, series: pd.Series, sample_rows: int, unparsed: int) -> dict[str, Any]:
    """Row of ``numeric_stats`` for one column. Same definitions as pandas' ``describe``:
    ``std`` with one degree of freedom, linear interpolation between quantiles, and pandas'
    bias-corrected skewness and kurtosis.
    """
    raw = series.to_numpy(dtype="float64", na_value=np.nan)
    finite_mask = np.isfinite(raw)
    values = raw[finite_mask]
    count = int(values.size)
    picked = sample_array(values, sample_rows)
    nan = float("nan")
    if count:
        quantiles = np.quantile(picked, PERCENTILES)
        p5, q1, median, q3, p95 = (float(q) for q in quantiles)
        mean = float(values.mean())
        std = float(values.std(ddof=1)) if count > 1 else nan
        low, high = tukey_fences(q1, q3)
        inside = values[(values >= low) & (values <= high)]
        outliers = count - int(inside.size)
        whisker_low = float(inside.min()) if inside.size else nan
        whisker_high = float(inside.max()) if inside.size else nan
        minimum, maximum = float(values.min()), float(values.max())
        # pandas' estimators on the sample: a 200,000-value Series, a few milliseconds.
        sampled = pd.Series(picked)
        skew, kurtosis = float(sampled.skew()), float(sampled.kurt())
    else:
        p5 = q1 = median = q3 = p95 = mean = std = nan
        whisker_low = whisker_high = minimum = maximum = skew = kurtosis = nan
        outliers = 0
    return {
        "column": name,
        "count": count,
        "mean": mean,
        "std": std,
        # Coefficient of variation: spread relative to the size of the values.
        "cv": std / abs(mean) if count and mean != 0 else nan,
        "min": minimum,
        "p5": p5,
        "q1": q1,
        "median": median,
        "q3": q3,
        "p95": p95,
        "max": maximum,
        "iqr": q3 - q1,
        "whisker_low": whisker_low,
        "whisker_high": whisker_high,
        "outliers": outliers,
        "outliers_pct": outliers / count * 100 if count else 0.0,
        "zeros": int(np.count_nonzero(values == 0)),
        "negatives": int(np.count_nonzero(values < 0)),
        "infinite": int(np.count_nonzero(~finite_mask & ~np.isnan(raw))),
        "unparsed": unparsed,
        "skew": skew,
        "kurtosis": kurtosis,
        "shape": shape_label(skew),
    }


def shape_label(skew: float) -> str:
    """Plain-language reading of the skewness of a distribution."""
    if pd.isna(skew):
        return ""
    size = abs(skew)
    if size < 0.5:
        return "Symmetric"
    side = "right" if skew > 0 else "left"
    if size < 1:
        return f"Moderate {side} skew"
    return f"Strong {side} skew"


# Categorical and boolean


def categorical_stats(df: pd.DataFrame, columns: Sequence[str]) -> pd.DataFrame:
    """Distinct values, most common one, rare categories and spelling variants of each column.

    Everything is counted on every row: one ``value_counts`` per column, and the rest is
    computed from it.
    """
    rows = []
    for name in columns:
        counts = measures.value_counts(df[name])
        total = counts.sum()
        share = counts / total * 100 if total else counts.astype(float)
        rows.append(
            {
                "column": name,
                "unique": len(counts),
                "mode": counts.index[0] if total else None,
                "mode_pct": float(share.iloc[0]) if total else float("nan"),
                "top": ", ".join(f"{v} ({p:.0f}%)" for v, p in share.head(3).items()),
                "rare": int((share < RARE_SHARE * 100).sum()),
                "variants": len(spelling_variants(counts)),
            }
        )
    return pd.DataFrame(rows, columns=CATEGORICAL_STATS_COLUMNS)


def spelling_variants(counts: pd.Series) -> list[list[str]]:
    """Values written in several ways (``quality.spelling_groups``), from the output of
    ``value_counts``: the spellings of the most frequent value first.

    Up to ``SPELLING_MAX_DISTINCT`` distinct values: more is free text, not categories.
    """
    if len(counts) > SPELLING_MAX_DISTINCT:
        return []
    found = [group for group in spelling_groups(counts.index) if len(group) > 1]
    return sorted(found, key=lambda group: -counts.loc[group].sum())


# Dates


def datetime_stats(
    df: pd.DataFrame,
    columns: Sequence[str],
    unparsed: Mapping[str, int],
    now: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """First and last date, span, usual spacing between dates and suspicious values.

    Args:
        unparsed: Values of each column that were not dates when the file was loaded
            (``LoadedDataset.unparsed``).
        now: Dates after it are counted in ``future``. Timezone-naive, like the dates (local
            clock time). ``None`` is the current time; a cached caller passes it, so the count
            does not stay frozen at the moment it was cached. Dates that had a timezone in the
            file were converted to UTC (``schema.apply_schema``), so for them the count can be
            off by the difference between UTC and local time.
    """
    now = pd.Timestamp.now() if now is None else now
    rows = []
    for name in columns:
        values = measures.datetime_values(df[name])
        has_values = not values.empty
        first, last = (values.min(), values.max()) if has_values else (pd.NaT, pd.NaT)
        rows.append(
            {
                "column": name,
                "min": first,
                "max": last,
                "span_days": (last - first).days if has_values else None,
                "frequency": _frequency(values),
                "unparsed": int(unparsed.get(name, 0)),
                "future": int((values > now).sum()),
            }
        )
    return pd.DataFrame(rows, columns=DATETIME_STATS_COLUMNS)


def _frequency(values: pd.Series) -> str:
    """Usual spacing between consecutive distinct dates, in words. Exact, on every row."""
    # Gaps between the sorted distinct dates. ``unique`` (a hash table) first: dates repeat,
    # so sorting the distinct ones took 30 ms on 3 M rows against 234 ms sorting every row.
    distinct = np.sort(pd.unique(values.to_numpy()))
    gaps = np.diff(distinct)
    if len(gaps) < 2:
        return ""
    days = np.median(gaps) / np.timedelta64(1, "D")
    for low, high, label in (
        (0, 0.99, "Sub-daily"),
        (0.99, 1.5, "Daily"),
        (6, 8, "Weekly"),
        (27, 32, "Monthly"),
        (88, 93, "Quarterly"),
        (360, 370, "Yearly"),
    ):
        if low <= days < high:
            return label
    return f"Every ~{days:.0f} days"


# Text and identifiers


def text_stats(
    df: pd.DataFrame, columns: Sequence[str], schema: Schema, base: BaseProfile, sample_rows: int
) -> pd.DataFrame:
    """Length of the values, blank ones and repeats, for text and identifier columns.

    Lengths come from ``sample_values`` of each column; blank values are exact, and distinct and
    repeated values come from ``base`` (R-P1).
    """
    rows = [text_row(df[name], schema.type_of(name), base, sample_rows) for name in columns]
    return pd.DataFrame(rows, columns=TEXT_STATS_COLUMNS)


def text_row(
    series: pd.Series, kind: SemanticType, base: BaseProfile, sample_rows: int
) -> dict[str, Any]:
    """Row of ``text_stats`` for one column of semantic type ``kind``."""
    name = series.name
    lengths = measures.text_lengths(measures.sample_values(series, sample_rows))
    has_values = not lengths.empty
    return {
        "column": name,
        "semantic_type": kind.value,
        "len_min": int(lengths.min()) if has_values else None,
        "len_mean": float(lengths.mean()) if has_values else float("nan"),
        "len_max": int(lengths.max()) if has_values else None,
        "blank": _count_blank(series),
        "unique_pct": float(base.by_column.loc[name, "unique_pct"]),
        "repeated": int(base.by_column.loc[name, "repeated"]),
        "example": _first_non_blank(series),
    }


def _count_blank(series: pd.Series) -> int:
    """Values that are "" or only spaces: not missing for pandas, but with no information."""
    if not ptypes.is_string_dtype(series):
        # Numbers stored in an id column are never blank.
        return 0
    return int(series.dropna().astype(str).str.strip().eq("").sum())


def _first_non_blank(series: pd.Series) -> str:
    """First value with some text, cut to ``EXAMPLE_WIDTH`` characters.

    Reads the column in chunks and stops at the first chunk with such a value: usually the
    first one, instead of copying the whole column without its missing values.
    """
    for start in range(0, len(series), _EXAMPLE_CHUNK):
        for value in series.iloc[start : start + _EXAMPLE_CHUNK].dropna():
            text = str(value)
            if text.strip():
                return text if len(text) <= EXAMPLE_WIDTH else text[: EXAMPLE_WIDTH - 1] + "…"
    return ""


# Overview


def column_overview(
    df: pd.DataFrame,
    schema: Schema,
    base: BaseProfile,
    numeric: pd.DataFrame,
    sample_rows: int,
    workers: int = 1,
) -> pd.DataFrame:
    """One short row per column: type, missing, distinct values and a distribution.

    Columns: ``column``, ``semantic_type``, ``missing_pct``, ``unique_pct`` (from ``base``) and
    ``distribution`` (the bar heights of a small chart of its values):
    - numeric: one bar per value if there are few, else histogram without outliers;
    - date: histogram over time;
    - categorical / boolean: frequency of the most common values;
    - text: histogram of the length of the values;
    - identifier: empty (every value is different, there is nothing to draw).

    Args:
        base: Output of ``profile.base_profile(df)``.
        numeric: Output of ``numeric_stats`` for the numeric columns.
        workers: Threads, one column each. Same result.
    """
    numeric = numeric.set_index("column")
    # Read before the threads start: they all share it.
    by_column = base.by_column

    def row(name: str, kind: SemanticType) -> dict[str, Any]:
        stats = by_column.loc[name]
        has_values = int(stats["missing"]) < base.n_rows
        bars = (
            _overview_bars(df[name], kind, int(stats["unique"]), numeric, sample_rows)
            if has_values
            else Bars()
        )
        return {
            "column": name,
            "semantic_type": kind.value,
            "missing_pct": float(stats["missing_pct"]),
            "unique_pct": float(stats["unique_pct"]),
            "distribution": list(bars.counts),
        }

    rows = map_columns(lambda c: row(c.name, c.semantic_type), schema.columns, workers)
    return pd.DataFrame(rows, columns=OVERVIEW_COLUMNS)


def _overview_bars(
    series: pd.Series,
    kind: SemanticType,
    unique: int,
    numeric: pd.DataFrame,
    sample_rows: int,
) -> Bars:
    """Small chart of a column with at least one value, for the overview."""
    if kind in NUMERIC_TYPES:
        stats = numeric.loc[series.name]
        if not stats["count"]:
            return Bars()
        return numeric_bars(series, stats, unique, OVERVIEW_BINS, sample_rows)
    if kind in CATEGORICAL_TYPES:
        return top_bars(measures.value_counts(series), TOP_K)[0]
    if kind in DATE_TYPES:
        return datetime_bars(series, OVERVIEW_BINS, sample_rows)
    if kind is SemanticType.TEXT:
        return text_bars(series, OVERVIEW_BINS, sample_rows)
    # Identifier: every value is different, there is nothing to draw.
    return Bars()
