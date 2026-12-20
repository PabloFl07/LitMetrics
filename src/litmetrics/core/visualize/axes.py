"""Axes of a chart: categories grouped, a numeric axis cut in intervals, dates in buckets, and
the range drawn once extreme values are trimmed.
"""

from itertools import pairwise

import numpy as np
import pandas as pd

from litmetrics.core.measures import histogram, value_labels
from litmetrics.core.sampling import sample_array
from litmetrics.core.visualize.limits import ChartLimits
from litmetrics.core.visualize.spec import DataSpec, TimeUnit


def top_categories(series: pd.Series, k: int) -> tuple[pd.Series, str | None, str | None]:
    """``series`` as a category with its ``k`` most frequent values, the rest as "Other".

    Categories are ordered by frequency and relabeled as text. ``series`` has no missing values.

    Returns:
        The new series, the label of "Other" (None if nothing was grouped) and a note.
    """
    cat = series if isinstance(series.dtype, pd.CategoricalDtype) else series.astype("category")
    counts = cat.value_counts()
    counts = counts[counts > 0]
    other = note = None
    if len(counts) > k:
        rest = len(counts) - k
        other = f"Other ({rest:,} values)"
        top = list(counts.index[:k])
        cat = cat.cat.set_categories(top).cat.add_categories([other]).fillna(other)
        note = f"{series.name}: the {k} most frequent of {len(counts):,} values; the rest in Other."
    else:
        # A list: given a CategoricalIndex, set_categories would take all its categories.
        cat = cat.cat.set_categories(list(counts.index))
    labels = _unique_labels(cat.cat.categories)
    return cat.cat.rename_categories(labels), other, note


def _unique_labels(values: pd.Index) -> list[str]:
    """Values as text, made unique when two look the same (1 and "1")."""
    labels = [str(v) for v in values]
    if len(set(labels)) == len(labels):
        return labels
    seen: dict[str, int] = {}
    out = []
    for label in labels:
        seen[label] = seen.get(label, 0) + 1
        out.append(label if seen[label] == 1 else f"{label} ({seen[label]})")
    return out


def intervals(
    sub: pd.DataFrame, spec: DataSpec, limits: ChartLimits
) -> tuple[pd.DataFrame, pd.Series, list[str]]:
    """Numeric x of ``sub`` cut in ``spec.bins`` intervals of the same width.

    The edges come from ``measures.histogram``, the same as a histogram of the column, so a
    bar chart of counts on intervals and the histogram agree. Extreme values are left out when
    ``spec.trim`` (``drawn_range``).

    Returns:
        The rows of ``sub`` kept (finite x, inside the range), the interval of each as a
        category, and the labels of every interval in order ("10 to 20"), empty ones included.
    """
    values = sub[spec.x].to_numpy(dtype="float64", na_value=np.nan)
    keep = np.isfinite(values)
    if not keep.any():
        return sub.iloc[:0], pd.Series(dtype="category"), []
    low, high, _ = drawn_range(values[keep], spec.trim, limits)
    keep &= (values >= low) & (values <= high)
    sub, values = sub[keep], values[keep]
    _, edges = histogram(values, spec.bins, low, high)
    labels = list(dict.fromkeys(interval_labels(edges)))
    # The last interval includes its upper end, as in ``np.histogram``.
    codes = np.clip(np.searchsorted(edges, values, side="right") - 1, 0, len(labels) - 1)
    keys = pd.Series(
        pd.Categorical.from_codes(codes, categories=labels), index=sub.index, name=spec.x
    )
    return sub, keys, labels


# Interval labels are written with fixed decimals up to these: past them (tiny widths, huge
# values) the decimals or digits are noise, and ``value_labels`` writes them shorter.
_MAX_LABEL_DECIMALS = 6
_MAX_LABEL_NUMBER = 1e9


def interval_labels(edges: np.ndarray) -> list[str]:
    """Labels of the intervals between ``edges`` ("0.50 to 1.35"), every end with the same
    decimals: whole numbers when every edge is one, else enough to tell apart a tenth of the
    width of an interval. Ends that would still look alike, or numbers too long to write out,
    take the shortest distinct form of ``measures.value_labels`` instead.
    """
    width = float(edges[1] - edges[0]) if len(edges) > 1 else 0.0
    if np.all(edges == np.round(edges)):
        decimals = 0
    elif width > 0:
        decimals = max(0, int(np.ceil(-np.log10(width))) + 1)
    else:
        decimals = _MAX_LABEL_DECIMALS + 1
    ends = [f"{e:,.{decimals}f}" for e in edges]
    too_long = decimals > _MAX_LABEL_DECIMALS or float(np.abs(edges).max()) >= _MAX_LABEL_NUMBER
    if too_long or len(set(ends)) < len(ends):
        ends = list(value_labels(edges))
    return [f"{a} to {b}" for a, b in pairwise(ends)]


def drawn_range(values: np.ndarray, trim: bool, limits: ChartLimits) -> tuple[float, float, int]:
    """Range of ``values`` to draw: all of it, or without the few extreme values that stretch
    it ``ChartLimits.trim_ratio`` times its central part (when ``trim``).

    Only far values are cut: the kept range is the central one widened by its own width on each
    side, so the ordinary tails of the data stay in.

    Returns:
        Low and high end, and how many values fall outside.
    """
    low, high = float(values.min()), float(values.max())
    if not trim or values.size < 20:
        return low, high, 0
    q = limits.trim_quantile
    part = sample_array(values, limits.sample_rows)
    c_low, c_high = (float(v) for v in np.quantile(part, [q, 1 - q]))
    width = c_high - c_low
    if width <= 0 or (high - low) <= limits.trim_ratio * width:
        return low, high, 0
    kept = values[(values >= c_low - width) & (values <= c_high + width)]
    return float(kept.min()), float(kept.max()), values.size - kept.size


# Approximate days of each time unit, to estimate how many points a line will have.
_UNIT_DAYS = {
    TimeUnit.DAY: 1.0,
    TimeUnit.WEEK: 7.0,
    TimeUnit.MONTH: 30.44,
    TimeUnit.QUARTER: 91.31,
    TimeUnit.YEAR: 365.25,
}
# pandas period frequency of each time unit.
UNIT_FREQ = {
    TimeUnit.DAY: "D",
    TimeUnit.WEEK: "W",
    TimeUnit.MONTH: "M",
    TimeUnit.QUARTER: "Q",
    TimeUnit.YEAR: "Y",
}


def time_unit(spec: DataSpec, span_days: float, limits: ChartLimits) -> tuple[TimeUnit, str | None]:
    """Time unit of a line over ``span_days``: the chosen one, coarsened if it would give more
    than ``ChartLimits.max_line_points`` points (R-V2), or the finest readable one for AUTO.
    """
    units = list(_UNIT_DAYS)
    if spec.time_unit == TimeUnit.AUTO:
        for unit in units:
            if span_days / _UNIT_DAYS[unit] <= limits.auto_line_points:
                return unit, None
        return TimeUnit.YEAR, None
    start = units.index(spec.time_unit)
    for unit in units[start:]:
        if span_days / _UNIT_DAYS[unit] <= limits.max_line_points:
            if unit != spec.time_unit:
                return unit, f"Shown by {unit}: by {spec.time_unit} it has too many points."
            return unit, None
    if spec.time_unit != TimeUnit.YEAR:
        return TimeUnit.YEAR, f"Shown by year: by {spec.time_unit} it has too many points."
    return TimeUnit.YEAR, None


def date_ticks(series: pd.Series) -> tuple[np.ndarray, str]:
    """Dates as integers in the unit the column is stored in, and that unit.

    Never converted to nanoseconds: placeholder dates such as 9999-12-31 only fit in the
    coarser units (same as ``columns.bars``).
    """
    return series.astype("int64").to_numpy(), series.dt.unit
