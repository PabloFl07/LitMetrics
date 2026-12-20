"""Aggregated data of one chart: ``chart_data(df, spec, limits)`` turns the dataset into the small
``ChartData`` a chart draws (R-V1, R-V2), and ``to_frame`` gives it back as a table.

Every row is read here: the rules of docs/performance.md apply (R-V1 to R-V9). How each axis is
cut is in ``axes``, the row filters in ``filters``.
"""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from itertools import pairwise
from typing import Any

import numpy as np
import pandas as pd
from pandas.api import types as ptypes

from litmetrics.core.measures import histogram
from litmetrics.core.quality import tukey_fences
from litmetrics.core.sampling import positions, sample_array
from litmetrics.core.values import is_number
from litmetrics.core.visualize.axes import (
    UNIT_FREQ,
    date_ticks,
    drawn_range,
    interval_labels,
    intervals,
    time_unit,
    top_categories,
)
from litmetrics.core.visualize.filters import check_filter, filter_mask
from litmetrics.core.visualize.limits import ChartLimits
from litmetrics.core.visualize.spec import (
    ROLES,
    Agg,
    ChartData,
    ChartKind,
    DataSpec,
    Series,
    value_name,
)

# Aggregations that summarize the rows of a point instead of adding them up: from a handful of
# rows they are noise (``spec.MIN_ROWS``).
_SUMMARIES = frozenset({Agg.MEAN, Agg.MEDIAN, Agg.MIN, Agg.MAX})


def chart_data(df: pd.DataFrame, spec: DataSpec, limits: ChartLimits) -> ChartData:
    """Aggregated data of the chart ``spec`` describes. ``df`` is not modified.

    Rows the filters leave out, and rows with a missing value in any column the chart uses,
    are not drawn (and counted in a note). Filter masks live only during this call (R-V8).

    Raises:
        ValueError: ``spec`` lacks a column its kind requires, names a missing column, uses the
            same column in two roles (a scatter of a column against itself), or filters a
            column of the wrong type.
    """
    _check_columns(df, spec)
    for f in spec.filters:
        check_filter(df, f)
    return _KINDS[spec.kind](df, spec, limits)


def _check_columns(df: pd.DataFrame, spec: DataSpec) -> None:
    """Raise if a role of ``spec`` has no column, or one it cannot take.

    Raises:
        ValueError: As ``chart_data``.
    """
    used: set[str] = set()
    for role in ROLES[spec.kind]:
        name = getattr(spec, role.field)
        if name is None:
            if role.required:
                raise ValueError(f"A {spec.kind} chart needs a column for {role.label!r}.")
            continue
        if name not in df.columns:
            raise ValueError(f"There is no column {name!r}.")
        if name in used:
            raise ValueError(f"{name!r} is used twice: pick another column for {role.label!r}.")
        used.add(name)


def _used(
    df: pd.DataFrame, spec: DataSpec, names: Sequence[str | None]
) -> tuple[pd.DataFrame, list[str]]:
    """Columns ``names`` (None skipped) of the rows that pass the filters of ``spec`` and have
    no missing value in them, and the notes saying how many rows were left out.

    Only the used columns are copied, never the whole DataFrame: the filter columns are read
    to build the mask, not carried along.
    """
    cols = list(dict.fromkeys(n for n in names if n is not None))
    sub = df[cols]
    present = sub.notna().all(axis=1).to_numpy()
    notes: list[str] = []
    if spec.filters:
        passed = filter_mask(df, spec.filters)
        if out := int((~passed).sum()):
            notes.append(f"{out:,} of {len(df):,} rows left out by the filters.")
        missing = int((passed & ~present).sum())
        keep = passed & present
    else:
        missing = int((~present).sum())
        keep = present
    if missing:
        notes.append(f"{missing:,} rows with missing values left out.")
    return (sub if keep.all() else sub[keep]), notes


def _aggregate(
    frame: pd.DataFrame,
    keys: list[pd.Series],
    value: str | None,
    agg: Agg,
    min_rows: int = 1,
) -> tuple[pd.Series, int]:
    """``agg`` of column ``value`` by ``keys`` (rows when ``value`` is None or ``agg`` COUNT).

    Groups on categories with ``observed=True`` (R-V9): only combinations that exist.

    Args:
        min_rows: Rows a group needs for a mean, median, min or max (``_SUMMARIES``); with
            fewer it is missing (NaN). Counts and sums are never left out.

    Returns:
        The aggregated values, and how many groups were left out for having too few rows.
    """
    grouped = frame.groupby(keys, observed=True, sort=True)
    if value is None or agg == Agg.COUNT:
        return grouped.size(), 0
    result = grouped[value].agg(str(agg))
    if min_rows <= 1 or agg not in _SUMMARIES:
        return result, 0
    thin = grouped.size() < min_rows
    return result.mask(thin), int(thin.sum())


def _thin_note(thin: int, spec: DataSpec) -> list[str]:
    """Note of the points ``_aggregate`` left out (none when ``thin`` is 0)."""
    if not thin:
        return []
    what = "point" if thin == 1 else "points"
    return [
        f"{thin:,} {what} with fewer than {spec.min_rows:,} rows not drawn "
        f"(Min rows per interval): a {spec.agg} of so few rows is noise."
    ]


def _clean(value: Any) -> float | int | None:
    """A number as a plain ``int`` / ``float`` for JSON, None if missing or infinite."""
    if value is None or not np.isfinite(value):
        return None
    if isinstance(value, (int, np.integer)) or float(value).is_integer():
        return int(value)
    return float(value)


def _by_group(
    sub: pd.DataFrame, keys: pd.Series, spec: DataSpec, limits: ChartLimits, min_rows: int = 1
) -> tuple[pd.DataFrame, list[str]]:
    """The value of ``spec`` for each key of the axis: one column per series (one per value of
    ``spec.group``), one row per key found. And the notes: groups in "Other", points of fewer
    than ``min_rows`` rows left out.
    """
    if spec.group is None:
        values, thin = _aggregate(sub, [keys], spec.value, spec.agg, min_rows)
        return values.to_frame(value_name(spec)), _thin_note(thin, spec)
    groups, _, note = top_categories(sub[spec.group], limits.max_series)
    values, thin = _aggregate(sub, [keys, groups], spec.value, spec.agg, min_rows)
    table = values.unstack()  # noqa: PD010 (aggregated: pivot_table would group again)
    if thin:
        # A group whose every point was too thin has no line or bar left: no legend entry.
        table = table.dropna(axis=1, how="all")
    return table, [*([note] if note else []), *_thin_note(thin, spec)]


def _adds_up(spec: DataSpec) -> bool:
    """Whether a point without rows is 0 (a count, a sum) and not a gap (a mean of nothing)."""
    return spec.value is None or spec.agg in (Agg.COUNT, Agg.SUM)


def _bars(df: pd.DataFrame, spec: DataSpec, limits: ChartLimits) -> ChartData:
    """Bar chart: one bar per category, or per interval of a numeric x."""
    if is_number(df[spec.x]):
        return _on_intervals(df, spec, limits)
    return _on_categories(df, spec, limits, limits.max_categories)


def _pie(df: pd.DataFrame, spec: DataSpec, limits: ChartLimits) -> ChartData:
    """Pie: one slice per category. It only adds up parts of a whole, never split."""
    agg = Agg.SUM if spec.value else spec.agg
    return _on_categories(df, replace(spec, agg=agg, group=None), limits, limits.max_slices)


def _on_categories(df: pd.DataFrame, spec: DataSpec, limits: ChartLimits, most: int) -> ChartData:
    """One bar or slice per category, ``most`` of them at most and the rest in "Other"."""
    sub, notes = _used(df, spec, [spec.x, spec.value, spec.group])
    if sub.empty:
        return ChartData(spec.kind, notes=tuple(notes))
    keys, other, note = top_categories(sub[spec.x], min(spec.top_k, most))
    notes += [note] if note else []
    table, more = _by_group(sub, keys, spec, limits)
    return _aligned(table, spec, notes + more, other)


def _on_intervals(df: pd.DataFrame, spec: DataSpec, limits: ChartLimits) -> ChartData:
    """Bars, or points of a line, over the intervals of a numeric x.

    Intervals with fewer than ``spec.min_rows`` rows get no mean, median, min or max: they read
    as a trend, where a point of a few rows is a false spike. Categories are named one by one,
    and the person sees what each one is.
    """
    sub, notes = _used(df, spec, [spec.x, spec.value, spec.group])
    rows = len(sub)
    if rows:
        sub, keys, labels = intervals(sub, spec, limits)
        if outside := rows - len(sub):
            notes.append(f"{outside:,} rows with extreme values of {spec.x} left out (trimmed).")
    if sub.empty:
        return ChartData(spec.kind, notes=tuple(notes))
    table, more = _by_group(sub, keys, spec, limits, spec.min_rows)
    # Every interval, also the empty ones, so the axis keeps its scale.
    return _aligned(table.reindex(labels), spec, notes + more)


def _aligned(
    table: pd.DataFrame, spec: DataSpec, notes: list[str], other: str | None = None
) -> ChartData:
    """``ChartData`` of series whose values follow the categories, the index of ``table``."""
    if _adds_up(spec):
        table = table.fillna(0)
    return ChartData(
        spec.kind,
        series=tuple(
            Series(str(name), tuple(_clean(v) for v in table[name])) for name in table.columns
        ),
        categories=tuple(str(c) for c in table.index),
        x_name=str(spec.x),
        y_name=value_name(spec),
        other=other,
        notes=tuple(notes),
    )


def _histogram(df: pd.DataFrame, spec: DataSpec, limits: ChartLimits) -> ChartData:
    """Histogram of a numeric or date column, with the same bins for every group."""
    sub, notes = _used(df, spec, [spec.x, spec.group])
    column = sub[spec.x]
    is_date = ptypes.is_datetime64_any_dtype(column)
    if is_date:
        values, unit = date_ticks(column)
    else:
        values = column.to_numpy(dtype="float64", na_value=np.nan)
        finite = np.isfinite(values)
        sub, values = sub[finite], values[finite]
    if values.size == 0:
        return ChartData(spec.kind, notes=tuple(notes))
    low, high, outside = drawn_range(values, spec.trim, limits)
    if outside:
        notes.append(f"{outside:,} extreme values outside the chart (trimmed).")
    counts, edges = histogram(values, spec.bins, low, high)
    if is_date:
        dates = [pd.Timestamp(np.datetime64(round(e), unit)) for e in edges]
        labels = tuple(f"{a:%Y-%m-%d} to {b:%Y-%m-%d}" for a, b in pairwise(dates))
    else:
        labels = tuple(interval_labels(edges))
    if spec.group is None:
        series = (Series("Rows", tuple(counts)),)
    else:
        groups, _, gnote = top_categories(sub[spec.group], limits.max_series)
        notes += [gnote] if gnote else []
        codes = groups.cat.codes.to_numpy()
        series = tuple(
            Series(name, tuple(histogram(values[codes == i], spec.bins, low, high)[0]))
            for i, name in enumerate(groups.cat.categories)
        )
    return ChartData(
        spec.kind,
        series=series,
        categories=labels,
        x_name=str(spec.x),
        y_name="Rows",
        notes=tuple(notes),
    )


def _line(df: pd.DataFrame, spec: DataSpec, limits: ChartLimits) -> ChartData:
    """``agg`` of ``value`` (or rows) per time bucket, one line per group. Over a numeric x,
    one point per interval (same data as a bar chart on intervals).
    """
    if is_number(df[spec.x]):
        return _on_intervals(df, spec, limits)
    sub, notes = _used(df, spec, [spec.x, spec.value, spec.group])
    if sub.empty:
        return ChartData(spec.kind, notes=tuple(notes))
    ticks, _ = date_ticks(sub[spec.x])
    low, high, outside = drawn_range(ticks, spec.trim, limits)
    if outside:
        sub = sub[(ticks >= low) & (ticks <= high)]
        notes.append(f"{outside:,} rows with extreme dates left out (trimmed).")
    dates = sub[spec.x]
    span_days = (dates.max() - dates.min()) / pd.Timedelta(days=1)
    unit, unit_note = time_unit(spec, span_days, limits)
    notes += [unit_note] if unit_note else []
    periods = dates.dt.to_period(UNIT_FREQ[unit])
    full = pd.period_range(periods.min(), periods.max(), freq=UNIT_FREQ[unit])
    # No minimum of rows per period: a daily series often has one row a day.
    table, more = _by_group(sub, periods, spec, limits)
    notes += more
    # Every bucket, also the empty ones: no rows is 0 rows, but a mean of nothing is a gap.
    # Unless even by year there are too many (untrimmed placeholder dates): then only the
    # buckets with rows, so the browser never gets thousands of empty years (R-V2).
    if len(full) <= limits.max_line_points:
        table = table.reindex(full)
        if _adds_up(spec):
            table = table.fillna(0)
    else:
        notes.append("Periods without rows are not drawn: the dates span too long.")
    millis = table.index.start_time.as_unit("ms").asi8
    series = tuple(
        Series(
            str(name),
            tuple([int(t), _clean(v)] for t, v in zip(millis, table[name], strict=True)),
        )
        for name in table.columns
    )
    return ChartData(
        spec.kind,
        series=series,
        x_name=f"{spec.x} (by {unit})",
        y_name=value_name(spec),
        time_axis=True,
        notes=tuple(notes),
    )


def _scatter(df: pd.DataFrame, spec: DataSpec, limits: ChartLimits) -> ChartData:
    """Points of two numeric columns: a sample (R-V2), trend and correlation on every point.

    Works on numpy positions instead of filtering the DataFrame: only the sampled rows of the
    group column are read, and coordinates are rounded to what the screen can show
    (``_screen_round``), which halves the option sent on every rerun.
    """
    sub, notes = _used(df, spec, [spec.x, spec.y, spec.group])
    xs = sub[spec.x].to_numpy(dtype="float64", na_value=np.nan)
    ys = sub[spec.y].to_numpy(dtype="float64", na_value=np.nan)
    keep = np.flatnonzero(np.isfinite(xs) & np.isfinite(ys))
    if keep.size == 0:
        return ChartData(spec.kind, notes=tuple(notes))
    if keep.size < xs.size:
        xs, ys = xs[keep], ys[keep]
    trend, r = _least_squares(xs, ys)
    x_lo, x_hi = float(xs.min()), float(xs.max())
    # Same rows as sampling the filtered DataFrame: positions only depend on the length.
    picked = np.arange(keep.size)
    if keep.size > limits.max_points:
        picked = positions(keep.size, limits.max_points)
        notes.insert(0, f"{picked.size:,} of {keep.size:,} points (random sample).")
    px = _screen_round(xs[picked], x_lo, x_hi)
    py = _screen_round(ys[picked], float(ys.min()), float(ys.max()))
    if spec.group is None:
        groups = [(str(spec.y), slice(None))]
    else:
        group = sub[spec.group].iloc[keep[picked]]
        keys, _, gnote = top_categories(group, limits.max_series)
        notes += [gnote] if gnote else []
        codes = keys.cat.codes.to_numpy()
        groups = [(str(name), codes == i) for i, name in enumerate(keys.cat.categories)]
    series = tuple(
        Series(name, tuple(np.column_stack((px[rows], py[rows])).tolist())) for name, rows in groups
    )
    return ChartData(
        spec.kind,
        series=series,
        x_name=str(spec.x),
        y_name=str(spec.y),
        trend=trend,
        x_range=(x_lo, x_hi),
        r=r,
        notes=tuple(notes),
    )


def _least_squares(
    xs: np.ndarray, ys: np.ndarray
) -> tuple[tuple[float, float] | None, float | None]:
    """Slope and intercept of the least squares line of ``ys`` on ``xs``, and Pearson's r.

    Closed form from the centered sums, in one pass: on 3 M points it takes 20 ms, where
    ``np.polyfit`` (a least squares solve) plus ``np.corrcoef`` took 155 ms. ``einsum`` adds in
    this thread; ``dx @ dx`` wakes every BLAS thread for a sum too small to share (R-P8).

    Returns:
        ``(None, None)`` with fewer than 3 points or when either column is constant.
    """
    if xs.size < 3:
        return None, None
    dx, dy = xs - xs.mean(), ys - ys.mean()
    sxx, syy, sxy = (float(np.einsum("i,i->", a, b)) for a, b in ((dx, dx), (dy, dy), (dx, dy)))
    if sxx <= 0 or syy <= 0:
        return None, None
    slope = sxy / sxx
    return (slope, float(ys.mean()) - slope * float(xs.mean())), sxy / float(np.sqrt(sxx * syy))


# Steps the visible range of a scatter axis is cut into when its coordinates are rounded:
# 1,000x finer than a 1,000 px chart, so even zoomed in with the mouse wheel points stay put.
_SCREEN_STEPS = 1_000_000


def _screen_round(values: np.ndarray, low: float, high: float) -> np.ndarray:
    """``values`` rounded to the decimals that ``_SCREEN_STEPS`` of ``[low, high]`` need.

    ``1234.5678912`` on a range of 10,000 is sent as ``1234.57``: same pixel, a third of the
    characters. Never rounds to tens or more, so whole numbers stay exact.
    """
    span = high - low or abs(high) or 1.0
    decimals = max(0, int(np.ceil(-np.log10(span / _SCREEN_STEPS))))
    return np.round(values, decimals)


def _boxplot(df: pd.DataFrame, spec: DataSpec, limits: ChartLimits) -> ChartData:
    """One box per group (Tukey whiskers), quartiles on a sample, the most extreme outliers."""
    sub, notes = _used(df, spec, [spec.value, spec.x])
    values = sub[spec.value].to_numpy(dtype="float64", na_value=np.nan)
    finite = np.isfinite(values)
    sub, values = sub[finite], values[finite]
    if values.size == 0:
        return ChartData(spec.kind, notes=tuple(notes))
    if spec.x is None:
        parts = [(str(spec.value), values)]
        other = None
    else:
        k = min(spec.top_k, limits.max_shown_categories)
        keys, other, note = top_categories(sub[spec.x], k)
        notes += [note] if note else []
        codes = keys.cat.codes.to_numpy()
        parts = [(str(name), values[codes == i]) for i, name in enumerate(keys.cat.categories)]
    per_box = max(1, limits.max_outliers // len(parts))
    boxes, outliers = [], []
    for index, (_, part) in enumerate(parts):
        box, out = _box(part, per_box, limits)
        boxes.append(box)
        outliers += [(index, float(v)) for v in out]
    if values.size > limits.sample_rows:
        notes.append(f"Quartiles from a sample of {limits.sample_rows:,} values per box.")
    return ChartData(
        spec.kind,
        series=(Series(str(spec.value), tuple(boxes)),),
        categories=tuple(name for name, _ in parts),
        x_name=str(spec.x or ""),
        y_name=str(spec.value),
        other=other,
        outliers=tuple(outliers),
        notes=tuple(notes),
    )


def _box(
    values: np.ndarray, most: int, limits: ChartLimits
) -> tuple[tuple[float | int | None, ...], np.ndarray]:
    """One box (low whisker, quartiles, high whisker) and its ``most`` farthest outliers."""
    q1, median, q3 = np.quantile(sample_array(values, limits.sample_rows), [0.25, 0.5, 0.75])
    fence_low, fence_high = tukey_fences(q1, q3)
    inside = values[(values >= fence_low) & (values <= fence_high)]
    low, high = (inside.min(), inside.max()) if inside.size else (q1, q3)
    out = values[(values < fence_low) | (values > fence_high)]
    if out.size > most:
        out = out[np.argsort(-np.abs(out - median))[:most]]
    return tuple(_clean(v) for v in (low, q1, median, q3, high)), out


def _heatmap(df: pd.DataFrame, spec: DataSpec, limits: ChartLimits) -> ChartData:
    """``agg`` of ``value`` (or rows) for each pair of categories of ``x`` and ``y``."""
    sub, notes = _used(df, spec, [spec.x, spec.y, spec.value])
    if sub.empty:
        return ChartData(spec.kind, notes=tuple(notes))
    k = min(spec.top_k, limits.max_shown_categories)
    xs, _, xnote = top_categories(sub[spec.x], k)
    ys, _, ynote = top_categories(sub[spec.y], k)
    notes += [n for n in (xnote, ynote) if n]
    table, _ = _aggregate(sub, [xs, ys], spec.value, spec.agg)
    columns = tuple(str(c) for c in xs.cat.categories)
    rows = tuple(str(c) for c in ys.cat.categories)
    col_index = {c: i for i, c in enumerate(columns)}
    row_index = {r: i for i, r in enumerate(rows)}
    cells = tuple(
        [col_index[str(a)], row_index[str(b)], value]
        for (a, b), v in table.items()
        if (value := _clean(v)) is not None
    )
    finite = [c[2] for c in cells]
    return ChartData(
        spec.kind,
        series=(Series(value_name(spec), cells),),
        categories=columns,
        rows=rows,
        x_name=str(spec.x),
        y_name=str(spec.y),
        value_range=(float(min(finite)), float(max(finite))) if finite else (0.0, 0.0),
        notes=tuple(notes),
    )


# The function that computes the data of each kind.
_KINDS: Mapping[ChartKind, Callable[[pd.DataFrame, DataSpec, ChartLimits], ChartData]] = {
    ChartKind.BAR: _bars,
    ChartKind.LINE: _line,
    ChartKind.HISTOGRAM: _histogram,
    ChartKind.SCATTER: _scatter,
    ChartKind.BOXPLOT: _boxplot,
    ChartKind.PIE: _pie,
    ChartKind.HEATMAP: _heatmap,
}


def to_frame(data: ChartData) -> pd.DataFrame:
    """The data of a chart as a table, to show or download what the chart draws."""
    match data.kind:
        case ChartKind.LINE if data.time_axis:
            frames = [
                pd.DataFrame(list(s.data), columns=["date", s.name]).set_index("date")
                for s in data.series
            ]
            table = pd.concat(frames, axis=1) if frames else pd.DataFrame()
            table.index = pd.to_datetime(table.index, unit="ms")
            return table.reset_index()
        case ChartKind.BAR | ChartKind.PIE | ChartKind.HISTOGRAM | ChartKind.LINE:
            return pd.DataFrame(
                {s.name: list(s.data) for s in data.series},
                index=pd.Index(data.categories, name=data.x_name),
            ).reset_index()
        case ChartKind.SCATTER:
            return pd.DataFrame(
                [(s.name, x, y) for s in data.series for x, y in s.data],
                columns=["series", data.x_name, data.y_name],
            )
        case ChartKind.BOXPLOT:
            stats = ["low", "q1", "median", "q3", "high"]
            boxes = data.series[0].data if data.series else ()
            return pd.DataFrame(list(boxes), columns=stats).assign(group=list(data.categories))[
                ["group", *stats]
            ]
        case ChartKind.HEATMAP:
            cells = data.series[0].data if data.series else ()
            return pd.DataFrame(
                [(data.categories[i], data.rows[j], v) for i, j, v in cells],
                columns=[data.x_name, data.y_name, data.series[0].name if data.series else ""],
            )
