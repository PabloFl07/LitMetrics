"""Tab Data of the chart editor: the columns of the chart and the options that change its data."""

from dataclasses import replace
from typing import Any

import streamlit as st

from litmetrics.config import VisualizeConfig
from litmetrics.core import visualize as viz
from litmetrics.ui import state, text
from litmetrics.ui.pages.visualize import keys

# Ends of the "Bins" / "Intervals" slider, and lowest "Categories shown".
BINS = (5, 100)
MIN_TOP_K = 3
# Highest "Min rows per interval" (``DataSpec`` takes up to 1,000).
MAX_MIN_ROWS = 1_000
# Aggregations whose values add up, so series of them can be stacked: a stack of means is a
# sum of means, which no row has.
ADDITIVE = frozenset({viz.Agg.COUNT, viz.Agg.SUM})

_K = viz.ChartKind


def draw(kind: viz.ChartKind, hints: viz.ColumnHints, skipped: tuple[str, ...]) -> viz.DataSpec:
    """Columns of each role of ``kind`` and the options that change the data (no filters).

    ``skipped`` are the columns of "Skip columns": not in ``hints``, only listed at the end.
    """
    default = viz.default_spec(kind, hints) or viz.DataSpec(kind)
    spec = viz.DataSpec(kind, **_columns(kind, hints, default))
    spec = _aggregation(spec, default)
    spec = _axis(spec, default, numeric_x=spec.x in hints.numeric)
    left_out = [*hints.left_out, *((name, "skipped") for name in skipped)]
    if left_out:
        names = ", ".join(f"{text.md(name)} ({why})" for name, why in left_out)
        st.caption(f"Not offered: {names}.")
    return spec


def _columns(
    kind: viz.ChartKind, hints: viz.ColumnHints, default: viz.DataSpec
) -> dict[str, str | None]:
    """The column picked for each role of ``kind``: attribute of ``DataSpec`` -> column."""
    picked: dict[str, str | None] = {}
    for role in viz.ROLES[kind]:
        # Dataset order: the person knows where their columns are; no ranking (README).
        columns = hints.columns_for(role.accepts)
        options = list(columns) if role.required else [None, *columns]
        key = keys.kind_key(kind, role.field)
        used = {v for v in picked.values() if v is not None}
        free = _free_column(getattr(default, role.field), options, used, role.required)
        # Unfit: a column that is no longer offered, or that an earlier role already uses
        # (never left by ``_swap_repeated``, but a dataset or a loaded configuration can).
        value = state.settle_widget(
            key, lambda v, options=options, used=used: v in options and v not in used, free
        )
        picked[role.field] = state.kept_widget(
            st.selectbox,
            role.label,
            options,
            key=key,
            format_func=str,
            # A None value shows the placeholder instead of an option.
            placeholder="None",
            help=role.help or None,
            on_change=_swap_repeated,
            # The current column, read when the user changes it: the callback runs after.
            args=(kind, role.field, value),
        )
    return picked


def _aggregation(spec: viz.DataSpec, default: viz.DataSpec) -> viz.DataSpec:
    """How the value column is aggregated, when the chart has one and there is a choice."""
    kind = spec.kind
    aggs = viz.AGGREGATIONS.get(kind, viz.DEFAULT_AGGREGATIONS)
    if spec.value is None or not aggs:
        return spec
    key = keys.kind_key(kind, "agg")
    agg = state.settle_widget(
        key, aggs.__contains__, default.agg if default.agg in aggs else aggs[0]
    )
    if len(aggs) > 1:
        agg = state.kept_widget(
            st.segmented_control,
            "Aggregation",
            aggs,
            key=key,
            format_func=str.capitalize,
            required=True,
        )
    return replace(spec, agg=viz.Agg(agg))


def _axis(spec: viz.DataSpec, default: viz.DataSpec, *, numeric_x: bool) -> viz.DataSpec:
    """The options of how the axis is cut: intervals, time unit, categories and extremes."""
    kind = spec.kind
    # Bars and lines of a numeric x are drawn over intervals.
    on_intervals = kind in (_K.BAR, _K.LINE) and numeric_x
    if kind == _K.HISTOGRAM or on_intervals:
        spec = replace(spec, bins=_bins(kind))
    if kind == _K.LINE and not numeric_x:
        unit = state.kept_widget(
            st.selectbox, "Time unit", list(viz.TimeUnit), key=keys.kind_key(kind, "unit"),
            format_func=str.capitalize,
        )  # fmt: skip
        spec = replace(spec, time_unit=viz.TimeUnit(unit))
    if kind in (_K.PIE, _K.BOXPLOT, _K.HEATMAP) or (kind == _K.BAR and not numeric_x):
        most = most_categories(kind)
        top = state.kept_widget(
            st.slider, "Categories shown", MIN_TOP_K, most, key=keys.kind_key(kind, "top_k"),
            default=min(default.top_k, most),
            help="The most frequent; the rest are grouped in “Other”.",
        )  # fmt: skip
        spec = replace(spec, top_k=top)
    if kind in (_K.HISTOGRAM, _K.LINE) or on_intervals:
        trim = state.kept_widget(
            st.toggle, "Trim extreme values", key=keys.kind_key(kind, "trim"), default=True,
            help="Leave out a few extreme values (placeholder dates, typos) that squash the chart.",
        )  # fmt: skip
        spec = replace(spec, trim=trim)
    if on_intervals and spec.value and spec.agg not in ADDITIVE:
        least = state.kept_widget(
            st.number_input, "Min rows per interval", 1, MAX_MIN_ROWS,
            key=keys.kind_key(kind, "min_rows"), default=viz.MIN_ROWS, step=1,
            help=f"An interval with fewer rows gets no {spec.agg}: from a handful of rows it "
            "makes spikes and drops that look like a trend. 1 draws every interval.",
        )  # fmt: skip
        spec = replace(spec, min_rows=int(least))
    return spec


def _bins(kind: viz.ChartKind) -> int:
    """Bars of a histogram, or intervals of a numeric x axis."""
    if kind == _K.HISTOGRAM:
        return state.kept_widget(
            st.slider,
            "Bins",
            *BINS,
            key=keys.kind_key(kind, "bins"),
            default=viz.HISTOGRAM_BINS,
        )
    return state.kept_widget(
        st.slider, "Intervals", *BINS, key=keys.kind_key(kind, "bins"), default=viz.AXIS_INTERVALS,
        help="Intervals of the same width the x axis is cut in.",
    )  # fmt: skip


def most_categories(kind: viz.ChartKind) -> int:
    """Highest "Categories shown" of ``kind``."""
    return VisualizeConfig.max_slices if kind == _K.PIE else VisualizeConfig.max_shown_categories


def _swap_repeated(kind: viz.ChartKind, field: str, old: str | None) -> None:
    """Callback of a column selector: a chart uses each column once (X and Y of a scatter,
    rows and columns of a heatmap, category and split of a bar chart).

    If the new column is already in another role, that role takes the old column of this
    one: picking Y's column as X swaps the axes.
    """
    new = state.get_widget(keys.kind_key(kind, field))
    if new is None:
        return
    for role in viz.ROLES[kind]:
        key = keys.kind_key(kind, role.field)
        if role.field != field and state.get_widget(key) == new:
            # None in a required role is refilled with a free column on the next run.
            state.set_widget(key, old)


def _free_column(
    preferred: str | None, options: list[Any], used: set[str], required: bool
) -> str | None:
    """``preferred`` if it fits and is not used yet; else the first free option of a required
    role, or None for an optional one.
    """
    if preferred in options and preferred not in used:
        return preferred
    if not required:
        return None
    return next((o for o in options if o not in used), None)
