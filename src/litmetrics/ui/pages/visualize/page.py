"""Entry point of the Visualization page: the chart kinds, the editor and the chart with the data
behind it.
"""

import time
from dataclasses import replace

import pandas as pd
import streamlit as st

from litmetrics.config import VisualizeConfig
from litmetrics.core import visualize as viz
from litmetrics.ui import cache, echarts, opened, skip, state, text, theme
from litmetrics.ui.charts import builder
from litmetrics.ui.pages.visualize import (
    configuration,
    data_controls,
    filters,
    keys,
    style_controls,
)

_KIND_LABELS = {
    viz.ChartKind.BAR: ":material/bar_chart: Bar",
    viz.ChartKind.LINE: ":material/show_chart: Line",
    viz.ChartKind.HISTOGRAM: ":material/equalizer: Histogram",
    viz.ChartKind.SCATTER: ":material/scatter_plot: Scatter",
    viz.ChartKind.BOXPLOT: ":material/candlestick_chart: Boxplot",
    viz.ChartKind.PIE: ":material/donut_large: Pie",
    viz.ChartKind.HEATMAP: ":material/grid_on: Heatmap",
}


def visualize_page() -> None:
    """Entry point registered in app.py."""
    if state.get_dataset() is None or state.get_dataset_id() is None:
        st.info("Load a file in the Load page to draw charts.", icon=":material/upload_file:")
        return
    _workspace()


@st.fragment
def _workspace() -> None:
    """Chart picker, editor and chart. A fragment: editing reruns only this (R-V4)."""
    whole = opened.active()
    skip.skip_selector(whole.schema)
    skipped = state.get_skipped_columns()
    # Only the offered columns depend on what is skipped: the hints are computed on the view
    # without those columns, under its own id (``opened.without``), as in Profile. The chart
    # data only reads the columns of the chart, never skipped ones: it keeps the id of the
    # whole dataset, so skipping a column does not throw its cache away.
    view = opened.without(whole, skipped)
    hints = cache.column_hints(view.dataset_id, view.df, view.schema)
    kinds = viz.available_kinds(hints)
    if not kinds:
        what = "the columns not skipped have no" if skipped else "the dataset has no"
        st.warning(f"Nothing to draw: {what} numbers, dates or categories.")
        return
    kind = _kind_picker(kinds)
    editor, canvas = st.columns([1, 2.7], gap="medium")
    with editor:
        # Filled once the spec and the style are known, but drawn above the tabs.
        actions = st.container(horizontal=True, vertical_alignment="center")
        notices = st.container()
        data_tab, filter_tab, style_tab = st.tabs(
            [":material/dataset: Data", ":material/filter_alt: Filters", ":material/palette: Style"]
        )
        with data_tab:
            spec = data_controls.draw(kind, hints, skipped)
        with filter_tab:
            spec = replace(spec, filters=filters.draw(hints))
        with style_tab:
            chart_style = style_controls.draw(spec, hints)
        with actions:
            configuration.actions(spec, chart_style, hints, tuple(whole.df.columns))
        with notices:
            configuration.messages()
    with canvas:
        _chart(whole.dataset_id, whole.df, spec, chart_style)


def _kind_picker(kinds: tuple[viz.ChartKind, ...]) -> viz.ChartKind:
    """Chart kinds the dataset has columns for."""
    kind = state.kept_widget(
        st.pills,
        "Chart",
        kinds,
        format_func=_KIND_LABELS.__getitem__,
        key=keys.dataset_key("kind"),
        default=kinds[0],
        fits=kinds.__contains__,
        required=True,
        label_visibility="collapsed",
    )
    return viz.ChartKind(kind)


# Chart


def _chart(
    dataset_id: str, df: pd.DataFrame, spec: viz.DataSpec, chart_style: viz.StyleSpec
) -> None:
    """Draw the chart, say what was cut, and show the data it was drawn from."""
    start = time.perf_counter()
    try:
        data = cache.chart_data(dataset_id, df, spec)
    except ValueError as e:
        st.warning(text.md(e))
        return
    data_ms = (time.perf_counter() - start) * 1000
    if not data.series:
        st.info("Nothing to draw: no row is left with a value in every column chosen.")
        if data.notes:
            st.caption(" ".join(f":material/info: {text.md(n)}" for n in data.notes))
        return
    start = time.perf_counter()
    option = builder.build_option(data, chart_style, theme.chart_colors())
    option_ms = (time.perf_counter() - start) * 1000
    # One key for every chart (R-V5): changing parameters updates it instead of remounting it.
    echarts.show(option, key="viz_chart", height=f"{chart_style.height}px")
    if data.notes:
        st.caption(" ".join(f":material/info: {text.md(n)}" for n in data.notes))
    # The expander reports whether it is open (``on_change="rerun"``) and only builds its
    # content then. Collapsed, Streamlit still sends and renders what is inside: a 10,000 point
    # scatter was a 390 KB CSV and its table on every click of any control.
    table_box = st.expander(
        "Data behind the chart", icon=":material/table:", key="viz_data_open", on_change="rerun"
    )
    if table_box.open:
        with table_box:
            _data_table(dataset_id, df, spec, data, data_ms, option_ms)


def _data_table(
    dataset_id: str,
    df: pd.DataFrame,
    spec: viz.DataSpec,
    data: viz.ChartData,
    data_ms: float,
    option_ms: float,
) -> None:
    """The rows the chart was drawn from, and a CSV built only when it is downloaded. With
    filters, also the same chart data without them: the table stays the filtered one.
    """
    table = viz.to_frame(data)
    if VisualizeConfig.show_timings:
        st.caption(
            f"{data.elements:,} elements sent · data {data_ms:.0f} ms (cached after the first "
            f"time) · option {option_ms:.1f} ms"
        )
    st.dataframe(table, height=260, hide_index=True)
    stem = f"{spec.kind}_{spec.x or spec.value}"
    with st.container(horizontal=True):
        st.download_button(
            "Download CSV",
            # A callable runs only on click, in its own thread: no CSV is built on every rerun.
            lambda: table.to_csv(index=False).encode(),
            file_name=f"{stem}.csv",
            mime="text/csv",
            icon=":material/download:",
            on_click="ignore",
        )
        if spec.filters:
            unfiltered = replace(spec, filters=())
            st.download_button(
                "Download unfiltered",
                # Aggregated only on click (cached like any chart): every row, as if the
                # filters were removed, while the table and the chart keep them.
                lambda: (
                    viz.to_frame(cache.chart_data(dataset_id, df, unfiltered))
                    .to_csv(index=False)
                    .encode()
                ),
                file_name=f"{stem}_unfiltered.csv",
                mime="text/csv",
                icon=":material/filter_alt_off:",
                on_click="ignore",
                help="The same chart data without the filters: every row is counted.",
            )
