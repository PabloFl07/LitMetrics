"""The whole chart as a file: Reset, and "Save / load" next to it above the editor. The file is
written and read by ``core/visualize/saved.py``; here the widgets are set from it.
"""

from collections.abc import Collection

import streamlit as st

from litmetrics.core import visualize as viz
from litmetrics.ui import state, text
from litmetrics.ui.pages.visualize import filters, keys, style_controls
from litmetrics.ui.pages.visualize.data_controls import (
    BINS,
    MAX_MIN_ROWS,
    MIN_TOP_K,
    most_categories,
)


def actions(
    spec: viz.DataSpec,
    chart_style: viz.StyleSpec,
    hints: viz.ColumnHints,
    columns: tuple[str, ...],
) -> None:
    """Reset the options of this kind; save or load the whole chart as JSON."""
    st.button(
        "Reset",
        icon=":material/restart_alt:",
        key="viz_reset",
        on_click=_reset,
        args=(spec.kind,),
        help=f"Back to the starting options of the {spec.kind} chart, filters included.",
    )
    # Stretched: next to "Reset" in a narrow editor, a content-width label was cut short.
    with st.popover("Save / load", icon=":material/save:", width="stretch"):
        name = state.kept_widget(
            st.text_input,
            "File name",
            key="viz_config_name",
            placeholder=f"chart_{spec.kind}",
            help="Saved as JSON; “.json” is added if missing.",
        )
        st.download_button(
            "Save configuration",
            viz.chart_json(spec, chart_style, auto_title=style_controls.auto_title(spec, hints)),
            file_name=viz.config_file_name(name, spec.kind),
            mime="application/json",
            icon=":material/download:",
            on_click="ignore",
        )
        key = f"viz_config_file_{state.chart_config_uploads()}"
        st.file_uploader(
            "Load a configuration",
            type=["json"],
            key=key,
            on_change=_load_config,
            args=(key, hints, columns),
        )


def _reset(kind: viz.ChartKind) -> None:
    """Callback of "Reset": the options of ``kind`` back to where the page starts, no filter."""
    state.forget_widgets(keys.kind_keys(kind))
    filters.drop_all()


def _load_config(key: str, hints: viz.ColumnHints, columns: Collection[str]) -> None:
    """Callback of the configuration uploader: check the file and set every widget from it.

    Columns that do not exist or do not fit are left out with a warning (``fit_to_dataset``);
    an unreadable file changes nothing.
    """
    file = state.get_widget(key)
    # A new uploader next run: this one would keep showing the file.
    state.count_chart_config_upload()
    if file is None:
        return
    try:
        spec, chart_style = viz.parse_chart(file.getvalue())
    except ValueError as e:
        state.set_chart_config_messages([("error", f"Could not load {file.name}: {e}")])
        return
    spec, problems = viz.fit_to_dataset(spec, columns, hints, state.get_skipped_columns())
    if spec.kind not in viz.available_kinds(hints):
        state.set_chart_config_messages(
            [("error", f"This dataset has no columns for a {spec.kind} chart.")]
        )
        return
    _apply_config(spec, chart_style, hints)
    found = [("warning", p) for p in problems] or [("success", f"Loaded {file.name}.")]
    state.set_chart_config_messages(found)


def _apply_config(spec: viz.DataSpec, chart_style: viz.StyleSpec, hints: viz.ColumnHints) -> None:
    """Set the widgets of ``spec.kind`` to ``spec`` and ``chart_style``. From a callback.

    Starts from a reset kind, so whatever the file does not say takes its default. Values are
    brought inside the bounds of the widgets (bins, dates, ranges), which raise otherwise.
    """
    kind = spec.kind
    state.forget_widgets(keys.kind_keys(kind))
    state.put_widget(keys.dataset_key("kind"), kind)
    for role in viz.ROLES[kind]:
        value = getattr(spec, role.field)
        # A required role without a column is filled by the editor.
        if value is not None or not role.required:
            state.put_widget(keys.kind_key(kind, role.field), value)
    state.put_widget(keys.kind_key(kind, "agg"), spec.agg)
    state.put_widget(keys.kind_key(kind, "bins"), min(max(spec.bins, BINS[0]), BINS[1]))
    state.put_widget(keys.kind_key(kind, "unit"), spec.time_unit)
    state.put_widget(
        keys.kind_key(kind, "top_k"), min(max(spec.top_k, MIN_TOP_K), most_categories(kind))
    )
    state.put_widget(keys.kind_key(kind, "trim"), spec.trim)
    state.put_widget(keys.kind_key(kind, "min_rows"), min(max(spec.min_rows, 1), MAX_MIN_ROWS))
    filters.apply(spec.filters, hints)
    for field, key in keys.STYLE.items():
        value = getattr(chart_style, field)
        if field == "color" and value is None:
            continue
        state.put_widget(key, value)


def messages() -> None:
    """What the last configuration load said: shown once."""
    show = {"error": st.error, "warning": st.warning, "success": st.success}
    for level, message in state.pop_chart_config_messages():
        # Messages quote column and file names: drawn as written.
        show[level](text.md(message))
