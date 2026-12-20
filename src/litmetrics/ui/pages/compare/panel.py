"""Columns panel of the Compare page: the common columns, the most changed first, as a list
or as a matrix of the change of their key measures. Picking a row opens that column in the
detail.
"""

from collections.abc import Sequence
from typing import Literal

import pandas as pd
import streamlit as st

from litmetrics.config import CompareConfig
from litmetrics.core import compare
from litmetrics.ui import charts, state, style, text, theme
from litmetrics.ui.pages.compare import shared

type Filter = Literal["all", "changed", "same"]
type Changes = Sequence[compare.ColumnChange]

_VIEW_KEY = state.widget_key("compare_view")
_FILTER_KEY = state.widget_key("compare_filter")
_VIEWS = ("List", "Matrix")
_FILTER_LABELS: dict[Filter, str] = {"all": "All", "changed": "Changed", "same": "Same"}
# From this many rows the list scrolls inside a box of this height (px), so the detail next to
# it stays in view.
_LIST_SCROLL_ROWS = 12
_LIST_HEIGHT = 700
# Verdict dot of a row of the list (a filled circle: Material icons are drawn as outlines).
_DOT = "\u25cf"
# Filled square of the legend of the matrix.
_SQUARE = "\u25a0"
# Most opacity of a cell of the matrix, so its number stays readable on it.
_MATRIX_ALPHA = 0.7


def current_view() -> str:
    """View of the panel the user chose ("List" or "Matrix"), read before it is drawn: the
    page sizes the panel by it.
    """
    view = state.get_widget(_VIEW_KEY)
    return view if view in _VIEWS else "List"


def panel(changes: Changes, structure: compare.Structure) -> compare.ColumnChange:
    """The panel, with its view and filter controls and the columns only in one side.

    Args:
        changes: Output of ``compare.compare_columns``, the most changed first.
        structure: Columns of A and B.

    Returns:
        The column to show in the detail: the one the user picked, else the most changed one.
    """
    with style.card("compare_panel"):
        st.markdown("**Columns · most changed first**")
        view = state.kept_widget(
            st.segmented_control,
            "View",
            list(_VIEWS),
            key=_VIEW_KEY,
            default="List",
            required=True,
            label_visibility="collapsed",
        )
        changed = len(_filtered(changes, "changed"))
        counts: dict[Filter, int] = {
            "all": len(changes),
            "changed": changed,
            "same": len(changes) - changed,
        }
        shown_filter: Filter = state.kept_widget(
            st.segmented_control,
            "Show",
            list(_FILTER_LABELS),
            key=_FILTER_KEY,
            default="all",
            required=True,
            format_func=lambda f: f"{_FILTER_LABELS[f]} {counts[f]}",
            label_visibility="collapsed",
            width="stretch",
        )
        shown = _filtered(changes, shown_filter)
        picked = _picked(changes)
        if not shown:
            st.caption("No column in this group.")
        elif view == "Matrix":
            _matrix(shown, shown_filter)
        else:
            # The position in the whole list names the row: it does not change with the filter,
            # and column names may hold any character.
            _list([(i, c) for i, c in enumerate(changes) if c in shown], picked)
        _footer(structure)
    return picked


def _filtered(changes: Changes, shown: Filter) -> Changes:
    """Columns of ``changes`` in group ``shown``, keeping their order."""
    if shown == "all":
        return changes
    return [c for c in changes if (c.verdict == "Same") == (shown == "same")]


def _picked(changes: Changes) -> compare.ColumnChange:
    """Column the user picked, if it is still a common column, else the most changed one."""
    name = state.get_compare_column()
    return next((c for c in changes if c.name == name), changes[0])


# List


def _list(shown: list[tuple[int, compare.ColumnChange]], picked: compare.ColumnChange) -> None:
    """One clickable row per column: verdict dot, name, type and distance.

    Each row holds a button laid over it (``styles``: ``compare_pick_``), labelled with the
    column, its verdict and distance for screen readers; the dot shows the verdict to the eye.
    """
    height = _LIST_HEIGHT if len(shown) > _LIST_SCROLL_ROWS else "content"
    with st.container(height=height, border=False, gap=None, key="compare_list"):
        for position, row in shown:
            name, verdict = row.name, row.verdict
            selected = row is picked
            key = f"compare_rowsel_{position}" if selected else f"compare_row_{position}"
            color = shared.VERDICT_COLORS[verdict]
            # wrap=False: a long name wraps inside its own cell, the distance stays on the right.
            with st.container(
                key=key, horizontal=True, vertical_alignment="center", gap="small", wrap=False
            ):
                st.markdown(f":{color}[{_DOT}]", width="content")
                # The type as a caption: smaller than the name in every variant.
                with st.container(gap=None, width="stretch"):
                    st.markdown(text.code(name))
                    st.caption(str(row.semantic_type))
                st.markdown(f"`{row.distance:.3f}`", width="content")
                st.button(
                    f"{text.md(name)}: {verdict}, distance {row.distance:.3f}",
                    key=f"compare_pick_{position}",
                    help=verdict,
                    on_click=state.set_compare_column,
                    args=(name,),
                    type="tertiary",
                )


# Matrix


def _matrix(shown: Changes, shown_filter: Filter) -> None:
    """Heatmap of the change of B in the key measures, one row per column.

    Blue where B is lower, yellow where it is higher; the color is full at
    ``CompareConfig.matrix_saturation``. Selecting a row opens that column.
    """
    colors = theme.compare_colors()
    names = [c.name for c in shown]
    cells = pd.DataFrame(
        {
            "column": names,
            "distance": [c.distance for c in shown],
            **{
                key: [c.changes.get(key, float("nan")) for c in shown]
                for key in compare.CHANGE_MEASURES
            },
        }
    )
    saturation = CompareConfig.matrix_saturation

    def change_color(v: float) -> str:
        if pd.isna(v) or v == 0:
            return ""
        alpha = min(abs(v) / saturation, 1.0) * _MATRIX_ALPHA
        return f"background-color: {charts.with_alpha(colors.b if v > 0 else colors.a, alpha)}"

    def distance_color(v: float) -> str:
        return f"background-color: {charts.with_alpha(colors.a, min(v, 1.0) * _MATRIX_ALPHA)}"

    # Text written here, not with ``Styler.format``: the table shows a missing number as
    # "None" whatever the format says, and a column without the measure must read "—".
    shown_text = cells.assign(
        distance=[f"{v:.3f}" for v in cells["distance"]],
        **{name: [shared.change(v) for v in cells[name]] for name in compare.CHANGE_MEASURES},
    )
    css = pd.DataFrame("", index=cells.index, columns=cells.columns).assign(
        distance=[distance_color(v) for v in cells["distance"]],
        **{name: [change_color(v) for v in cells[name]] for name in compare.CHANGE_MEASURES},
    )
    styled = shown_text.style.apply(lambda _: css, axis=None)
    key = state.widget_key(f"compare_matrix_{shown_filter}")
    st.dataframe(
        styled,
        hide_index=True,
        on_select=lambda: _on_matrix_pick(key, names),
        selection_mode="single-row",
        key=key,
        column_config={
            "column": st.column_config.TextColumn("Column", pinned=True),
            "distance": st.column_config.TextColumn(
                "Distance", alignment="right", help="From 0 (same values) to 1"
            ),
            **{
                name: st.column_config.TextColumn(
                    label,
                    width="small",
                    alignment="right",
                    help=f"Change of the {label.lower()} of B against A",
                )
                for name, label in compare.CHANGE_MEASURES.items()
            },
        },
    )
    st.caption(
        f":primary[{_SQUARE}] Lower in B · :yellow[{_SQUARE}] Higher in B · "
        f"full color at ±{saturation:.0%}. Distance: darker is more changed. "
        "Categorical, date and text columns have no numeric measures (—)."
    )


def _on_matrix_pick(key: str, names: list[str]) -> None:
    """Open the column of the row selected in the matrix."""
    rows = state.widget_value(key).selection.rows
    if rows:
        state.set_compare_column(names[rows[0]])


# Footer


def _footer(structure: compare.Structure) -> None:
    """Columns only in A (struck through: gone from B) and only in B (in the text color of B,
    from the stylesheet).
    """
    if not (structure.only_a or structure.only_b):
        return
    with st.container(key="compare_panel_footer", gap="xsmall"):
        if structure.only_a:
            names = ", ".join(f":red[~~{text.md(n)}~~]" for n in structure.only_a)
            st.caption(f"Only in A: {names}")
        if structure.only_b:
            names = ", ".join(f"**{text.md(n)}**" for n in structure.only_b)
            with st.container(key="compare_only_b"):
                st.caption(f"Only in B: {names}")
