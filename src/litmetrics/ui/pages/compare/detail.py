"""Detail of one column in the Compare page: its verdict and distance, a chart of A against B
chosen by the user, and the table of its measures (or of its categories, or of its shared
values for an identifier).
"""

from itertools import pairwise

import pandas as pd
import streamlit as st

from litmetrics.config import CompareConfig
from litmetrics.core import compare
from litmetrics.core.schema import SemanticType
from litmetrics.ui import cache, charts, echarts, state, style, text, theme
from litmetrics.ui.pages.compare import shared

_CFG = CompareConfig

# Charts of a distribution, and the line under the selector that says what each one shows.
_CHARTS: dict[str, str] = {
    "Distribution": "Share of rows per bin, same bins for A and B.",
    "Cumulative": (
        "Share of rows below each value. The vertical line is the largest gap: the KS distance."
    ),
    "Quantiles": "Where each percentile of A moved to in B.",
}
_CHART_KEY = state.widget_key("compare_chart")
# Height of the charts.
_CHART_HEIGHT = "340px"
_QUANTILES_HEIGHT = "260px"
# Height (px) of the header of a table and of each of its rows, to fit tables to their rows.
_HEADER_PX = 36
_ROW_PX = 35


def detail(pair: shared.Pair, row: pd.Series) -> None:
    """Everything about one common column, laid out for the type it was compared as.

    Args:
        pair: The datasets compared.
        row: Its row of ``compare.compare_columns``.
    """
    name = str(row["column"])
    kind = SemanticType(row["compared_as"])
    result = cache.compare_column(
        pair.a.dataset_id, pair.b.dataset_id, pair.a.dataset.df, pair.b.dataset.df, name, kind
    )
    with style.card("compare_detail"):
        _header(row)
        if result.value_kind is not None:
            _distribution(result)
            _sample_note(pair)
        elif result.categories is not None:
            _categories(result)
        else:
            _identifiers(result)


def _header(row: pd.Series) -> None:
    """Name, type and measure on the left; verdict and distance on the right; then what the
    verdict means.
    """
    verdict = row["verdict"]
    with st.container(horizontal=True, horizontal_alignment="distribute", key="compare_head"):
        with st.container(gap=None, width="stretch"):
            st.subheader(text.md(row["column"]), anchor=False)
            st.caption(f"{row['semantic_type']} · compared with {row['method']}")
        with st.container(
            horizontal=True, vertical_alignment="center", width="content", gap="medium"
        ):
            st.badge(verdict, color=shared.VERDICT_COLORS[verdict])
            with st.container(gap=None, width="content", key="compare_distance"):
                st.markdown(f"**{row['distance']:.3f}**", text_alignment="right")
                st.caption("distance", text_alignment="right")
    with st.container(key="compare_explain"):
        st.markdown(shared.VERDICT_TEXT[verdict])


# Distributions: numbers, dates and text lengths


def _distribution(result: compare.ColumnComparison) -> None:
    """Chart picked by the user and the table of measures."""
    if not result.hist_edges:
        st.info("The column has no values in A nor in B.")
        return
    with st.container(horizontal=True, horizontal_alignment="distribute"):
        chart = state.kept_widget(
            st.segmented_control,
            "Chart",
            list(_CHARTS),
            # One key for every column: the chart stays when another column is opened.
            key=_CHART_KEY,
            default="Distribution",
            required=True,
            label_visibility="collapsed",
        )
        st.markdown(_LEGEND, width="content")
    st.caption(_CHARTS[chart])
    if result.value_kind == "length":
        st.caption("Length of the values, in characters: the words themselves are not compared.")
    kind = result.value_kind
    colors = theme.compare_colors()
    axis = charts.date_axis_formatter() if kind == "date" else None
    # One key for the three charts: switching updates the same chart, the page does not jump.
    key = f"compare_chart_{result.name}"
    if chart == "Cumulative":
        gap = result.gap
        at = None if gap is None or pd.isna(gap.at) else gap.at
        label = "" if at is None else f"Largest gap {gap.distance:.1%} at {shared.value(at, kind)}"
        option = charts.compare_cdf_options(
            list(result.cdf_x), list(result.cdf_a), list(result.cdf_b), at, label, colors, axis
        )
        echarts.show(option, key=key, height=_CHART_HEIGHT)
    elif chart == "Quantiles":
        table = result.quantiles
        assert table is not None  # Set with value_kind.
        texts_b = [
            f"{shared.value(b, kind)} ({shared.change(c)})" if kind != "date" else
            shared.value(b, kind)
            for b, c in zip(table["b"], table["change"], strict=True)
        ]  # fmt: skip
        option = charts.compare_quantiles_options(
            list(table["measure"]),
            [float(v) for v in table["a"]],
            [float(v) for v in table["b"]],
            [shared.value(v, kind) for v in table["a"]],
            texts_b,
            colors,
            axis,
        )
        echarts.show(option, key=key, height=_QUANTILES_HEIGHT)
    else:
        edges = result.hist_edges
        labels = [
            f"{shared.value(lo, kind)} to {shared.value(hi, kind)}" for lo, hi in pairwise(edges)
        ]
        option = charts.compare_histogram_options(
            labels, list(result.hist_a), list(result.hist_b), colors
        )
        echarts.show(option, key=key, height=_CHART_HEIGHT)
        with st.container(horizontal=True, horizontal_alignment="distribute"):
            st.caption(shared.value(edges[0], kind), width="content")
            st.caption(shared.value(edges[-1], kind), width="content")
    _measures(result)


def _measures(result: compare.ColumnComparison) -> None:
    """Mean, median, std. dev., min and max of A and B, their difference and change."""
    table = result.measures
    assert table is not None  # Set with value_kind.
    kind = result.value_kind
    is_date = kind == "date"

    def side(key: str, v: float) -> str:
        return shared.spread(v, kind) if key == "Std. dev." else shared.value(v, kind)

    shown = pd.DataFrame(
        {
            "measure": table["measure"],
            "a": [side(m, v) for m, v in zip(table["measure"], table["a"], strict=True)],
            "b": [side(m, v) for m, v in zip(table["measure"], table["b"], strict=True)],
            # Differences of dates are widths: in days, like their std. dev.
            "diff": [shared.difference(v, kind) for v in table["diff"]],
            # Relative to a date (seconds since 1970) a change means nothing.
            "change": ["—" if is_date else shared.change(v) for v in table["change"]],
        }
    )
    right = "right"
    st.dataframe(
        shown,
        hide_index=True,
        height=_HEADER_PX + _ROW_PX * len(shown),
        row_height=_ROW_PX,
        column_config={
            "measure": st.column_config.TextColumn("Measure"),
            "a": st.column_config.TextColumn("A", alignment=right),
            "b": st.column_config.TextColumn("B", alignment=right),
            "diff": st.column_config.TextColumn(f"B {shared.MINUS} A", alignment=right),
            "change": st.column_config.TextColumn(
                "Change", alignment=right, help="B against A, as a share of A"
            ),
        },
    )


def _sample_note(pair: shared.Pair) -> None:
    """Say that the distance, quantiles and charts come from a sample, when they do."""
    n = _CFG.sample_rows
    if max(pair.a.dataset.n_rows, pair.b.dataset.n_rows) > n:
        st.caption(
            f":material/info: Distance, percentiles and charts computed on a random sample of "
            f"up to {n:,} values per side. Mean, min and max are exact."
        )


# Categories and identifiers


def _categories(result: compare.ColumnComparison) -> None:
    """Share of each category in A and in B, and the change in percentage points."""
    table = result.categories
    assert table is not None
    st.dataframe(
        table,
        hide_index=True,
        height=_HEADER_PX + _ROW_PX * len(table),
        row_height=_ROW_PX,
        column_config={
            "category": st.column_config.TextColumn("Category", pinned=True),
            "pct_a": st.column_config.ProgressColumn(
                "A", format="%.1f%%", min_value=0, max_value=100, color="primary"
            ),
            "pct_b": st.column_config.ProgressColumn(
                "B", format="%.1f%%", min_value=0, max_value=100, color="yellow"
            ),
            "change_pp": st.column_config.NumberColumn(
                "Change", format="%+.1f pp", help="B - A, in percentage points"
            ),
        },
    )
    note = "Share of the non-missing values of each side. A category missing from B is 0.0%."
    if result.other_categories:
        note += f" {result.other_categories:,} smaller categories not listed."
    st.caption(note)


def _identifiers(result: compare.ColumnComparison) -> None:
    """Distinct values of each side and how many are in both."""
    union = result.distinct_a + result.distinct_b - result.shared
    in_a, in_b, both = st.columns(3)
    in_a.metric("Distinct in A", f"{result.distinct_a:,}", border=True)
    in_b.metric("Distinct in B", f"{result.distinct_b:,}", border=True)
    both.metric(
        "In both",
        f"{result.shared:,}",
        f"{result.shared / union:.1%} of all the values" if union else None,
        delta_color="off",
        delta_arrow="off",
        border=True,
    )
    st.caption(
        "An identifier has a different value in every row: its values are not compared as a "
        "distribution, only whether B keeps the ids of A. The distance is the share of the ids "
        "that are only in one side."
    )


# Help


# Legend of the charts: A as a filled square, B as an outline, as they are drawn.
_LEGEND = ":primary[\u25a0] A \u2003 :yellow[\u25a1] B"


def about() -> None:
    """How the page measures change, for users new to comparing datasets."""
    with st.expander("About this page", icon=":material/help:"):
        st.markdown(
            f"""
Each column in both datasets gets a **distance** from 0 (same values) to 1 (nothing in
common), measured for its type:

- **Numbers and dates**: Kolmogorov-Smirnov (KS), the largest gap between the share of rows
  of A and of B below some value. The *Cumulative* chart draws it as a vertical line.
- **Categories and booleans**: total variation distance (TVD), the share of rows that would
  have to change category for B to look like A.
- **Text**: KS on the length of the values: the words themselves are not compared.
- **Identifiers**: the share of the ids that are only in one of the two datasets.
- A column whose type changed (yes / no written as 1 / 0) is compared as categories.

Both KS and TVD read as "the share of the values that moved", so one rule gives the verdict:
**Same** below {_CFG.same_below:g}, **Large change** above {_CFG.large_above:g}, **Small
change** in between. With few rows, chance alone moves the distance: a small change between
two small files may be noise.

With more than {_CFG.sample_rows:,} rows, KS, percentiles and charts use a random sample of
up to that many values per side. Counts, means, min and max are exact.
"""
        )
