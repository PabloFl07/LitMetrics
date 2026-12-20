"""Inspector of one column in the Columns tab: its headline measures and charts, laid out for its
semantic type.
"""

import pandas as pd
import streamlit as st

from litmetrics.config import ProfileConfig
from litmetrics.core import columns as cols
from litmetrics.core import quality
from litmetrics.core.schema import SemanticType
from litmetrics.ui import cache, charts, echarts, state, text, theme
from litmetrics.ui.pages.profile import shared
from litmetrics.ui.pages.profile.measure_tables import (
    BLANK_HELP,
    GROUPS,
    MEASURES,
    REPEATED_HELP,
    format_stat,
    with_labels,
)

_CFG = ProfileConfig

# Height of the small charts of the date and text column inspectors.
_CHART_HEIGHT = "200px"
# Height of the histogram / boxplot of the numeric column inspector.
_INSPECT_CHART_HEIGHT = "240px"
# Material icon of each chart of the numeric column inspector.
_NUMERIC_CHART_ICONS = {"Histogram": "bar_chart", "Boxplot": "candlestick_chart"}


def inspector(active: shared.Active, name: str) -> None:
    """Everything about one column, laid out for its semantic type.

    Only that column is computed (``cache.inspect_column``), not the table of its type.
    """
    dataset_id, dataset = active.whole.dataset_id, active.whole.dataset
    df = dataset.df
    kind = active.view.schema.type_of(name)
    base = cache.base_profile(dataset_id, df).by_column.loc[name]
    # Keyed: styles.css gives the inspector a shadow.
    with st.container(border=True, key="inspector"):
        st.subheader(text.md(name), anchor=False)
        st.caption(
            f"{kind.value} · pandas type `{df[name].dtype}` · {base['missing_pct']:.1f}% missing"
        )
        if base["missing"] == dataset.n_rows:
            st.info("The column has no values.")
            return
        when = now() if kind in cols.DATE_TYPES else None
        table, detail = cache.inspect_column(dataset_id, df, name, kind, dataset.unparsed, when)
        if kind in cols.NUMERIC_TYPES:
            stats = with_labels(table).iloc[0]
            # Infinite values are not missing, but every measure ignores them.
            if not stats["count"]:
                st.info("The column has no finite values.")
                return
            _inspect_numeric(name, stats, detail)
        elif kind in cols.CATEGORICAL_TYPES:
            _inspect_categorical(table.iloc[0])
            _top_values(name, detail)
        elif kind in cols.DATE_TYPES:
            _inspect_dates(name, table.iloc[0], detail)
        else:
            _inspect_text(name, kind, table.iloc[0], detail)
        if kind not in cols.CATEGORICAL_TYPES:
            shared.sample_note(dataset, "Charts are")


def _inspect_numeric(name: str, stats: pd.Series, detail: cols.ColumnDetail) -> None:
    """Headline measures, histogram or boxplot, and every measure in cards."""
    if stats["unparsed"]:
        st.caption(
            f":material/warning: {stats['unparsed']:,} values were not numbers in the file "
            "(words, units...). They are counted as missing."
        )
    median, mean, iqr, outliers, skew = st.columns(5)
    shared.metric(median, "Median", text.number(stats["median"]))
    shared.metric(mean, "Mean", text.number(stats["mean"]))
    shared.metric(
        iqr, "IQR", text.number(stats["iqr"]), help_text="Width of the middle half of the values"
    )
    shared.metric(
        outliers,
        "Outliers",
        f"{stats['outliers']:,}",
        f"{stats['outliers_pct']:.1f}% of the values",
    )
    shared.metric(skew, "Skewness", format_stat("skew", stats["skew"]), stats["shape"] or None)

    chart = st.segmented_control(
        "Chart",
        list(_NUMERIC_CHART_ICONS),
        default="Histogram",
        format_func=lambda c: f":material/{_NUMERIC_CHART_ICONS[c]}: {c}",
        label_visibility="collapsed",
        # One key for every column: the chosen chart stays when another column is inspected.
        key=state.widget_key("inspect_numeric_chart"),
    )
    # Clicking the selected option again deselects it: fall back to the histogram.
    if chart == "Boxplot":
        _boxplot(name, stats, detail)
    else:
        _histogram(name, stats, detail.bars)

    _all_measures(stats)


def _all_measures(stats: pd.Series) -> None:
    """Every measure of a numeric column, one card per group."""
    # One card per group, side by side; they wrap to new rows on narrow screens.
    with st.expander("All measures"), st.container(horizontal=True, gap="small"):
        for group, keys in GROUPS.items():
            card_key = "measure_card_" + group.lower().replace(" ", "_")
            with st.container(border=True, width="stretch", gap=None, key=card_key):
                st.markdown(f"**{group}**")
                for key in keys:
                    # Label on the left, value on the right. The value never moves to a line
                    # of its own: a long label wraps instead.
                    with st.container(
                        horizontal=True, horizontal_alignment="distribute", wrap=False
                    ):
                        label, _, help_text = MEASURES[key]
                        st.markdown(f":gray[{label}]", width="stretch", help=help_text)
                        st.markdown(f"**{format_stat(key, stats[key])}**", width="content")


def _numeric_chart_key(name: str) -> str:
    """Key shared by the histogram and the boxplot of column ``name``.

    With one key, switching chart updates the same component instead of removing it and
    mounting another: the page does not shrink for a moment, so the scroll does not jump.
    """
    return f"profile_numeric_{name}"


def _histogram(name: str, stats: pd.Series, bars: cols.Bars) -> None:
    """Histogram (or one bar per value) with lines at the median and the mean."""
    if bars.per_value:
        st.caption("Few distinct values: one bar per value, outliers included.")
    else:
        st.caption("Between the whiskers: outliers are left out so they do not flatten the bars.")
    marks = [
        charts.Mark(label, index, text.number(stats[key]))
        for label, key in (("Median", "median"), ("Mean", "mean"))
        if (index := cols.bar_index(bars, stats[key])) is not None
    ]
    echarts.show(
        charts.histogram_options(
            list(bars.labels),
            list(bars.counts),
            theme.chart_colors(),
            show_labels=bars.per_value,
            marks=marks,
        ),
        height=_INSPECT_CHART_HEIGHT,
        key=_numeric_chart_key(name),
    )


def _boxplot(name: str, stats: pd.Series, detail: cols.ColumnDetail) -> None:
    """Horizontal boxplot with the outliers as dots and a line at the mean."""
    option = charts.boxplot_options(
        name,
        (
            float(stats["whisker_low"]),
            float(stats["q1"]),
            float(stats["median"]),
            float(stats["q3"]),
            float(stats["whisker_high"]),
        ),
        list(detail.outliers),
        (float(stats["min"]), float(stats["max"])),
        _CFG.box_zoom_ratio,
        theme.chart_colors(),
        marks=[
            charts.Mark(label, float(stats[key]), text.number(stats[key]))
            for label, key in (("Median", "median"), ("Mean", "mean"))
        ],
    )
    caption = (
        f"Box: Q1 to Q3, split at the median. Whiskers: {text.number(stats['whisker_low'])} to "
        f"{text.number(stats['whisker_high'])}. Dots: outliers."
    )
    if "dataZoom" in option:
        caption += " Zoomed on the box: drag the slider to reach the farthest outliers."
    st.caption(caption)
    echarts.show(option, height=_INSPECT_CHART_HEIGHT, key=_numeric_chart_key(name))


def _inspect_categorical(stats: pd.Series) -> None:
    """Headline measures of a categorical or boolean column."""
    unique, mode, rare, variants = st.columns(4)
    shared.metric(unique, "Distinct values", f"{stats['unique']:,}")
    shared.metric(mode, "Most common", str(stats["mode"]), f"{stats['mode_pct']:.1f}% of the rows")
    shared.metric(
        rare,
        "Rare categories",
        stats["rare"],
        help_text=f"Less than {quality.RARE_SHARE:.0%} of the rows",
    )
    shared.metric(
        variants,
        "Spelling variants",
        stats["variants"],
        help_text="Same value with other case, accents, punctuation or spaces",
    )


def _top_values(name: str, detail: cols.ColumnDetail) -> None:
    """Spelling variants, if any, and the most common values as horizontal bars."""
    if detail.variants:
        listed = "\n".join(
            f"- {' / '.join(text.code(repr(v)) for v in group)}" for group in detail.variants[:5]
        )
        st.warning(f"Same value written in different ways:\n{listed}", icon=":material/spellcheck:")
    bars = detail.bars
    st.markdown("**Most common values**")
    if detail.other_values:
        st.caption(
            f"Not drawn: {detail.other_values:,} other values in {detail.other_rows:,} rows."
        )
    echarts.show(
        charts.hbar_options(list(bars.labels), list(bars.counts), theme.chart_colors()),
        height=charts.hbar_height(len(bars.counts)),
        key=f"profile_top_{name}",
    )


def _inspect_dates(name: str, stats: pd.Series, detail: cols.ColumnDetail) -> None:
    """Headline measures of a date column and its rows over time."""
    # Two rows of three: six metrics in one row cut the dates short.
    first, last, span = st.columns(3)
    frequency, unparsed, future = st.columns(3)
    shared.metric(first, "From", f"{stats['min']:%Y-%m-%d}")
    shared.metric(last, "To", f"{stats['max']:%Y-%m-%d}")
    shared.metric(span, "Span", f"{stats['span_days']:,} days")
    shared.metric(
        frequency,
        "Spacing",
        stats["frequency"] or "—",
        help_text="Usual gap between consecutive dates",
    )
    shared.metric(
        unparsed,
        "Not dates",
        stats["unparsed"],
        help_text="Values that could not be read as dates when the file was loaded",
    )
    shared.metric(future, "In the future", stats["future"])

    bars = detail.bars
    st.markdown("**Rows over time**")
    echarts.show(
        charts.histogram_options(list(bars.labels), list(bars.counts), theme.chart_colors()),
        height=_CHART_HEIGHT,
        key=f"profile_dates_{name}",
    )


def _inspect_text(
    name: str, kind: SemanticType, stats: pd.Series, detail: cols.ColumnDetail
) -> None:
    """Headline measures of a text or identifier column, its lengths and some examples."""
    if kind is SemanticType.IDENTIFIER:
        st.caption(
            ":material/key: Identifier: (almost) one distinct value per row. Useful to join "
            "tables, not for statistics or charts."
        )
    length, blank, unique, repeated = st.columns(4)
    shared.metric(
        length,
        "Length",
        f"{stats['len_min']} to {stats['len_max']}",
        f"{stats['len_mean']:.0f} on average",
    )
    shared.metric(blank, "Blank", stats["blank"], help_text=BLANK_HELP)
    shared.metric(unique, "Distinct", f"{stats['unique_pct']:.1f}%")
    shared.metric(
        repeated,
        "Repeated values",
        f"{stats['repeated']:,}",
        help_text=REPEATED_HELP,
    )

    chart, examples = st.columns([3, 2])
    with chart:
        bars = detail.bars
        st.markdown("**Length of the values**")
        echarts.show(
            charts.histogram_options(list(bars.labels), list(bars.counts), theme.chart_colors()),
            height=_CHART_HEIGHT,
            key=f"profile_lengths_{name}",
        )
    with examples:
        st.markdown("**Examples**")
        st.dataframe(detail.examples, hide_index=True)


def now() -> pd.Timestamp:
    """Current local time, to the hour: dates after it are "in the future".

    Rounded so the cached date table is reused within the hour and recomputed after it.
    """
    return pd.Timestamp.now().floor("h")
