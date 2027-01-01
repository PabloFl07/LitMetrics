"""Columns tab of the Profile page: an overview with one row per column, one table per
semantic type (``measure_tables``), and the column whose row is selected (``inspector``).
"""

import streamlit as st

from litmetrics.config import ComputeConfig, ProfileConfig
from litmetrics.core import columns as cols
from litmetrics.core import quality
from litmetrics.core.schema import SemanticType
from litmetrics.ui import cache, state, style, tables
from litmetrics.ui.pages.profile import inspector, measure_tables, shared

_CFG = ProfileConfig

# Views of the Columns tab: the semantic types each one covers.
_VIEWS: dict[str, tuple[SemanticType, ...]] = {
    "Overview": tuple(SemanticType),
    "Numeric": cols.NUMERIC_TYPES,
    "Categorical": cols.CATEGORICAL_TYPES,
    "Dates": cols.DATE_TYPES,
    "Text & ids": cols.TEXT_TYPES,
}


@st.fragment
def tab() -> None:
    """Overview of every column, or the table of one semantic type."""
    active = shared.active()
    dataset_id, dataset, schema = active.whole.dataset_id, active.whole.dataset, active.view.schema
    sizes = {view: len(schema.names_of(kinds)) for view, kinds in _VIEWS.items()}
    # Only views that have columns in this dataset.
    views = [view for view in _VIEWS if sizes[view]]
    with style.box("switch", "columns"):
        view = st.segmented_control(
            "View",
            views,
            default="Overview",
            # The count in italics: the stylesheet draws it upright, in the data font.
            format_func=lambda v: f"{v} *{sizes[v]}*",
            label_visibility="collapsed",
            key=state.widget_key("columns_view"),
        )
    # Clicking the selected option again deselects it: fall back to the overview.
    view = view or "Overview"
    names = schema.names_of(_VIEWS[view])
    df = dataset.df

    # One table key per view and set of skipped columns: a selected row never points to a
    # column of another table.
    key = state.widget_key(f"columns_{view}_{active.view_tag}")
    if view == "Overview":
        selected = _overview(active)
    elif view == "Numeric":
        table = cache.numeric_stats(dataset_id, df, names, dataset.unparsed)
        selected = measure_tables.numeric(measure_tables.with_labels(table), key)
        shared.sample_note(dataset, "Percentiles, IQR, skewness and kurtosis are")
    elif view == "Categorical":
        selected = measure_tables.categorical(cache.categorical_stats(dataset_id, df, names), key)
    elif view == "Dates":
        table = cache.datetime_stats(dataset_id, df, names, dataset.unparsed, inspector.now())
        selected = measure_tables.dates(table, key)
    else:
        table = cache.text_stats(dataset_id, df, names, schema)
        selected = measure_tables.texts(table, key)
        shared.sample_note(dataset, "Lengths are")
    if selected is None:
        st.caption(":material/touch_app: Select a row to inspect that column.")
    else:
        inspector.inspector(active, selected)
    shared.about(_columns_help())


def _overview(active: shared.Active) -> str | None:
    """One short row per column.

    Returns:
        The name of the column of the selected row, or ``None`` when no row is selected.
    """
    whole = active.whole
    table = cache.column_overview(
        whole.dataset_id, whole.df, active.view.schema, whole.dataset.unparsed
    )
    counts = table["semantic_type"].value_counts()
    kinds = [kind for kind in SemanticType if kind.value in counts]
    picked = st.pills(
        "Filter by type",
        kinds,
        selection_mode="multi",
        format_func=lambda k: f"{k.value} · {counts[k.value]}",
        label_visibility="collapsed",
        key=state.widget_key("overview_types"),
    )
    if picked:
        table = table[table["semantic_type"].isin([k.value for k in picked])]
        table = table.reset_index(drop=True)

    event = st.dataframe(
        table,
        hide_index=True,
        on_select="rerun",
        selection_mode="single-row",
        # A new key when the filter or the skipped columns change, so a selected row never
        # points to another column (or past the end of a shorter table).
        key=state.widget_key(
            f"overview_{active.view_tag}_" + "-".join(sorted(k.value for k in picked))
        ),
        **tables.fitted(len(table), _CFG.table_max_height),
        column_order=cols.OVERVIEW_COLUMNS,
        column_config={
            "column": st.column_config.TextColumn("Column", pinned=True),
            "semantic_type": st.column_config.TextColumn("Type"),
            "missing_pct": st.column_config.ProgressColumn(
                "Missing", format="%.1f%%", min_value=0, max_value=100
            ),
            "unique_pct": st.column_config.NumberColumn(
                "Distinct", format="%.0f%%", help="Distinct values among the non-missing ones"
            ),
            "distribution": st.column_config.BarChartColumn(
                "Distribution",
                y_min=0,
                help=(
                    "Numeric: one bar per value if there are few, else a histogram without "
                    "outliers. Dates: rows over time. Categorical: most common values. "
                    "Text: length of the values."
                ),
            ),
        },
    )
    shared.sample_note(whole.dataset, "Histograms and text lengths are")
    return measure_tables.selected_column(table, event)


def _columns_help() -> str:
    return f"""
**Overview**: one row per column. *Type* is what the values mean (numeric, categorical, date,
boolean, text, id), guessed from how they are stored and what they look like. *Distinct* is
the share of different values among the non-missing ones: low means the values repeat
(categories), 100% means every value is different. *Distribution* is a small chart of the
values. Select a row to see that column in detail.

**Per-type tables**: only the measures that make sense for each type. Here too, select a row
to see that column in detail.

- *Numeric*: the range without outliers is the one a boxplot draws: values beyond
  {quality.TUKEY_K:g} times the IQR from the quartiles (Tukey's rule) are outliers. If the mean
  and the median are far apart, the distribution is skewed or has outliers.
- *Categorical*: rare categories have less than {quality.RARE_SHARE:.0%} of the rows. Spelling
  variants are the same value written with other case, accents, punctuation or spaces
  ("Madrid", "madrid ").
- *Dates*: values that were not dates were left empty when the file was loaded.
- *Text & ids*: blank values are "" or only spaces, which pandas does not count as missing.

With more than {ComputeConfig.sample_rows:,} rows, percentiles, histograms and text lengths are
computed on a random sample of up to that many values of each column. Counts are always
exact.
"""
