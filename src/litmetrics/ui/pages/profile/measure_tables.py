"""Tables of the Columns tab, one per semantic type: what each measure is called, how it is
written and what it means. The inspector of one column uses the same words.
"""

from typing import Any

import pandas as pd
import streamlit as st

from litmetrics.config import ProfileConfig
from litmetrics.core import quality
from litmetrics.ui import state, tables, text

_CFG = ProfileConfig

# Groups of measures of the numeric table. The user picks which ones to show.
GROUPS: dict[str, list[str]] = {
    "Position": ["min", "p5", "q1", "median", "q3", "p95", "max"],
    "Spread": ["mean", "std", "cv", "iqr"],
    "Outliers": ["whisker_low", "whisker_high", "outliers_label"],
    "Special values": ["count", "zeros", "negatives", "infinite", "unparsed"],
    "Shape": ["skew", "kurtosis", "shape"],
}
_DEFAULT_GROUPS = ["Position", "Outliers"]
# Label, number format and explanation of every measure of the numeric table. The table's
# ``column_config`` and the "All measures" cards (``format_stat``) are both built from it.
MEASURES: dict[str, tuple[str, str | None, str | None]] = {
    "count": ("Values", None, "Finite, non-missing values"),
    "min": ("Min", "%.4g", None),
    "p5": ("P5", "%.4g", "5% of the values are lower"),
    "q1": ("Q1", "%.4g", "25% of the values are lower"),
    "median": ("Median", "%.4g", None),
    "q3": ("Q3", "%.4g", "75% of the values are lower"),
    "p95": ("P95", "%.4g", "95% of the values are lower"),
    "max": ("Max", "%.4g", None),
    "mean": ("Mean", "%.4g", None),
    "std": ("Std dev", "%.4g", None),
    "cv": ("CV", "%.2f", "Coefficient of variation: std dev / |mean|"),
    "iqr": ("IQR", "%.4g", "Q3 - Q1: width of the middle half of the values"),
    "whisker_low": (
        "Low (no outliers)",
        "%.4g",
        "Lowest value that is not an outlier (lower whisker of the boxplot)",
    ),
    "whisker_high": (
        "High (no outliers)",
        "%.4g",
        "Highest value that is not an outlier (upper whisker of the boxplot)",
    ),
    # Count and share in one text column, built by ``with_labels``.
    "outliers_label": (
        "Outliers",
        None,
        f"Values beyond {quality.TUKEY_K:g} times the IQR from the quartiles (Tukey), and their "
        "share of the values",
    ),
    "zeros": ("Zeros", None, None),
    "negatives": ("Negatives", None, None),
    "infinite": ("Infinite", None, None),
    "unparsed": (
        "Not numbers",
        None,
        'Values that were not numbers in the file ("cincuenta", "41 años"). They are counted '
        "as missing.",
    ),
    "skew": ("Skewness", "%+.2f", "0: symmetric. > 0: long tail to the right"),
    "kurtosis": ("Kurtosis", "%+.2f", "> 0: heavier tails than a normal distribution"),
    "shape": ("Shape", None, None),
}
# Measures shown as text in the table; the rest are numbers.
_TEXT_MEASURES = {"outliers_label", "shape"}
# Explanations shown both in a per-type table and in the inspector of one column.
BLANK_HELP = 'Empty or only spaces: "" or "   "'
REPEATED_HELP = "Rows whose value appears more than once"
# First column of every per-type table.
_NAME_COLUMN = "column"


def numeric(table: pd.DataFrame, key: str) -> str | None:
    """Numeric table, with the groups of measures the user picks.

    Returns:
        The column of the selected row, or ``None``.
    """
    groups = st.pills(
        "Measures",
        list(GROUPS),
        selection_mode="multi",
        default=_DEFAULT_GROUPS,
        key=state.widget_key("numeric_groups"),
    )
    order = [_NAME_COLUMN] + [key for group in GROUPS if group in groups for key in GROUPS[group]]
    config: dict[str, Any] = {}
    for key, (label, fmt, help_text) in MEASURES.items():
        if key in _TEXT_MEASURES:
            config[key] = st.column_config.TextColumn(label, help=help_text)
        else:
            config[key] = st.column_config.NumberColumn(label, format=fmt, help=help_text)
    return _stats_table(table, key, config, column_order=order)


def categorical(table: pd.DataFrame, key: str) -> str | None:
    """Categorical and boolean table. Returns the column of the selected row, or ``None``."""
    return _stats_table(
        table,
        key,
        {
            "unique": st.column_config.NumberColumn("Distinct"),
            "mode": st.column_config.TextColumn("Most common"),
            "mode_pct": st.column_config.ProgressColumn(
                "Its share", format="%.0f%%", min_value=0, max_value=100
            ),
            "top": st.column_config.TextColumn("Top 3", width="large"),
            "rare": st.column_config.NumberColumn(
                "Rare", help=f"Categories with less than {quality.RARE_SHARE:.0%} of the rows"
            ),
            "variants": st.column_config.NumberColumn(
                "Variants",
                help="Values that only differ in case, accents, punctuation or spaces "
                '("Madrid", "madrid ")',
            ),
        },
    )


def dates(table: pd.DataFrame, key: str) -> str | None:
    """Date table. Returns the column of the selected row, or ``None``."""
    return _stats_table(
        table,
        key,
        {
            "min": st.column_config.DatetimeColumn("From", format="YYYY-MM-DD"),
            "max": st.column_config.DatetimeColumn("To", format="YYYY-MM-DD"),
            "span_days": st.column_config.NumberColumn("Span (days)"),
            "frequency": st.column_config.TextColumn(
                "Spacing", help="Usual gap between consecutive distinct dates"
            ),
            "unparsed": st.column_config.NumberColumn(
                "Not dates", help="Values that could not be read as dates when loading"
            ),
            "future": st.column_config.NumberColumn("In the future"),
        },
    )


def texts(table: pd.DataFrame, key: str) -> str | None:
    """Text and identifier table. Returns the column of the selected row, or ``None``."""
    return _stats_table(
        table,
        key,
        {
            "semantic_type": st.column_config.TextColumn("Type"),
            "len_min": st.column_config.NumberColumn("Min length"),
            "len_mean": st.column_config.NumberColumn("Avg length", format="%.1f"),
            "len_max": st.column_config.NumberColumn("Max length"),
            "blank": st.column_config.NumberColumn("Blank", help=BLANK_HELP),
            "unique_pct": st.column_config.NumberColumn("Distinct", format="%.1f%%"),
            "repeated": st.column_config.NumberColumn("Repeated", help=REPEATED_HELP),
            "example": st.column_config.TextColumn("Example", width="large"),
        },
    )


def _stats_table(
    table: pd.DataFrame,
    key: str,
    column_config: dict[str, Any],
    column_order: list[str] | None = None,
) -> str | None:
    """A per-type table: one row per column, its name pinned, sized to its rows. One row can
    be selected, to inspect that column.

    Args:
        key: Widget key of the table, which holds the selected row.
        column_config: ``column_config`` of the measures; the name column is added here.
        column_order: Columns shown, in order. None shows every column of ``table``.

    Returns:
        The column of the selected row, or ``None`` when no row is selected.
    """
    event = st.dataframe(
        table,
        hide_index=True,
        on_select="rerun",
        selection_mode="single-row",
        key=key,
        column_order=column_order,
        column_config={
            _NAME_COLUMN: st.column_config.TextColumn("Column", pinned=True),
            **column_config,
        },
        **tables.fitted(len(table), _CFG.table_max_height),
    )
    return selected_column(table, event)


def selected_column(table: pd.DataFrame, event: Any) -> str | None:
    """Name of the column in the selected row of ``table`` (``event`` of its
    ``st.dataframe``), or ``None`` when no row is selected."""
    if not event.selection.rows:
        return None
    return str(table.iloc[event.selection.rows[0]][_NAME_COLUMN])


def with_labels(table: pd.DataFrame) -> pd.DataFrame:
    """Numeric table plus ``outliers_label``: outliers and their share in one text column."""
    labels = [
        f"{int(n):,} ({pct:.1f}%)"
        for n, pct in zip(table["outliers"], table["outliers_pct"], strict=True)
    ]
    return table.assign(outliers_label=labels)


def format_stat(key: str, value: Any) -> str:
    """Measure ``key`` of the numeric table as text, in the format ``MEASURES`` gives
    it in the table, plus thousands separators. A dash if it is undefined.
    """
    if key in _TEXT_MEASURES:
        return str(value) or "—"
    if pd.isna(value):
        return "—"
    fmt = MEASURES[key][1]
    if fmt is None:
        # Measures without a number format are counts.
        return f"{int(value):,}"
    if fmt == "%.4g":
        # In the unit of the column: written as in the headline measures.
        return text.number(value)
    # "%+.2f" -> "+,.2f": printf format to format spec, sign first.
    spec = fmt.removeprefix("%")
    sign = "+" if spec.startswith("+") else ""
    return format(value, f"{sign},{spec.removeprefix('+')}")
