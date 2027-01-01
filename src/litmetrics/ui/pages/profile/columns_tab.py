"""Columns tab of the Profile page: the list of columns on the left, with a filter by semantic
type, and the column picked in it on the right (``inspector``).
"""

import streamlit as st

from litmetrics.config import ComputeConfig, ProfileConfig
from litmetrics.core import columns as cols
from litmetrics.core import quality
from litmetrics.core.schema import Schema, SemanticType
from litmetrics.ui import cache, state, style
from litmetrics.ui.column_list import Row, column_list
from litmetrics.ui.pages.profile import inspector, shared

_ALL = "All"
# Groups of the filter: the semantic types each one shows.
_GROUPS: dict[str, tuple[SemanticType, ...]] = {
    _ALL: tuple(SemanticType),
    "Numeric": cols.NUMERIC_TYPES,
    "Categorical": cols.CATEGORICAL_TYPES,
    "Dates": cols.DATE_TYPES,
    "Text & ids": cols.TEXT_TYPES,
}
# Material icon of each semantic type, on the left of a row.
_TYPE_ICONS: dict[SemanticType, str] = {
    SemanticType.NUMERIC: "numbers",
    SemanticType.CATEGORICAL: "category",
    SemanticType.DATETIME: "calendar_month",
    SemanticType.BOOLEAN: "toggle_on",
    SemanticType.TEXT: "notes",
    SemanticType.IDENTIFIER: "key",
}
# Width of the list against the detail: narrower than in Compare, for the headline measures of the
# detail to fit in one row.
_WORKSPACE = [1, 3]


@st.fragment
def tab() -> None:
    """The list of columns and, beside it, the one picked."""
    active = shared.active()
    left, right = st.columns(_WORKSPACE, gap="medium")
    with left:
        picked = _panel(active)
    with right:
        inspector.inspector(active, picked)
    shared.about(_columns_help())


def _panel(active: shared.Active) -> str:
    """The filter and the list, in the order of the dataset.

    Returns:
        The column to show in the detail: the one the user picked, even if the filter hides it,
        else the first one of the list.
    """
    schema = active.view.schema
    with style.card("profile_columns"):
        with st.container(horizontal=True, horizontal_alignment="distribute"):
            st.markdown("**Columns**", width="content")
            st.caption("Missing", width="content")
        names = schema.names_of(_GROUPS[_filter(schema)])
        picked = state.get_profile_column()
        if picked not in schema.names_of(SemanticType):
            picked = names[0]
        column_list(_rows(active, names), picked, state.set_profile_column, key="profile_pick")
    return picked


def _filter(schema: Schema) -> str:
    """Group of columns to list. Only groups with columns are offered."""
    counts = {group: len(schema.names_of(kinds)) for group, kinds in _GROUPS.items()}
    groups = [group for group in _GROUPS if counts[group]]
    return state.kept_widget(
        # Not a segmented control, as in Compare: five groups take several lines, where its joined
        # options look broken.
        st.pills,
        "Show",
        groups,
        key=state.widget_key("columns_filter"),
        default=_ALL,
        # Skipping columns may leave the group chosen empty.
        fits=groups.__contains__,
        required=True,
        format_func=lambda group: f"{group} {counts[group]}",
        label_visibility="collapsed",
    )


def _rows(active: shared.Active, names: tuple[str, ...]) -> list[Row]:
    """A row per column of ``names``: icon of its type, name, type and share missing, in red from
    the share the Issues tab reports.
    """
    by_column = cache.base_profile(active.whole.dataset_id, active.whole.df).by_column
    shown = set(names)
    rows = []
    for position, column in enumerate(active.view.schema.columns):
        if column.name not in shown:
            continue
        kind = column.semantic_type
        missing, pct = by_column.loc[column.name, ["missing", "missing_pct"]]
        share = f"{pct:.1f}%"
        rows.append(
            Row(
                position,
                column.name,
                caption=kind.value,
                mark=f":material/{_TYPE_ICONS[kind]}:",
                value=f":red[**{share}**]"
                if pct > ProfileConfig.high_missing_pct
                else f"`{share}`",
                says=f"{kind.value}, {share} missing",
                tip=f"{int(missing):,} missing values",
            )
        )
    return rows


def _columns_help() -> str:
    return f"""
**The list** has one row per column, in the order of the dataset, with the share of its values
that are missing: in red above {ProfileConfig.high_missing_pct:.0f}%. Under the name is what the
values mean (numeric, categorical, date, boolean, text, id), guessed from how they are stored and
what they look like. Pick a row to see that column in detail.

**The detail** only has the measures that make sense for the type of the column:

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
