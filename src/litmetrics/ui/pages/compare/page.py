"""Compare page: the entry point, the pair compared (A, swap, B) and the summary cards. The
columns panel is in ``panel`` and the detail of one column in ``detail``.
"""

import streamlit as st

from litmetrics.core import compare
from litmetrics.core.io.library import LibraryEntry
from litmetrics.core.profile import BaseProfile
from litmetrics.core.schema import drop_columns
from litmetrics.ui import cache, state, style, text
from litmetrics.ui.pages.compare import detail, panel, shared

# No-break space, and the arrow after the value of A in the summary cards.
_NBSP = "\u00a0"
_ARROW = "\u2192"
# Width of the columns panel against the detail, by view: the matrix needs more room.
_WORKSPACE: dict[str, list[int]] = {"List": [2, 5], "Matrix": [6, 5]}


def compare_page() -> None:
    """Entry point registered in app.py."""
    if state.get_dataset() is None or state.get_dataset_id() is None:
        st.info("Load a file in the Load page to compare it with another one.")
        return
    active = shared.active_side()
    others = [e for e in cache.cached_datasets() if e.dataset_id != active.dataset_id]
    if not others:
        st.info(
            "Only one dataset is in memory. Load a second file in the Load page to compare "
            f"it with {text.md(active.label)}."
        )
        return
    other = _chosen(others)
    pair = _pair_row(active, other, others)
    if pair is None:
        st.caption(":material/touch_app: Choose a dataset to compare with.")
        return
    base_a = cache.base_profile(pair.a.dataset_id, pair.a.dataset.df)
    base_b = cache.base_profile(pair.b.dataset_id, pair.b.dataset.df)
    _summary(pair, base_a, base_b)

    structure = compare.compare_structure(pair.a.schema, pair.b.schema)
    if not structure.common:
        st.warning("A and B have no column in common: there is nothing to compare.")
        return
    table = cache.compare_columns(
        pair.a.dataset_id,
        pair.b.dataset_id,
        pair.a.dataset.df,
        pair.b.dataset.df,
        # Only the common columns: cache keys stay small and the same for any extra column.
        drop_columns(pair.a.dataset.df, pair.a.schema, structure.only_a)[1],
        drop_columns(pair.b.dataset.df, pair.b.schema, structure.only_b)[1],
        structure.common,
    )
    view = panel.current_view()
    left, right = st.columns(_WORKSPACE[view], gap="medium")
    with left:
        row = panel.panel(table, structure)
    with right:
        detail.detail(pair, row)
    detail.about()


def _chosen(others: list[LibraryEntry]) -> LibraryEntry | None:
    """The dataset in memory chosen as B, or None. Says so when it was dropped from memory."""
    chosen = state.get_compare_with()
    if chosen is None:
        return None
    for entry in others:
        if entry.dataset_id == chosen:
            return entry
    # Dropped from memory (as the oldest, or by another session), or it became the active one.
    if chosen != state.get_dataset_id():
        st.warning(
            "The dataset compared with is no longer in memory. Choose another one, or load it "
            "again in the Load page."
        )
    state.set_compare_with(None)
    return None


# The pair


def _pair_row(
    active: shared.Side, other: LibraryEntry | None, others: list[LibraryEntry]
) -> shared.Pair | None:
    """A, the swap button and B, side by side. The selector of B always picks the dataset
    that is not the active one, on whichever side it is.

    Returns:
        The pair, or None while no dataset is chosen.
    """
    chosen = shared.other_side(other) if other is not None else None
    swapped = state.is_compare_swapped() and chosen is not None
    left, middle, right = st.columns([10, 1, 10], vertical_alignment="center", gap="small")
    with left:
        if swapped:
            _selector("A", others)
        else:
            _side_card("A", active)
    with middle, st.container(key="compare_swap", horizontal_alignment="center"):
        # The label names the button for screen readers; the stylesheet hides it from view.
        st.button(
            "Swap A and B",
            icon=":material/swap_horiz:",
            key="compare_swap_button",
            help="Swap A and B",
            on_click=state.swap_compare,
            disabled=chosen is None,
        )
    with right:
        if swapped:
            _side_card("B", active)
        else:
            _selector("B", others)
    return None if chosen is None else shared.pair(active, chosen)


def _side_card(letter: str, side: shared.Side) -> None:
    """Card of the active dataset: its letter, name, role, format and size."""
    role = "Reference" if letter == "A" else "Compared"
    with style.card(f"compare_side_{letter.lower()}"):
        st.markdown(f"{_letter(letter)} **{text.md(side.label)}**")
        st.caption(
            f"{role} · active dataset · {text.md(side.dataset.format)} · "
            f"{shared.size(side.dataset)}"
        )


def _selector(letter: str, others: list[LibraryEntry]) -> None:
    """Card with the selector of the dataset compared with the active one."""
    labels = {e.dataset_id: f"{e.label} · {shared.size(e.dataset)}" for e in others}
    state.sync_compare_switcher()
    with (
        style.card(f"compare_side_{letter.lower()}"),
        st.container(horizontal=True, vertical_alignment="center", gap="small"),
    ):
        st.markdown(_letter(letter), width="content")
        st.selectbox(
            "Compare with" if letter == "B" else "Reference",
            list(labels),
            format_func=labels.__getitem__,
            key=state.COMPARE_WIDGET,
            on_change=_on_choose,
            placeholder="Choose a dataset in memory",
            help="Datasets read in this app, kept in memory. Load more in the Load page.",
        )


def _on_choose() -> None:
    """Compare with the dataset picked in the selector."""
    state.set_compare_with(state.widget_value(state.COMPARE_WIDGET))


def _letter(letter: str) -> str:
    """Badge of a side: A in the accent, B in yellow, as in every chart."""
    color = "primary" if letter == "A" else "yellow"
    return f":{color}-badge[**{letter}**]"


# Summary cards


def _summary(pair: shared.Pair, base_a: BaseProfile, base_b: BaseProfile) -> None:
    """Five headline numbers, A -> B, with the difference under each one: amber when it
    changed, gray "No change" otherwise.
    """
    a, b = pair.a.dataset, pair.b.dataset
    rows = b.n_rows - a.n_rows
    rows_note = shared.difference(rows, "number")
    if rows and a.n_rows:
        rows_note += f" ({shared.change(rows / a.n_rows)})"
    missing = base_b.missing_cells_pct - base_a.missing_cells_pct
    memory = base_b.memory_bytes - base_a.memory_bytes
    memory_note = (
        ("+" if memory > 0 else shared.MINUS) + text.format_bytes(abs(memory)) if memory else ""
    )
    cards = (
        ("Rows", f"{a.n_rows:,}", f"{b.n_rows:,}", rows, rows_note),
        ("Columns", f"{a.n_cols:,}", f"{b.n_cols:,}", b.n_cols - a.n_cols,
         shared.difference(b.n_cols - a.n_cols, "number")),
        ("Missing cells", f"{base_a.missing_cells_pct:.1f}%",
         f"{base_b.missing_cells_pct:.1f}%", round(missing, 1),
         f"{missing:+.1f} pp".replace("-", shared.MINUS)),
        ("Duplicate rows", f"{base_a.duplicate_rows:,}",
         f"{base_b.duplicate_rows:,}", base_b.duplicate_rows - base_a.duplicate_rows,
         shared.difference(base_b.duplicate_rows - base_a.duplicate_rows, "number")),
        ("Memory", text.format_bytes(base_a.memory_bytes),
         text.format_bytes(base_b.memory_bytes), memory, memory_note),
    )  # fmt: skip
    # "headline": the KPI cards of every page (label, value size, padding and hover of the
    # variant). "compare_summary" only restyles the value of A inside them.
    with st.container(key="compare_summary"), st.container(key="headline"):
        places = st.columns(len(cards))
    for where, (label, value_a, value_b, diff, note) in zip(places, cards, strict=True):
        # A and the arrow never part (no-break spaces); a narrow card wraps after the arrow,
        # then between the number of B and its unit ("108.1 KB" in the large font of a
        # variant), never inside a word. A in italics: the stylesheet draws it smaller, in
        # its color.
        a_text = f"{value_a}{_NBSP}{_ARROW}".replace(" ", _NBSP)
        where.metric(
            label,
            f"*{a_text}* {value_b}",
            note if diff else "No change",
            delta_color="yellow" if diff else "off",
            delta_arrow="off",
            border=True,
            # Same height for the five, whichever wraps.
            height="stretch",
        )
